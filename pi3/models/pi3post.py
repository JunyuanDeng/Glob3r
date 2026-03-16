import torch
import torch.nn as nn
from functools import partial
from copy import deepcopy
from einops import rearrange
from collections import OrderedDict

from pi3.utils.device import to_cpu
from .dinov2.layers import Mlp
from ..utils.geometry import homogenize_points, se3_inverse
from ..utils.geometry_moge_torch import recover_focal_shift
from .layers.pos_embed import RoPE2D, PositionGetter
from .layers.block import BlockRope
from .layers.attention import FlashAttentionRope
from .layers.transformer_head import TransformerDecoder, LinearPts3d
from .layers.camera_head import CameraHead
from .dinov2.hub.backbones import dinov2_vitl14, dinov2_vitl14_reg
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file
from .layers.matcher import _compute_match_embeddings_multiview, get_pos_emb_grid, _compute_head_preds, get_normalized_grid
from .layers.dpt import DPTHead
from .layers.fine_feature import FineFeatures
from .layers.refiner import _interpolate_warp_and_confidence, Refiners

def freeze_all_params(modules):
    for module in modules:
        try:
            for n, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            # module is directly a parameter
            module.requires_grad = False

def get_intrinsic_normalized(local_points, masks=None):
    points = local_points
    original_height, original_width = points.shape[-3:-1]
    aspect_ratio = original_width / original_height
    # use recover_focal_shift function from MoGe
    focal, shift = recover_focal_shift(points, masks)
    fx, fy = focal / 2 * (1 + aspect_ratio ** 2) ** 0.5 / aspect_ratio, focal / 2 * (1 + aspect_ratio ** 2) ** 0.5
    cx = torch.full_like(fx, 0.5)
    cy = torch.full_like(fy, 0.5)
    zeros, ones = torch.zeros_like(fx), torch.ones_like(fx)
    intrinsic_normalized = torch.stack([
        fx, zeros, cx, 
        zeros, fy, cy, 
        zeros, zeros, ones
    ], dim=-1).unflatten(-1, (3, 3))

    return intrinsic_normalized

class Pi3(nn.Module):
    def __init__(
            self,
            pos_type='rope100',
            decoder_size='large',
            load_vggt=True,
            freeze_encoder=True,
            use_global_points=False,
            train_conf=False,
            finetune_camera=False,
            num_dec_blk_not_to_checkpoint=4,
            matching_coarse_downsample=4,
            coarse_matching=True,
            fine_matching=False,
            fine_matching_ckpt=None,
            geo_prediction=False,
            ckpt=None,
            train_all=False,
        ):
        super().__init__()

        # ----------------------
        #        Encoder
        # ----------------------
        self.encoder = dinov2_vitl14_reg(pretrained=False)
        self.patch_size = 14
        del self.encoder.mask_token

        # ----------------------
        #  Positonal Encoding
        # ----------------------
        self.pos_type = pos_type if pos_type is not None else 'none'
        self.rope=None
        if self.pos_type.startswith('rope'): # eg rope100 
            if RoPE2D is None: raise ImportError("Cannot find cuRoPE2D, please install it following the README instructions")
            freq = float(self.pos_type[len('rope'):])
            self.rope = RoPE2D(freq=freq)
            self.position_getter = PositionGetter()
        else:
            raise NotImplementedError
        

        # ----------------------
        #        Decoder
        # ----------------------
        if decoder_size == 'small':
            dec_embed_dim = 384
            dec_num_heads = 6
            mlp_ratio = 4
            dec_depth = 24
        elif decoder_size == 'base':
            dec_embed_dim = 768
            dec_num_heads = 12
            mlp_ratio = 4
            dec_depth = 24
        elif decoder_size == 'large':
            dec_embed_dim = 1024
            dec_num_heads = 16
            mlp_ratio = 4
            dec_depth = 36
        else:
            raise NotImplementedError
        self.decoder = nn.ModuleList([
            BlockRope(
                dim=dec_embed_dim,
                num_heads=dec_num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                drop_path=0.0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU,
                ffn_layer=Mlp,
                init_values=0.01,
                qk_norm=True,
                attn_class=FlashAttentionRope,
                rope=self.rope
            ) for _ in range(dec_depth)])
        self.dec_embed_dim = dec_embed_dim

        # ----------------------
        #     Register_token
        # ----------------------
        num_register_tokens = 5
        self.patch_start_idx = num_register_tokens
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, self.dec_embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)

        # ----------------------
        #  Local Points Decoder
        # ----------------------
        self.point_decoder = TransformerDecoder(
            in_dim=2*self.dec_embed_dim, 
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
        )
        self.point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)

        # ----------------------
        #  Camera Pose Decoder
        # ----------------------
        self.camera_decoder = TransformerDecoder(
            in_dim=2*self.dec_embed_dim, 
            dec_embed_dim=1024,
            dec_num_heads=16,                # 8
            out_dim=512,
            rope=self.rope,
            use_checkpoint=False
        )
        self.camera_head = CameraHead(dim=512)
        

        # ----------------------
        #  Global Points Decoder
        # ----------------------
        self.use_global_points = use_global_points
        if use_global_points:
            self.global_points_decoder = ContextTransformerDecoder(
                in_dim=2*self.dec_embed_dim, 
                dec_embed_dim=1024,
                dec_num_heads=16,
                out_dim=1024,
                rope=self.rope,
            )
            self.global_point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)

        # For ImageNet Normalize
        image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self.register_buffer("image_mean", image_mean)
        self.register_buffer("image_std", image_std)

        if load_vggt:
            vggt_weight = load_file('ckpts/VGGT-1B/model.safetensors')
            vggt_enc_weight = {k.replace('aggregator.patch_embed.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.patch_embed.')}
            print("Loading vggt encoder", self.encoder.load_state_dict(vggt_enc_weight, strict=False))

            vggt_dec_weight = {k.replace('aggregator.global_blocks.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.global_blocks.')}
            vggt_dec_weight1 = {}
            for k in list(vggt_dec_weight.keys()):
                idx = k.split('.')[0]
                other = k[len(idx):]
                vggt_dec_weight1[f'{int(idx)*2 + 1}{other}'] = vggt_dec_weight[k]
            vggt_dec_weight = vggt_dec_weight1 

            vggt_dec_weight_frame = {k.replace('aggregator.frame_blocks.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.frame_blocks.')}
            for k in list(vggt_dec_weight_frame.keys()):
                idx = k.split('.')[0]
                other = k[len(idx):]
                vggt_dec_weight[f'{int(idx)*2}{other}'] = vggt_dec_weight_frame[k]

            print("Loading vggt decoder", self.decoder.load_state_dict(vggt_dec_weight, strict=False))

        self.train_conf = train_conf
        if train_conf:
            # assert ckpt is not None

            # ----------------------
            #     Conf Decoder
            # ----------------------
            self.conf_decoder = deepcopy(self.point_decoder)
            self.conf_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=1)

            if not train_all:
                freeze_all_params([self.encoder, self.decoder, self.point_decoder, self.point_head, self.camera_decoder,  self.camera_head, self.register_token])
                if use_global_points:
                    freeze_all_params([self.global_points_decoder, self.global_point_head])

        if finetune_camera:
            assert ckpt is not None

            # ----------------------
            #   Camera Decoder
            # ----------------------
            # freeze_all_params([self.encoder, self.decoder, self.point_decoder, self.point_head, self.register_token])

        if freeze_encoder:
            print('Freezing the encoder.')
            freeze_all_params([self.encoder])

        self.num_dec_blk_not_to_checkpoint = num_dec_blk_not_to_checkpoint

        ## geo_prediction
        self.geo_prediction = geo_prediction



        # upsampler
        self.coarse_matching = coarse_matching
        if self.coarse_matching:
            self.match_decoder = TransformerDecoder(
                in_dim=2*self.dec_embed_dim, 
                dec_embed_dim=1024,
                dec_num_heads=16,
                out_dim=1024,
                rope=self.rope,
            )
            ## before send to match_embeddings, using a linear to merge frame- global-wise token
            
            # scale for PE
            omega = 2 * torch.pi * torch.randn(self.dec_embed_dim // 2, 2)
            scale: float = 1
            self.omega = nn.Buffer(omega)
            self.scale = nn.Buffer(torch.tensor(scale))
            self.matching_coarse_downsample = matching_coarse_downsample
            self.match_head = DPTHead(
                dim_in=self.dec_embed_dim,
                out_dim=2+1, # warp dim and confidence
                pos_embed=False,
                feature_only=False,
                down_ratio=matching_coarse_downsample,
                patch_size=self.patch_size,
            )
            if not train_all:
                freeze_all_params([self.encoder, self.decoder, self.point_decoder, self.point_head, self.camera_decoder,  self.camera_head, self.register_token])


        
        self.fine_matching = fine_matching
        if fine_matching:
            self.refiner_features = FineFeatures(FineFeatures.Cfg())
            self.refiners = Refiners(Refiners.Cfg())
            self.anchor_width = 512
            self.anchor_height = 512
            if fine_matching_ckpt:
                romav2_refiner_ckpt = torch.load(fine_matching_ckpt, weights_only=False)
                self.refiner_features.load_state_dict(romav2_refiner_ckpt['refiner_features'])
                self.refiners.load_state_dict(romav2_refiner_ckpt['refiners'])
            if not train_all:
                freeze_all_params([self.encoder, self.decoder, self.point_decoder, self.point_head, self.camera_decoder,  self.camera_head, self.register_token,
                                    self.match_decoder, self.match_head])
        if ckpt is not None:
            if ckpt.endswith('.safetensors'):
                from safetensors.torch import load_file
                checkpoint = load_file(ckpt)
            else:
                checkpoint = torch.load(ckpt, weights_only=False, map_location='cpu')

            res = self.load_state_dict(checkpoint, strict=False)
            print(f'[Pi3] Load checkpoints from {ckpt}: {res}')

            del checkpoint
            torch.cuda.empty_cache()

    def decode(self, hidden, N, H, W):
        BN, hw, _ = hidden.shape
        B = BN // N

        final_output = []
        
        hidden = hidden.reshape(B*N, hw, -1)

        register_token = self.register_token.repeat(B, N, 1, 1).reshape(B*N, *self.register_token.shape[-2:])

        # Concatenate special tokens with patch tokens
        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]

        if self.pos_type.startswith('rope'):
            pos = self.position_getter(B * N, H//self.patch_size, W//self.patch_size, hidden.device)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * N, self.patch_start_idx, 2).to(hidden.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)
       
        for i in range(len(self.decoder)):
            blk = self.decoder[i]

            if i % 2 == 0:
                pos = pos.reshape(B*N, hw, -1)
                hidden = hidden.reshape(B*N, hw, -1)
            else:
                pos = pos.reshape(B, N*hw, -1)
                hidden = hidden.reshape(B, N*hw, -1)

            if i >= self.num_dec_blk_not_to_checkpoint and self.training:
                hidden = checkpoint(blk, hidden, xpos=pos, use_reentrant=False)
            else:
                hidden = blk(hidden, xpos=pos)

            if i+1 in [len(self.decoder)-1, len(self.decoder)]:
                final_output.append(hidden.reshape(B*N, hw, -1))

        return torch.cat([final_output[0], final_output[1]], dim=-1), pos.reshape(B*N, hw, -1)
    
    def forward(self, imgs,):

        device = imgs.device
        imgs = (imgs - self.image_mean) / self.image_std

        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // 14, W // 14
        
        # encode by dinov2
        imgs = imgs.reshape(B*N, _, H, W)
        hidden = self.encoder(imgs, is_training=True)

        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]
        encoder_output = hidden.clone()

        hidden, pos = self.decode(hidden, N, H, W)

        predictions = OrderedDict()
        if self.geo_prediction:
            point_hidden = self.point_decoder(hidden, xpos=pos)
            if self.train_conf:
                conf_hidden = self.conf_decoder(hidden, xpos=pos)
            camera_hidden = self.camera_decoder(hidden, xpos=pos)
            if self.use_global_points:
                context = hidden.reshape(B, N, patch_h*patch_w+self.patch_start_idx, -1)[:, 0:1].repeat(1, N, 1, 1).reshape(B*N, patch_h*patch_w+self.patch_start_idx, -1)
                global_point_hidden = self.global_points_decoder(hidden, context, xpos=pos, ypos=pos)

            with torch.amp.autocast(device_type='cuda', enabled=False):
                # local points
                point_hidden = point_hidden.float()
                ret = self.point_head([point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
                xy, z = ret.split([2, 1], dim=-1)
                z = torch.exp(z)
                local_points = torch.cat([xy * z, z], dim=-1)

                # confidence
                if self.train_conf:
                    conf_hidden = conf_hidden.float()
                    conf = self.conf_head([conf_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
                else:
                    conf = None
                    
                # camera
                camera_hidden = camera_hidden.float()
                camera_poses = self.camera_head(camera_hidden[:, self.patch_start_idx:], patch_h, patch_w).reshape(B, N, 4, 4)


                # Global points
                if self.use_global_points:
                    global_point_hidden = global_point_hidden.float()
                    global_points = self.global_point_head([global_point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
                else:
                    global_points = None
                
                # unproject local points using camera poses
                points = torch.einsum('bnij, bnhwj -> bnhwi', camera_poses, homogenize_points(local_points))[..., :3]
                # points = None
            
            geo_prediction = dict(
                points=points,
                local_points=local_points,
                conf=conf,
                camera_poses=camera_poses,
                global_points=global_points
            )
            predictions['geo_prediction'] = geo_prediction
        else:
            predictions['geo_prediction'] = None
        if not self.coarse_matching:
            return predictions

        ## perform match embeddings
        with torch.autocast(device_type="cuda", enabled=False):
            hidden_match = self.match_decoder(hidden, xpos=pos)
            hidden_match = hidden_match.view(B, N, -1, self.dec_embed_dim)[:, :, self.patch_start_idx:]

            attn_AB_logits, attn_AB, match_emb_AB = _compute_match_embeddings_multiview(
                f_A=hidden_match[:, 0].view(B, patch_h, patch_w, -1),
                f_B=hidden_match[:, 1:].view(B, N-1, patch_h, patch_w, -1),
                pos_emb_grid=get_pos_emb_grid(B, patch_h, patch_w, self.scale, self.omega),
                temp=0.1,
                B=B,
                H_A=patch_h,
                W_A=patch_w,
                H_B=patch_h,
                W_B=patch_w
            )

            
            warp_AB, confidence_AB = _compute_head_preds(
                encoder_feat_A=encoder_output.view(
                    B, N, patch_h, patch_w, self.dec_embed_dim)[:, 0:1].expand(
                        -1, N-1, -1, -1, -1),
                match_emb_AB=match_emb_AB,
                f_mv_A=hidden_match[:, 0:1].view(B, 1, patch_h, patch_w, -1),
                img_A=None,
                img_B=None,
                head=self.match_head,
            )
            down_sampled_h, down_sampled_w = int(H/self.matching_coarse_downsample), int(W/self.matching_coarse_downsample)
            warp_AB = warp_AB.view(B, N-1, down_sampled_h, down_sampled_w, 2)
            confidence_AB = confidence_AB.view(B, N-1, down_sampled_h, down_sampled_w, 1)
            pass
            coarse_matching_res = dict(
                    attn_AB=attn_AB,
                    attn_AB_logits=attn_AB_logits,
                    warp_AB=warp_AB,
                    confidence_AB=confidence_AB
                )
            
            predictions['coarse_matching_AB'] = coarse_matching_res
            if not self.fine_matching:
                return predictions

            else:
                
                # predictions['coarse_matching_AB'] = coarse_matching_res
                scale_factor = torch.tensor(
                    (W / self.anchor_width, H / self.anchor_height), device=device
                )
                refiner_features = self.refiner_features(imgs)
                for patch_size_str, refiner in self.refiners.items():
                    patch_size = int(patch_size_str)
                    
                    warp_AB, confidence_AB = _interpolate_warp_and_confidence(
                        warp=warp_AB.view(B*(N-1), *warp_AB.shape[2:]),
                        confidence=confidence_AB.view(B*(N-1), *confidence_AB.shape[2:]),
                        H=H,
                        W=W,
                        patch_size=patch_size,
                        zero_out_precision=False,
                    )
                    f_patch = refiner_features[patch_size]
                    _, H_patch, W_patch, C_patch = f_patch.shape
                    f_patch = f_patch.reshape(B, N, H_patch, W_patch, C_patch)
                    refiner_output_AB = refiner(
                        f_A=f_patch[:, 0], # (B, H_patch, W_patch, C_patch)
                        f_B=f_patch[:, 1:], # (B, N-1, H_patch, W_patch, C_patch))
                        prev_warp=warp_AB.view(B, (N-1), *warp_AB.shape[1:]), # (B, N-1)
                        prev_confidence=confidence_AB.view(B, (N-1), *confidence_AB.shape[1:]),
                        scale_factor=scale_factor,
                    )
                    predictions[f"refiner_{patch_size}_AB"] = refiner_output_AB
                    warp_AB = refiner_output_AB['warp']
                    confidence_AB = refiner_output_AB['confidence']
                predictions["warp_AB"] = warp_AB
                predictions["confidence_AB"] = confidence_AB

                return predictions


    def inference(self, imgs, imgs_ori, tracking_idx, save_mem=False):

        device = imgs.device
        imgs = (imgs - self.image_mean) / self.image_std

        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // 14, W // 14
        
        # encode by dinov2
        imgs = imgs.reshape(B*N, _, H, W)
        hidden = self.encoder(imgs, is_training=True)

        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]
        encoder_output = hidden.clone()

        hidden, pos = self.decode(hidden, N, H, W)

        point_hidden = self.point_decoder(hidden, xpos=pos)
        if self.train_conf:
            conf_hidden = self.conf_decoder(hidden, xpos=pos)
        camera_hidden = self.camera_decoder(hidden, xpos=pos)
        if self.use_global_points:
            context = hidden.reshape(B, N, patch_h*patch_w+self.patch_start_idx, -1)[:, 0:1].repeat(1, N, 1, 1).reshape(B*N, patch_h*patch_w+self.patch_start_idx, -1)
            global_point_hidden = self.global_points_decoder(hidden, context, xpos=pos, ypos=pos)

        with torch.amp.autocast(device_type='cuda', enabled=False):
            # local points
            point_hidden = point_hidden.float()
            ret = self.point_head([point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)

            # confidence
            if self.train_conf:
                conf_hidden = conf_hidden.float()
                conf = self.conf_head([conf_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
            else:
                conf = None
                
            # camera
            camera_hidden = camera_hidden.float()
            camera_poses = self.camera_head(camera_hidden[:, self.patch_start_idx:], patch_h, patch_w).reshape(B, N, 4, 4)


            # Global points
            if self.use_global_points:
                global_point_hidden = global_point_hidden.float()
                global_points = self.global_point_head([global_point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
            else:
                global_points = None
            
            # unproject local points using camera poses
            points = torch.einsum('bnij, bnhwj -> bnhwi', camera_poses, homogenize_points(local_points))[..., :3]
            # points = None

            # recover camera intrinsics
            intrinsic_normalized = get_intrinsic_normalized(local_points, masks=None)

            camera_poses_inv = se3_inverse(camera_poses)
            camera_relative_poses = camera_poses_inv[:, :, None, :, :] @ camera_poses[:, None, :, :, :]


        with torch.amp.autocast(device_type='cuda', enabled=False):

            # romav2 warp
            hidden_match = self.match_decoder(hidden, xpos=pos)
            hidden_match = hidden_match.view(B, N, -1, self.dec_embed_dim)[:, :, self.patch_start_idx:]

            num_track = len(tracking_idx)
            mask = torch.ones((num_track, N), dtype=torch.bool, device=hidden_match.device)
            mask[torch.arange(num_track), tracking_idx] = False

            hidden_tracking = hidden_match[:, tracking_idx].reshape(B*len(tracking_idx), patch_h, patch_w, -1)


            if save_mem:
                match_emb_AB_list = []
                for match_emb_idx in range(num_track):
                    other_indices = [i for i in range(N) if i != tracking_idx[match_emb_idx]]
                    match_emb_AB_list.append(to_cpu(_compute_match_embeddings_multiview(
                        f_A=hidden_tracking[match_emb_idx:match_emb_idx+1],
                        f_B=hidden_match[:, other_indices].view(B, N - 1, patch_h, patch_w, -1),
                        pos_emb_grid=get_pos_emb_grid(B, patch_h, patch_w, self.scale, self.omega),
                        temp=0.1,
                        B=B,
                        H_A=patch_h,
                        W_A=patch_w,
                        H_B=patch_h,
                        W_B=patch_w,
                        infer=True,
                    )))
                # match_emb_AB = torch.cat(match_emb_AB_list)
                # del match_emb_AB_list
                torch.cuda.empty_cache()
            else:
                hidden_expanded = hidden_match.expand(num_track, -1, -1, -1)
                hidden_others = hidden_expanded[mask].view(num_track, N - 1, patch_h, patch_w, -1)
                match_emb_AB = _compute_match_embeddings_multiview(
                    f_A=hidden_tracking,
                    f_B=hidden_others,
                    pos_emb_grid=get_pos_emb_grid(B*num_track, patch_h, patch_w, self.scale, self.omega),
                    temp=0.1,
                    B=B*num_track,
                    H_A=patch_h,
                    W_A=patch_w,
                    H_B=patch_h,
                    W_B=patch_w,
                    infer=True,
                )

            if save_mem:
                enc = encoder_output.view(B, N, patch_h, patch_w, -1)
                outputs = [
                    _compute_head_preds(
                        encoder_feat_A=enc[:, idx:idx+1].expand(-1, N-1, -1, -1, -1),
                        match_emb_AB=match_emb_AB_list[i].cuda(),
                        f_mv_A=hidden_match[:, idx:idx+1].view(B, 1, patch_h, patch_w, -1),
                        head=self.match_head
                    )
                    for i, idx in enumerate(tracking_idx)
                ]
                warp_AB_list, confidence_AB_list = zip(*outputs)
                warp_AB = torch.cat(warp_AB_list)
                confidence_AB = torch.cat(confidence_AB_list)
                del enc, warp_AB_list, confidence_AB_list
                torch.cuda.empty_cache()
            else:
                warp_AB, confidence_AB = _compute_head_preds(
                    encoder_feat_A=encoder_output.view(
                        B, N, patch_h, patch_w, self.dec_embed_dim)[:, tracking_idx].view(
                            num_track, 1, patch_h, patch_w, self.dec_embed_dim).expand(
                            -1, N-1, -1, -1, -1),
                    match_emb_AB=match_emb_AB,
                    f_mv_A=rearrange(hidden_match[:, tracking_idx], 'b n (h w) c -> n b h w c', h=patch_h, w=patch_w),
                    img_A=None,
                    img_B=None,
                    head=self.match_head,
                )
                del match_emb_AB
            down_sampled_h, down_sampled_w = int(H/self.matching_coarse_downsample), int(W/self.matching_coarse_downsample)
            warp_AB = warp_AB.view(B*num_track, N-1, down_sampled_h, down_sampled_w, 2)
            confidence_AB = confidence_AB.view(B*num_track, N-1, down_sampled_h, down_sampled_w, 1)
            
            coarse_matching_res = dict(
                    warp_AB=warp_AB,
                    confidence_AB=confidence_AB
                )

            # fine matching
            imgs_hig_res = imgs_ori.cuda()
            imgs_hig_res = (imgs_hig_res - self.image_mean) / self.image_std
            
            _, _, _, H_high, W_high = imgs_hig_res.shape
            imgs_hig_res = imgs_hig_res.reshape(B*N, _, H_high, W_high)
            # predictions['coarse_matching_AB'] = coarse_matching_res
            scale_factor = torch.tensor(
                (W_high / self.anchor_width, H_high / self.anchor_height), device=hidden_match.device
            )

            if save_mem:
                refiner_features_list = []
                for i in range(N):
                    refiner_features_list.append(self.refiner_features(imgs_hig_res[i:i+1]))
                keys = refiner_features_list[0].keys()

                refiner_features = {
                    k: torch.cat([d[k] for d in refiner_features_list], dim=0)  # -> (111, ...)
                    for k in keys
                }
                del refiner_features_list
            else:
                refiner_features = self.refiner_features(imgs_hig_res)
            for patch_size_str, refiner in self.refiners.items():
                torch.cuda.empty_cache()
                patch_size = int(patch_size_str)
                
                warp_AB, confidence_AB = _interpolate_warp_and_confidence(
                    warp=warp_AB.view(B*num_track*(N-1), *warp_AB.shape[2:]),
                    confidence=confidence_AB.view(B*num_track*(N-1), *confidence_AB.shape[2:]),
                    H=H_high,
                    W=W_high,
                    patch_size=patch_size,
                    zero_out_precision=False,
                )
                f_patch = refiner_features[patch_size]
                _, H_patch, W_patch, C_patch = f_patch.shape
                f_patch = f_patch.reshape(B, N, H_patch, W_patch, C_patch)


                # f_patch_expanded = f_patch.expand(num_track, -1, -1, -1, -1)
                # f_patch_expanded_others = rearrange(f_patch_expanded[mask], '(b n) h w c -> b n h w c', b=B*num_track)
                f_patch_tracking = rearrange(f_patch[:, tracking_idx], 'b n h w c -> (b n) h w c')
                # avoid oom
                warp_AB = warp_AB.view(B*num_track, (N-1), *warp_AB.shape[-3:])
                confidence_AB = confidence_AB.view(B*num_track, (N-1), *confidence_AB.shape[-3:])
                warp_AB_list = []
                conf_AB_list = []
                for track_idx in range(num_track):
                    other_indices = [i for i in range(N) if i != tracking_idx[track_idx]]
                    if save_mem:
                        refiner_output_AB_list = [
                            refiner(
                                f_A=f_patch_tracking[track_idx:track_idx+1], # (B, H_patch, W_patch, C_patch)
                                f_B=f_patch[:, other_indices[i]:other_indices[i]+1], # (B, N-1, H_patch, W_patch, C_patch))
                                prev_warp=warp_AB[track_idx:track_idx+1, i:i+1], # (B, N-1)
                                prev_confidence=confidence_AB[track_idx:track_idx+1, i:i+1],
                                scale_factor=scale_factor,
                            ) for i in range(N-1)
                        ]
                        refiner_output_AB_keys = ['warp', 'confidence']
                        warp_AB_list.append(torch.cat([d['warp'] for d in refiner_output_AB_list], dim=1))
                        conf_AB_list.append(torch.cat([d['confidence'][..., 0:1] for d in refiner_output_AB_list], dim=1))
                        del refiner_output_AB_list
                        pass
                    else:
                        refiner_output_AB = refiner(
                            f_A=f_patch_tracking[track_idx:track_idx+1], # (B, H_patch, W_patch, C_patch)
                            f_B=f_patch[:, other_indices], # (B, N-1, H_patch, W_patch, C_patch))
                            prev_warp=warp_AB[track_idx:track_idx+1], # (B, N-1)
                            prev_confidence=confidence_AB[track_idx:track_idx+1],
                            scale_factor=scale_factor,
                        )

                        warp_AB_list.append(refiner_output_AB['warp'])
                        conf_AB_list.append(refiner_output_AB['confidence'][..., 0:1])
                        del refiner_output_AB
                warp_AB = torch.cat(warp_AB_list)
                confidence_AB = torch.cat(conf_AB_list)
                del warp_AB_list, conf_AB_list
                torch.cuda.empty_cache()

            full_warp = torch.empty(num_track, N, H, W, 2, device=warp_AB.device)
            full_warp[~mask] = get_normalized_grid(num_track, H, W, device=warp_AB.device)
            full_warp[mask] = warp_AB.view(-1, H, W, 2)
            full_conf = torch.empty((num_track, N, H, W, 1), device=warp_AB.device)
            full_conf[~mask] = torch.ones(num_track, H, W, 1, device=confidence_AB.device) * 10
            full_conf[mask] = confidence_AB.view(-1, H, W, 1)
            
            finer_matching_res = dict(
                    warp_AB=full_warp,
                    confidence_AB=full_conf
                )

        return dict(
            points=points,
            local_points=local_points,
            conf=conf,
            intrinsic_normalized=intrinsic_normalized,
            camera_poses=camera_poses,
            coarse_matching_AB=coarse_matching_res,
            finer_matching_AB=finer_matching_res,
            camera_relative_poses=camera_relative_poses
        )


if __name__ == '__main__':
    import numpy as np
    from torchvision.utils import save_image
    save_image((imgs.detach()*self.image_std+self.image_mean).cpu(), "img.png")
    def save_ply(points, colors, path):
        import open3d as o3d                
        if torch.is_tensor(points):
            points_visual = points.reshape(-1, 3).cpu().numpy()
        else:
            points_visual = points.reshape(-1, 3)
        if torch.is_tensor(colors):
            points_visual_rgb = colors.reshape(-1, 3).cpu().numpy()
        else:
            points_visual_rgb = colors.reshape(-1, 3)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_visual.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(points_visual_rgb.astype(np.float64))
        o3d.io.write_point_cloud(path, pcd, write_ascii=True)
    
    save_ply(points.detach(), (imgs.detach()*self.image_std+self.image_mean).permute(0, 2, 3, 1), "pts.ply")