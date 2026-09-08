import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import *
import math

from ..utils.geometry import homogenize_points, se3_inverse, depth_edge, get_pixel
from ..utils.alignment import align_points_scale

from datasets import __HIGH_QUALITY_DATASETS__, __MIDDLE_QUALITY_DATASETS__
__METRIC_DATASETS__ = ['GTASfm', 'ArkitScenes', 'WildRGBD', 'ScanNet', 'Scannetpp', 'Taskonomy', 'Hypersim', 'TartanAir', 'Habitat', 'replica', 'MatrixCity', 'DeepMVS', 'Spring', 'BlinkVision', 'omniworld', 'MidAir', 'Unreal4k', 'ParallelDomain4D', 'ase', 'Vkitti', 'Waymo', 'ArkitScenesHigh']
# ---------------------------------------------------------------------------
# Some functions from MoGe
# ---------------------------------------------------------------------------


def weighted_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(dim=dim, keepdim=keepdim).add(eps)

def _smooth(err: torch.FloatTensor, beta: float = 0.0) -> torch.FloatTensor:
    if beta == 0:
        return err
    else:
        return torch.where(err < beta, 0.5 * err.square() / beta, err - 0.5 * beta)

def angle_diff_vec3(v1: torch.Tensor, v2: torch.Tensor, eps: float = 1e-12):
    return torch.atan2(torch.cross(v1, v2, dim=-1).norm(dim=-1) + eps, (v1 * v2).sum(dim=-1))

# ---------------------------------------------------------------------------
# PointLoss: Scale-invariant Local Pointmap
# ---------------------------------------------------------------------------

class PointLoss(nn.Module):
    def __init__(self, local_align_res=4096):
        super().__init__()
        self.local_align_res = local_align_res
        self.criteria_local = nn.L1Loss(reduction='none')
        self.conf_loss_fn = torch.nn.BCEWithLogitsLoss()

    def prepare_ROE(self, pts, mask, target_size=4096):
        B, N, H, W, C = pts.shape
        output = []
        
        for i in range(B):
            valid_pts = pts[i][mask[i]]

            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)  # (1, 3, N1)
                # NOTE: Is is important to use nearest interpolate. Linear interpolate will lead to unstable result!
                valid_pts = F.interpolate(valid_pts, size=target_size, mode='nearest')  # (1, 3, target_size)
                valid_pts = valid_pts.squeeze(0).permute(1, 0)  # (target_size, 3)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)

            output.append(valid_pts)

        return torch.stack(output, dim=0)
    
    def noraml_loss(self, points, gt_points, mask):
        not_edge = ~depth_edge(gt_points[..., 2], rtol=0.03)
        mask = torch.logical_and(mask, not_edge)

        leftup, rightup, leftdown, rightdown = points[..., :-1, :-1, :], points[..., :-1, 1:, :], points[..., 1:, :-1, :], points[..., 1:, 1:, :]
        upxleft = torch.cross(rightup - rightdown, leftdown - rightdown, dim=-1)
        leftxdown = torch.cross(leftup - rightup, rightdown - rightup, dim=-1)
        downxright = torch.cross(leftdown - leftup, rightup - leftup, dim=-1)
        rightxup = torch.cross(rightdown - leftdown, leftup - leftdown, dim=-1)

        gt_leftup, gt_rightup, gt_leftdown, gt_rightdown = gt_points[..., :-1, :-1, :], gt_points[..., :-1, 1:, :], gt_points[..., 1:, :-1, :], gt_points[..., 1:, 1:, :]
        gt_upxleft = torch.cross(gt_rightup - gt_rightdown, gt_leftdown - gt_rightdown, dim=-1)
        gt_leftxdown = torch.cross(gt_leftup - gt_rightup, gt_rightdown - gt_rightup, dim=-1)
        gt_downxright = torch.cross(gt_leftdown - gt_leftup, gt_rightup - gt_leftup, dim=-1)
        gt_rightxup = torch.cross(gt_rightdown - gt_leftdown, gt_leftup - gt_leftdown, dim=-1)

        mask_leftup, mask_rightup, mask_leftdown, mask_rightdown = mask[..., :-1, :-1], mask[..., :-1, 1:], mask[..., 1:, :-1], mask[..., 1:, 1:]
        mask_upxleft = mask_rightup & mask_leftdown & mask_rightdown
        mask_leftxdown = mask_leftup & mask_rightdown & mask_rightup
        mask_downxright = mask_leftdown & mask_rightup & mask_leftup
        mask_rightxup = mask_rightdown & mask_leftup & mask_leftdown

        MIN_ANGLE, MAX_ANGLE, BETA_RAD = math.radians(1), math.radians(90), math.radians(3)

        loss = mask_upxleft * _smooth(angle_diff_vec3(upxleft, gt_upxleft).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_leftxdown * _smooth(angle_diff_vec3(leftxdown, gt_leftxdown).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_downxright * _smooth(angle_diff_vec3(downxright, gt_downxright).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_rightxup * _smooth(angle_diff_vec3(rightxup, gt_rightxup).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD)

        loss = loss.mean() / (4 * max(points.shape[-3:-1]))

        return loss

    def forward(self, pred, gt, father_cls=None):
        pred_local_pts = pred['local_points']
        B, N, H, W, _ = pred_local_pts.shape

        gt_local_pts = gt['local_points']
        valid_masks = gt['valid_masks']
        weights = gt_local_pts[..., 2]
        weights = weights.clamp_min(0.1 * weighted_mean(weights, valid_masks, dim=(-2, -1), keepdim=True))
        weights = 1 / (weights + 1e-6)

        gt['weights'] = weights
        
        details = dict()
        final_loss = 0.0

        # alignment
        with torch.no_grad():
            xyz_pred_local = self.prepare_ROE(pred_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
            xyz_gt_local = self.prepare_ROE(gt_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
            xyz_weights_local = self.prepare_ROE((weights[..., None]).reshape(B, N, H, W, 1), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()[:, :, 0]

            S_opt_local = align_points_scale(xyz_pred_local, xyz_gt_local, xyz_weights_local)
            S_opt_local[S_opt_local <= 0] *= -1

        details = {}
        final_loss = 0.0

        aligned_pred_local_pts = S_opt_local.view(B, 1, 1, 1, 1) * pred_local_pts
        pred['aligned_local_points'] = aligned_pred_local_pts

        # local point loss
        local_pts_loss = self.criteria_local(aligned_pred_local_pts[valid_masks].float(), gt_local_pts[valid_masks].float()) * weights[valid_masks].float()[..., None]
        details['local_pts_loss'] = local_pts_loss.mean()

        pix = torch.from_numpy(get_pixel(H, W).T.reshape(H, W, 3)).to(gt_local_pts.device).float()[:, :].repeat(B, N, 1, 1, 1)
        gt_rays = torch.einsum('bnij, bnhwj -> bnhwi', torch.inverse(gt['camera_intrinsics']), pix)[..., :2]
        rays_loss = F.l1_loss(pred['rays'][..., :2].clone(), gt_rays)
        final_loss += rays_loss
        details['rays_loss'] = rays_loss

        depth_loss = local_pts_loss[..., 2].mean()
        details['depth_loss'] = depth_loss
        final_loss += depth_loss

        # Sparse depth loss
        # use_depth_mask = pred['use_depth_mask'] if pred['use_depth_mask'] is not None else torch.zeros((B, N), device=gt_local_pts.device, dtype=torch.bool)
        # sparse_depth_masks = torch.logical_and(valid_masks, gt['sparse_depth_masks'])
        # sparse_depth_masks[~use_depth_mask] = 0
        # if sparse_depth_masks.sum() > 0:
        #     sparse_depth_loss = (self.criteria_local(aligned_pred_local_pts[..., 2][sparse_depth_masks].float(), gt_local_pts[..., 2][sparse_depth_masks].float()) * weights[sparse_depth_masks].float()).mean()
        # else:
        #     sparse_depth_loss = 0.0 * aligned_pred_local_pts.mean()
        sparse_depth_loss = (self.criteria_local(aligned_pred_local_pts[..., 2][valid_masks].float(), gt_local_pts[..., 2][valid_masks].float()) * weights[valid_masks].float()).mean()
        details['sparse_depth_loss'] = sparse_depth_loss
        final_loss += sparse_depth_loss        

        # normal loss
        normal_batch_id = [i for i in range(len(gt['dataset_names'])) if gt['dataset_names'][i] in __HIGH_QUALITY_DATASETS__ + __MIDDLE_QUALITY_DATASETS__]
        if len(normal_batch_id) == 0:
            normal_loss =  0.0 * aligned_pred_local_pts.mean()
        else:
            normal_loss = self.noraml_loss(aligned_pred_local_pts[normal_batch_id], gt_local_pts[normal_batch_id], valid_masks[normal_batch_id])
        final_loss += normal_loss.mean()
        details['normal_loss'] = normal_loss.mean()

        # Metric loss
        metric_batch = [i for i, x in enumerate(gt['dataset_names']) if x in __METRIC_DATASETS__]
        if len(metric_batch) > 0:
            gt_metric = S_opt_local[metric_batch] * gt['norm_factor'][metric_batch] / pred['norm_factor'][metric_batch]
            metric_loss = (torch.log1p(pred['metric'][metric_batch]) - torch.log1p(gt_metric.view(len(metric_batch), 1)))**2
            metric_loss = metric_loss.mean()
        else:
            metric_loss = 0.0 * pred['metric'].mean()
        final_loss += metric_loss.mean()
        details['metric_loss'] = metric_loss.mean()

        # probability loss
        pred_conf = pred['conf']
        scale = 50.0  # 对应 beta = 0.02
        pts_error = local_pts_loss.detach().mean(-1, keepdim=True)
        target_conf = torch.exp(-scale * pts_error)
        local_conf_loss = self.conf_loss_fn(pred_conf[valid_masks].float(), target_conf.float())

        sky_mask = father_cls.predict_sky_mask(gt['imgs'].reshape(B*N, 3, H, W)).reshape(B, N, H, W).clone()
        sky_mask = ~sky_mask
        sky_mask[valid_masks] = False
        if sky_mask.sum() == 0:
            sky_mask_loss = 0.0 * pred_conf.mean()
        else:
            sky_mask_loss = self.conf_loss_fn(pred_conf[sky_mask], torch.zeros_like(pred_conf[sky_mask]))
        
        final_loss += 0.05 * (local_conf_loss + sky_mask_loss)
        details['local_conf_loss'] = (local_conf_loss + sky_mask_loss)

        return final_loss, details, S_opt_local


# ---------------------------------------------------------------------------
# CameraLoss: Affine-invariant Camera Pose
# ---------------------------------------------------------------------------

class CameraLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.trans_weight = 10
        self.rot_weight = 0.1

        self.criteria_points = nn.L1Loss(reduction='none')

    def rot_ang_loss(self, R, Rgt, eps=1e-6):
        """
        Args:
            R: estimated rotation matrix [B, 3, 3]
            Rgt: ground-truth rotation matrix [B, 3, 3]
        Returns:  
            R_err: rotation angular error 
        """
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))  # handle numerical errors and NaNs
        # return R_err.mean()         # [0, 3.14]
        return R_err         # [0, 3.14]
    
    def forward(self, pred, gt, scale):
        B = gt['camera_poses'].shape[0]

        pred_pose = pred['camera_poses']
        gt_pose = gt['camera_poses']

        aligned_pred_local_points = pred['aligned_local_points']
        gt_local_points = gt['local_points']
        valid_masks = gt['valid_masks']
        weights = gt['weights']

        B, N, _, _ = pred_pose.shape

        pred_pose_align = pred_pose.clone()
        # pred_pose_align[..., :3, 3] *=  scale.view(B, 1, 1)
        
        pred_w2c = se3_inverse(pred_pose_align)
        gt_w2c = se3_inverse(gt_pose)
        
        pred_w2c_exp = pred_w2c.unsqueeze(2)
        pred_pose_exp = pred_pose_align.unsqueeze(1)
        
        gt_w2c_exp = gt_w2c.unsqueeze(2)
        gt_pose_exp = gt_pose.unsqueeze(1)
        
        pred_rel_all = torch.matmul(pred_w2c_exp, pred_pose_exp)
        gt_rel_all = torch.matmul(gt_w2c_exp, gt_pose_exp)

        mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)
        mask = mask[None].repeat(B, 1, 1)

        t_pred = pred_rel_all[..., :3, 3][mask, ...]
        R_pred = pred_rel_all[..., :3, :3][mask, ...]
        
        t_gt = gt_rel_all[..., :3, 3][mask, ...]
        R_gt = gt_rel_all[..., :3, :3][mask, ...]

        trans_loss = F.huber_loss(t_pred, t_gt, reduction='none', delta=0.1).reshape(B, N, (N-1), 3)
        
        rot_loss = self.rot_ang_loss(
            R_pred.reshape(-1, 3, 3), 
            R_gt.reshape(-1, 3, 3)
        ).reshape(B, N, (N-1))
        final_loss = 0.0
        details = {}
        details['trans_loss'] = trans_loss.mean()
        details['rot_loss'] = rot_loss.mean()
        final_loss += self.rot_weight * rot_loss.mean()
        # use_pose_mask = pred['use_pose_mask'] if 'use_pose_mask' in pred else torch.zeros((B, N), device=pred_pose.device, dtype=torch.bool)
        # use_pose_mask = use_pose_mask.unsqueeze(2) & use_pose_mask.unsqueeze(1)
        # use_pose_mask = use_pose_mask[mask].reshape(B, N, N-1)
        
        # details = {}
        # final_loss = 0.0
        # if use_pose_mask.sum() > 0:
        #     details['trans_loss_prior'] = trans_loss[use_pose_mask].mean()
        #     details['rot_loss_prior'] = rot_loss[use_pose_mask].mean()

        #     final_loss += self.trans_weight * trans_loss[use_pose_mask].mean() + self.rot_weight * rot_loss[use_pose_mask].mean()
        # else:
        #     details['trans_loss_prior'] = 0.0 * trans_loss.mean()
        #     details['rot_loss_prior'] = 0.0 * trans_loss.mean()

        # trans_loss = trans_loss * 0
        # if (~use_pose_mask).sum() > 0:
        #     # only supervise edge
        #     # non_edge_mask = gt['overlap_matrix'] < 0.01
        #     edge_weight = torch.ones_like(mask, device=gt_pose.device, dtype=torch.float32)
        #     # edge_weight[non_edge_mask] = 0.1
        #     edge_weight = edge_weight[mask].reshape(B, N, N-1)
        #     reweight_trans_loss = trans_loss*edge_weight[..., None]
        #     reweight_rot_loss = rot_loss*edge_weight

        #     details['trans_loss'] = trans_loss[~use_pose_mask].mean()
        #     details['rot_loss'] = rot_loss[~use_pose_mask].mean()

        #     details['edge_trans_loss'] = reweight_trans_loss[~use_pose_mask].mean()
        #     details['edge_rot_loss'] = reweight_rot_loss[~use_pose_mask].mean()
            
        #     final_loss += self.trans_weight * trans_loss[~use_pose_mask].mean() + self.rot_weight * rot_loss[~use_pose_mask].mean()
        #     # final_loss += self.trans_weight * reweight_trans_loss[~use_pose_mask].mean() + self.rot_weight * reweight_rot_loss[~use_pose_mask].mean()
        # else:
        #     details['trans_loss'] = 0.0 * trans_loss.mean()
        #     details['rot_loss'] = 0.0 * trans_loss.mean()

        # # -------------------------  Unproject loss  -------------------------
        # # aligned_local_pts, gt_pts_cam: B x N x H x W x 3
        # pred_rel_pts = torch.einsum('bnmij, bmhwj -> bnmhwi', pred_rel_all, homogenize_points(aligned_pred_local_points))[..., :3]
        # gt_rel_pts = torch.einsum('bnmij, bmhwj -> bnmhwi', gt_rel_all, homogenize_points(gt_local_points))[..., :3]
        # B, N, _, H, W, _ = gt_rel_pts.shape

        # identity_mask = ~torch.eye(N, dtype=torch.bool, device=gt_rel_pts.device) # Shape: N x N, 对角线为 False
        # identity_mask = identity_mask.view(1, N, N, 1, 1).expand(B, N, N, H, W)

        # user_mask_expanded = valid_masks.unsqueeze(1).expand(B, N, N, H, W)
        # weights_expanded = weights.unsqueeze(1).expand(B, N, N, H, W)
        # final_mask = identity_mask & user_mask_expanded & gt['overlap_mask']

        # unproject_loss_all_points = self.criteria_points(pred_rel_pts.float(), gt_rel_pts.float()).mean(dim=-1)
        # weighted_point_loss = unproject_loss_all_points * weights_expanded.float()
        # weighted_point_loss[~final_mask] = 0.0
        # sum_point_loss_ij = weighted_point_loss.sum(dim=(-1, -2))
        # num_valid_points_ij = final_mask.sum(dim=(-1, -2)).float()
        # avg_unproject_loss_ij = sum_point_loss_ij / (num_valid_points_ij + 1e-6) # Shape (B, N, N)

        # final_loss += avg_unproject_loss_ij.mean() * 0.5
        # details['unproject_loss'] = avg_unproject_loss_ij.mean()

        return final_loss, details

## Matching loss Coarse stage
class RoMav2CoarseLoss(nn.Module):
    def __init__(self, patch_size=14, w_warp=10.0, w_overlap=1, w_nll=0.1, stride=4):
        """
        patch_size: 下采样倍数 (308/22 = 14)
        w_warp: 回归损失权重
        w_overlap: 置信度损失权重
        """
        super().__init__()
        self.patch_size = patch_size
        self.w_warp = w_warp
        self.w_overlap = w_overlap
        self.w_nll = w_nll
        # 鲁棒回归参数 (论文 Eq. 7)
        self.alpha = 0.5
        self.c = 1e-3
        self.stride = stride

    def robust_regression_loss(self, pred, target, mask):
        # i * c
        eps = self.stride * self.c 
        diff = (pred - target).pow(2).sum(-1) 
        # (r^2 + eps^2)^(alpha)  其中 alpha 论文里对应 alpha/2
        loss = (diff + eps**2).pow(self.alpha) 
        if (loss * mask).sum() / (mask.sum() + 1e-8) > 100:
            pass
        return (loss * mask).sum() / (mask.sum() + 1e-8)

    def _interpolate(self, warp, mask, size):
        # warp: [B, 2, H, W], mask: [B, 1, H, W] (0或1)
        
        # 1. 把无效区域的值强制设为 0，防止 10^8 参与运算
        clean_warp = warp * mask 
        
        # 2. 对 (Warp * Mask) 进行插值 -> 得到有效值的累加和
        sum_warp = F.interpolate(clean_warp, size=size, mode='bilinear')
        
        # 3. 对 Mask 本身进行插值 -> 得到每个像素受多少比例的有效值贡献
        sum_mask = F.interpolate(mask, size=size, mode='bilinear')
        
        # 4. 恢复数值：总和 / 贡献比例
        # 用 1e-8 防止除以 0
        return sum_warp / (sum_mask + 1e-8), sum_mask

    def forward(self, pred_dict, gt_dict):
        """
        参数:
            pred_dict:
                attn_AB_logits: (B, N-1, HA, WA, HB, WB) - 匹配 Logits 或概率
                warp_AB: (B, N-1, H, W, 2) - 预测的 Warp
                confidence_AB: (B, N-1, H, W, 1) - 预测的置信度
            gt_warps: (B, N-1, H, W, 2) - 几何投影得到的 Warp (-1 to 1)
            gt_confs: (B, N-1, H, W) - 可见性掩码 (warp_confs)
            gt_masks: (B, N-1, H, W) - 数据有效掩码 (valid_masks)
        """

        gt_warps = gt_dict["warp"]
        gt_confs = gt_dict["warp_conf"]
        gt_masks = gt_dict["warp_mask"]


        # 获取维度信息
        B, N_minus_1, HA, WA, HB, WB = pred_dict["attn_AB_logits"].shape
        _, _, H_pred, W_pred, _ = pred_dict["warp_AB"].shape
        _, _, H_orig, W_orig, _ = gt_warps.shape
        device = gt_warps.device

        # ---------------------------------------------------------
        # 1. L_NLL (负对数似然损失) - Patch 级别
        # ---------------------------------------------------------
        # 将 B 和 N-1 合并，视为一个大的 batch
        # (B*(N-1), HA, WA, HB, WB)
        attn_AB_logits = pred_dict["attn_AB_logits"].reshape(-1, HA, WA, HB, WB)
        
        # 对 GT 进行下采样：取每个 Patch 的中心像素点
        # 计算中心点坐标索引
        grid_y, grid_x = torch.meshgrid(
            torch.arange(HA, device=device) * self.patch_size + self.patch_size // 2,
            torch.arange(WA, device=device) * self.patch_size + self.patch_size // 2,
            indexing='ij'
        )
        
        # 采样 Patch 中心点的 GT Warp 和可见性
        # (B*(N-1), HA, WA, 2)
        flat_gt_warps = gt_warps.reshape(-1, H_orig, W_orig, 2)
        gt_warps_sampled = flat_gt_warps[:, grid_y, grid_x] 
        
        flat_gt_confs = gt_confs.reshape(-1, H_orig, W_orig)
        gt_confs_sampled = flat_gt_confs[:, grid_y, grid_x] 
        
        # 将 [-1, 1] 的 Warp 坐标映射到 B 图的 [0, HB-1, 0, WB-1] 网格索引
        gt_x_in_B = (gt_warps_sampled[..., 0] + 1) / 2 * (WB - 1)
        gt_y_in_B = (gt_warps_sampled[..., 1] + 1) / 2 * (HB - 1)
        
        # 生成分类标签：离散化的 1D 索引
        target_indices = torch.round(gt_y_in_B).long() * WB + torch.round(gt_x_in_B).long()
        target_indices = target_indices.reshape(-1)
        
        # 准备 Logits 
        # 注意：如果模型输出已经是概率，需取 log 以符合 CrossEntropy 的输入要求
        # 这里假设输出是原始打分（Logits）
        logits = attn_AB_logits.reshape(-1, HB * WB)
        
        # 只有在可见（conf=1）的 Patch 中心才计算 NLL
        nll_valid_mask = gt_confs_sampled.reshape(-1) > 0.5
        
        if nll_valid_mask.sum() > 0:
            loss_nll = F.cross_entropy(logits[nll_valid_mask], target_indices[nll_valid_mask])
        else:
            loss_nll = torch.tensor(0.0, device=device)

        # # 处理分辨率不匹配
        flat_gt_warps_permuted = flat_gt_warps.permute(0, 3, 1, 2)
        # gt_warps_low = F.interpolate(flat_gt_warps_permuted, size=(H_pred, W_pred), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
        gt_warps_low, gt_masks_low = self._interpolate(flat_gt_warps_permuted, gt_masks.reshape(-1, 1, H_orig, W_orig), (H_pred, W_pred))
        
        gt_warps_low = gt_warps_low.permute(0, 2, 3, 1)
        gt_masks_low = gt_masks_low.squeeze(1) # (B*(N-1), H_pred, W_pred)

        # gt_confs, gt_masks: (B*(N-1), 1, H, W) -> (B*(N-1), H_pred, W_pred)
        # 掩码类数据建议用 nearest 保持 0/1 特性
        gt_confs_low = F.interpolate(flat_gt_confs.unsqueeze(1), size=(H_pred, W_pred), mode='nearest').squeeze(1)
        

        # ---------------------------------------------------------
        # 2. L_warp (回归损失) - 像素级别
        # ---------------------------------------------------------
        pred_warp = pred_dict["warp_AB"].reshape(-1, H_pred, W_pred, 2)
        warp_mask = (gt_confs_low > 0.999) & (gt_masks_low > 0.999)
        loss_warp = self.robust_regression_loss(pred_warp, gt_warps_low, warp_mask)

        # Evaluation-only endpoint error in target-image pixels. Both tensors are
        # normalized target coordinates, so no scale/pose alignment is applied.
        # Use exactly the same covisible and data-valid mask as L_warp.
        warp_delta_px = pred_warp.detach() - gt_warps_low.detach()
        warp_delta_px[..., 0] *= max(W_orig - 1, 1) / 2.0
        warp_delta_px[..., 1] *= max(H_orig - 1, 1) / 2.0
        endpoint_error_px = torch.linalg.vector_norm(warp_delta_px, dim=-1)
        epe_sum_px = endpoint_error_px[warp_mask].sum()
        epe_valid = warp_mask.sum()
        # ---------------------------------------------------------
        # 3. L_overlap (置信度损失) - 像素级别
        # ---------------------------------------------------------
        pred_conf = pred_dict["confidence_AB"].reshape(-1, H_pred, W_pred)
        loss_overlap = F.binary_cross_entropy_with_logits(pred_conf, gt_confs_low.float(), reduction='none')
        loss_overlap = (loss_overlap * gt_masks_low.float()).sum() / (gt_masks_low.sum() + 1e-8)

        # ---------------------------------------------------------
        # 4. 总损失汇总
        # ---------------------------------------------------------
        total_loss = self.w_nll * loss_nll + self.w_warp * loss_warp + self.w_overlap * loss_overlap

        loss_detail = {
            "coarse_total_loss": total_loss,
            "coarse_loss_nll": loss_nll,
            "coarse_loss_warp": loss_warp,
            "coarse_loss_overlap": loss_overlap,
            "coarse_epe_sum_px": epe_sum_px,
            "coarse_epe_valid": epe_valid,
        }


        return total_loss, loss_detail


## Matching loss refiner stage
class RoMav2RefinerLoss(nn.Module):
    def __init__(self,
                patch_size=14,
                w_warp=10.0,
                w_overlap=0.1,
                w_precision=0.001,
                stride=[4, 2, 1],
                precision_residual_thresh_px=8
                ):
        """
        patch_size: 下采样倍数 (308/22 = 14)
        w_warp: 回归损失权重
        w_overlap: 置信度损失权重
        """
        super().__init__()
        self.patch_size = patch_size
        self.w_warp = w_warp
        self.w_overlap = w_overlap
        # 鲁棒回归参数 (论文 Eq. 7)
        self.alpha = 0.5
        self.c = 1e-3
        self.stride = stride
        self.w_precision = w_precision
        self.precision_residual_thresh_px = precision_residual_thresh_px

    def robust_regression_loss(self, pred, target, mask, stride):
        # i * c
        eps = stride * self.c 
        diff = (pred - target).pow(2).sum(-1) 
        # (r^2 + eps^2)^(alpha)  其中 alpha 论文里对应 alpha/2
        loss = (diff + eps**2).pow(self.alpha) 
        if (loss * mask).sum() / (mask.sum() + 1e-8) > 100:
            pass
        return (loss * mask).sum() / (mask.sum() + 1e-8)

    def _interpolate(self, warp, mask, size):
        # warp: [B, 2, H, W], mask: [B, 1, H, W] (0或1)
        
        # 1. 把无效区域的值强制设为 0，防止 10^8 参与运算
        clean_warp = warp * mask 
        
        # 2. 对 (Warp * Mask) 进行插值 -> 得到有效值的累加和
        sum_warp = F.interpolate(clean_warp, size=size, mode='bilinear')
        
        # 3. 对 Mask 本身进行插值 -> 得到每个像素受多少比例的有效值贡献
        sum_mask = F.interpolate(mask, size=size, mode='bilinear')
        
        # 4. 恢复数值：总和 / 贡献比例
        # 用 1e-8 防止除以 0
        return sum_warp / (sum_mask + 1e-8), sum_mask
    def prec_mat_from_prec_params(self, p: torch.Tensor) -> torch.Tensor:
        P = p.new_zeros(p.shape[0], p.shape[1], p.shape[2], 2, 2)
        P[..., 0, 0] = p[..., 0]
        P[..., 1, 0] = p[..., 1]
        P[..., 0, 1] = p[..., 1]
        P[..., 1, 1] = p[..., 2]
        return P

    def forward(self, pred_dict, gt_dict):


        gt_warps = gt_dict["warp"]
        gt_confs = gt_dict["warp_conf"]
        gt_masks = gt_dict["warp_mask"]

        total_loss = 0
        loss_warp_total = 0
        loss_overlap_total = 0
        loss_precision_total = 0
        for stride in self.stride:
            pred_res = pred_dict[f'refiner_{stride}_AB']
            # 获取维度信息
            B, N_minus_1, H_pred, W_pred, _ = pred_res["warp"].shape
            _, _, H_orig, W_orig, _ = gt_warps.shape
            device = gt_warps.device

            # # 处理分辨率不匹配
            flat_gt_warps = gt_warps.reshape(-1, H_orig, W_orig, 2)
            flat_gt_warps_permuted = flat_gt_warps.permute(0, 3, 1, 2)
            # gt_warps_low = F.interpolate(flat_gt_warps_permuted, size=(H_pred, W_pred), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            gt_warps_low, gt_masks_low = self._interpolate(flat_gt_warps_permuted, gt_masks.reshape(-1, 1, H_orig, W_orig), (H_pred, W_pred))
            
            flat_gt_confs = gt_confs.reshape(-1, H_orig, W_orig)
            gt_warps_low = gt_warps_low.permute(0, 2, 3, 1)
            gt_masks_low = gt_masks_low.squeeze(1) # (B*(N-1), H_pred, W_pred)

            # gt_confs, gt_masks: (B*(N-1), 1, H, W) -> (B*(N-1), H_pred, W_pred)
            # 掩码类数据建议用 nearest 保持 0/1 特性
            gt_confs_low = F.interpolate(flat_gt_confs.unsqueeze(1), size=(H_pred, W_pred), mode='nearest').squeeze(1)
            

            # ---------------------------------------------------------
            # 2. L_warp (回归损失) - 像素级别
            # ---------------------------------------------------------
            pred_warp = pred_res["warp"].reshape(-1, H_pred, W_pred, 2)
            warp_mask = (gt_confs_low > 0.999) & (gt_masks_low > 0.999)
            loss_warp = self.robust_regression_loss(pred_warp, gt_warps_low, warp_mask, stride)
            # ---------------------------------------------------------
            # 3. L_overlap (置信度损失) - 像素级别
            # ---------------------------------------------------------
            pred_conf = pred_res["confidence"][..., 0].reshape(-1, H_pred, W_pred)
            loss_overlap = F.binary_cross_entropy_with_logits(pred_conf, gt_confs_low.float(), reduction='none')
            loss_overlap = (loss_overlap * gt_masks_low.float()).sum() / (gt_masks_low.sum() + 1e-8)


            # ---- 3) precision loss：RoMa v2 NLL（detach residual），只在 valid&covisible 且 |r|<阈值 上 ----
            # precision params: (B*,Hs,Ws,3)
            # pred_prec_params = pred_res["confidence"][..., 1:].reshape(-1, H_pred, W_pred, 3)
            # #pred_prec_params = pred_res["confidence"][..., 1:].reshape(-1, H_pred, W_pred, 3)
            # #P = self.prec_mat_from_prec_params(pred_prec_params[..., :-1])  # (B*,Hs,Ws,2,2)
            # # residual in pixel units? 这里 residual 是 warp 的差（归一化坐标系）。
            # # RoMa v2 论文里 residual 是 “pixel residual”。如果你 pred_warp/gt_warp 是 [-1,1] 归一化坐标，
            # # 需要换算到像素：dx_px = dx_norm*(W_pred-1)/2, dy_px = dy_norm*(H_pred-1)/2
            # r = (pred_warp - gt_warps_low).detach()  # (B*,Hs,Ws,2)
            # r_px = r.clone()
            # r_px[..., 0] = r[..., 0] * (W_pred - 1) / 2.0
            # r_px[..., 1] = r[..., 1] * (H_pred - 1) / 2.0

            # r_norm = torch.linalg.norm(r_px, dim=-1)  # (B*,Hs,Ws)

            # prec_mask = (gt_masks_low > 0.5) & (gt_confs_low > 0.5) & (r_norm < self.precision_residual_thresh_px/stride)
            # pm = prec_mask.float()

            # l00 = torch.sqrt(pred_prec_params[..., 0]) + 1e-6
            # l10 = pred_prec_params[..., 1]/l00
            # l11 = torch.sqrt(pred_prec_params[..., 2] - l10*l10) +1e-6

            # v0 = l00 * r_px[..., 0] + l10 * r_px[..., 1]
            # v1 = l11 * r_px[..., 1]
            # quad = v0**2 + v1**2
            # # quad = torch.einsum("...i,...ij,...j->...", r_px, P, r_px)   # (B*,Hs,Ws)
            # # logdet = torch.logdet(P)
            # logdet = 2*(torch.log(l00)+torch.log(l11))                             # (B*,Hs,Ws)

            # nll = 0.5 * quad - 0.5 * logdet   # 常数项 0.5*log(2π) 可省略
            # loss_precision = (nll * pm).sum() / (pm.sum() + 1e-8)
            # ---- accumulate ----
            loss_warp_total = loss_warp_total + loss_warp
            loss_overlap_total = loss_overlap_total + loss_overlap
            # loss_precision_total = loss_precision_total + loss_precision

        total_loss = (
            self.w_warp * loss_warp_total
            + self.w_overlap * loss_overlap_total
            # + self.w_precision * loss_precision_total
        )
        loss_detail = {
            "refiner_loss": total_loss,
            "refiner_loss_warp": loss_warp_total,
            "refiner_loss_overlap": loss_overlap_total,
            # "refiner_loss_precision": loss_precision_total,

        }

        return total_loss, loss_detail



# ---------------------------------------------------------------------------
# Final Loss
# ---------------------------------------------------------------------------

class Pi3Loss(nn.Module):
    def __init__(
        self,
        train_conf=False,
        coarse_matching=True,
        fine_matching=False,
        geo_prediction=False,
    ):
        super().__init__()
        self.point_loss = PointLoss()
        if train_conf:
            self.prepare_segformer()
        self.camera_loss = CameraLoss()
        self.coarse_matching= coarse_matching
        if coarse_matching:
            self.matching_loss = RoMav2CoarseLoss()
        self.fine_matching = fine_matching
        if fine_matching:
            self.refiner_matching_loss = RoMav2RefinerLoss()
        self.geo_prediction=geo_prediction
        self.use_pred_normalize=True



    def prepare_segformer(self):
        import sys
        sys.path.append('/mnt/bt/dengjunyuan/Programmes/MoGe')
        from moge.model.v2 import MoGeModel
        self.moge = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").cuda()    
        # self.segformer = EncoderDecoder()
        # self.segformer.load_state_dict(torch.load('ckpts/segformer.b0.512x512.ade.160k.pth.bin', map_location=torch.device('cpu'), weights_only=False)['state_dict'])
        # self.segformer = self.segformer.cuda()

    def predict_sky_mask(self, imgs):
        with torch.no_grad():
            output = self.moge.infer(imgs)
            output = output['mask']
        return output
    def prepare_gt(self, gt, ref_idxs=None):
        gt_pts = gt['pts3d']
        masks = gt['valid_mask']
        poses = gt['camera_pose']
        imgs    = gt['images']

        device = imgs.device
        B, N, H, W, _ = gt_pts.shape

        # transform to first frame camera coordinate
        if ref_idxs is None:
            w2c_target = se3_inverse(poses[:, 0])
        else:
            w2c_target = se3_inverse(poses[torch.arange(B, device=device), ref_idxs])
        gt_pts = torch.einsum('bij, bnhwj -> bnhwi', w2c_target, homogenize_points(gt_pts))[..., :3]
        poses = torch.einsum('bij, bnjk -> bnik', w2c_target, poses)

        extrinsics = se3_inverse(poses)
        gt_local_pts = torch.einsum('bnij, bnhwj -> bnhwi', extrinsics, homogenize_points(gt_pts))[..., :3]

        # normalize points
        valid_batch = masks.sum([-1, -2, -3]) > 0
        if valid_batch.sum() > 0:
            B_ = valid_batch.sum()
            all_pts = gt_local_pts[valid_batch].clone()
            all_pts[~masks[valid_batch]] = 0
            all_pts = all_pts.reshape(B_, N, -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor = all_dis.sum(dim=[-1, -2]) / (masks[valid_batch].float().sum(dim=[-1, -2, -3]) + 1e-8)

            gt_pts[valid_batch] = gt_pts[valid_batch] / norm_factor[..., None, None, None, None]
            gt_local_pts[valid_batch] = gt_local_pts[valid_batch] / norm_factor[..., None, None, None, None]
            poses = poses.clone()
            poses[valid_batch, ..., :3, 3] = poses[valid_batch, ..., :3, 3] / norm_factor[..., None, None]


        dataset_names = gt['dataset'][0]
        gt_intrs = gt['camera_intrinsics']

        # sparse_depth_masks = torch.stack([view['sparse_depth'] for view in gt], dim=1) > 0

        ret = dict(
            imgs=imgs,
            global_points=gt_pts,
            local_points=gt_local_pts,
            # sparse_depth_masks=sparse_depth_masks,
            valid_masks=masks,
            camera_poses=poses,
            camera_intrinsics=gt_intrs,
            dataset_names=dataset_names,
            norm_factor=norm_factor,
            overlap_mask=gt['overlap_mask'] if 'overlap_mask' in gt else None,
            overlap_matrix=gt['overlap_matrix'] if 'overlap_matrix' in gt else None
        )

        return ret
    
    def normalize_pred(self, pred, gt):
        masks = gt['valid_masks']
        local_points = pred['local_points']

        B, N, H, W, _ = local_points.shape
        
        if self.use_pred_normalize:
            # normalize predict points
            all_pts = local_points.clone()
            all_pts[~masks] = 0
            all_pts = all_pts.reshape(B, N, -1, 3)
            all_dis = all_pts.norm(dim=-1)
            norm_factor = all_dis.sum(dim=[-1, -2]) / (masks.float().sum(dim=[-1, -2, -3]) + 1e-8)
            norm_factor[masks.sum([-1, -2, -3]) == 0] = 1

            local_points  = local_points / norm_factor[..., None, None, None, None]

            pred['local_points'] = pred['local_points'] / norm_factor[..., None, None, None, None]
            pred['camera_poses'][..., :3, 3] /= norm_factor.view(B, 1, 1)
            pred['norm_factor'] = norm_factor


            pred['norm_factor'] = norm_factor
        else:
            pred['norm_factor'] = torch.ones((B,), device=local_points.device)

        return pred

    def forward(self, pred, gt_raw):
        final_loss = 0.0
        details = dict()
        if self.geo_prediction:
            gt = self.prepare_gt(gt_raw, ref_idxs=pred['ref_idxs'] if 'ref_idxs' in pred else None)
            geo_prediction = self.normalize_pred(pred['geo_prediction'], gt)



            # Local Point Loss
            point_loss, point_loss_details, scale = self.point_loss(geo_prediction, gt, self)
            final_loss += point_loss
            details.update(point_loss_details)

            # Camera Loss
            camera_loss, camera_loss_details = self.camera_loss(geo_prediction, gt, scale)
            final_loss += camera_loss
            final_loss += camera_loss
            details.update(camera_loss_details)

        if self.coarse_matching:
            loss_coarse, loss_detail_coarse = self.matching_loss(pred['coarse_matching_AB'], gt_raw)
        else:
            loss_coarse = 0.0
            loss_detail_coarse = {}
        if self.fine_matching:    
            loss_refiner, loss_detail_refiner = self.refiner_matching_loss(pred, gt_raw)
        else:
            loss_refiner = 0.0 
            loss_detail_refiner = {}
        
        final_loss += loss_coarse+loss_refiner
        details.update(loss_detail_coarse)
        details.update(loss_detail_refiner)
        details['total_loss'] = final_loss

        return final_loss, details
