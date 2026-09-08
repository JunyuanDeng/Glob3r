import torch
import numpy as np
from PIL import Image, ImageFile
import os.path as osp
from glob import glob
import joblib
import json
import random
import torch.distributed as dist
import torch.nn.functional as F
from torchvision.utils import save_image
import os

from .util import *
from .easy_dataset import EasyDataset
from .augmentation import get_image_augmentation
from .ranking import compute_ranking


Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

class Vggt_BaseDataset (EasyDataset):

    '''
    EasyDataset [ok] -> VggtDataset -> Specific Sub Dataset

    package some general functions for all sub datasets.
    '''

    def __init__(self,
                 dataset_label='',
                 annotation_location='',
                 depth_scale=1.0,
                 depth_valid_threshold=1e9,
                 min_percentile=-1,
                 max_percentile=99,
                 top_k=1.0,
                 common_config=None,
                 aug_seed=37,
                 fast_load=False,
                 rotation=None,
                 *args,
                 **kwargs):

        assert dataset_label != '' and annotation_location != '', 'Please specify a dataset and tell its annotation location ! ! !'
        #!hjr --------------------- For inheriting some properties by sub datasets ---------------------
        self.own_path ="/mnt/bt/datasets_supp/processed" if dataset_label != 'Co3dv2' else "/not/right"
        self.annotation_path = osp.join(self.own_path, "annotations")
        self.annotation_location = osp.join(self.annotation_path, annotation_location)
        if osp.exists(self.annotation_location):
            pass
        else:
            self.own_path ="/mnt/bt/datasets/vggtdata_from_lihao/vggt_datasets"
            self.annotation_path = osp.join(self.own_path, "annotations")
            self.annotation_location = osp.join(self.annotation_path, annotation_location)
        # if skip loading ranking.joblib, if so, calculate ranking while getitem
        self.fast_load = fast_load
        # 1 for clockwise rotation, 0 for counter-clockwise rotation. None for no rotation
        self.rotation = rotation
        # define some variables
        self.dataset_label = dataset_label
        self.depth_scale = depth_scale
        self.depth_valid_threshold = depth_valid_threshold
        self.min_percentile = min_percentile
        self.max_percentile = max_percentile
        if not dist.get_rank():
            print(f'==========================\nPreparing {self.dataset_label} dataset...')
        self._derive_sub_variables(kwargs['dset'])
        if not dist.get_rank():
            print('Found %d frames in %s (dset=%s)\n==========================' % (len(self.full_idxs), osp.join(self.annotation_location), kwargs['dset']))

        self.top_k = top_k
        self.random_rank = common_config.random_rank

        #!hjr --------------------- For Image Augmentation ---------------------
        # Controls whether to apply identical color jittering across all frames in a sequence
        self.cojitter = common_config.augs.cojitter
        # Probability of using shared jitter vs. frame-specific jitter
        self.cojitter_ratio = common_config.augs.cojitter_ratio
        # Initialize image augmentations (color jitter, grayscale, gaussian blur)
        self.image_aug = get_image_augmentation(
            color_jitter=common_config.augs.color_jitter,
            gray_scale=common_config.augs.gray_scale,
            gau_blur=common_config.augs.gau_blur,
        )

        # --- Optional Fixed Settings (useful for debugging) ---
        # Force each sequence to have exactly this many images (if > 0)
        self.fixed_num_images = common_config.fix_img_num
        # Force a specific aspect ratio for all images
        self.fixed_aspect_ratio = common_config.fix_aspect_ratio

        # --- Track Settings ---
        # Whether to include point tracks in the output
        self.load_track = common_config.load_track
        # Number of point tracks to include per sequence
        self.track_num = common_config.track_num

        # --- Mode Settings ---
        self.training = common_config.training

        #!hjr --------------------- For Image Processing ---------------------
        
        self.img_size = common_config.img_size
        self.patch_size = common_config.patch_size
        self.aug_scale = common_config.augs.scales
        self.rescale = common_config.rescale
        self.rescale_aug = common_config.rescale_aug
        self.landscape_check = common_config.landscape_check
        self.debug = bool(common_config.get("debug", False))

        #!hjr --------------------- Inherit from Dust3R ---------------------
        self.seed = aug_seed
        self._resolutions = []
        
    def __len__(self):
        return len(self.full_idxs)

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) == 3:
                idx, aspect_ratio, num = idx
            elif len(idx) == 2:
                idx, aspect_ratio = idx
                num = 1
            else:
                raise ValueError('idx size error ! ! !')
        else:
            raise TypeError('idx must be tuple ! ! !')

        # set-up the rng
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, '_rng'):
            seed = torch.initial_seed()  # this is different for each dataloader process
            self._rng = np.random.default_rng(seed=seed)

        views = self._get_views(idx, num)
        assert len(views) == num
        
        target_image_shape = self._get_target_shape(aspect_ratio)
        # Initialize lists to store concatenated data for each field
        img_list = []
        depthmap_list = []
        extrinsics_list = []
        camera_intrinsics_list = []
        pts3d_list = []
        cam_pts3d_list = []
        true_shape_list = []
        origin_shape_list = []
        valid_mask_list = []
        label_list = []
        instance_list = []

        for v, view in enumerate(views):
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self._process_one_image(
                view['img'],
                view['depthmap'],
                view['camera_pose'],
                view['camera_intrinsics'],
                view['original_size'],
                target_image_shape,
                filepath=view['filepath'],
                rotation=self.rotation
            )

            view['origin_shape'] = np.int32((view['original_size'][0], view['original_size'][1])) #! height, width
            view['true_shape'] = np.int32((image.shape[0], image.shape[1]))

            img_list.append(image)
            depthmap_list.append(depth_map)
            extrinsics_list.append(extri_opencv)
            camera_intrinsics_list.append(intri_opencv)
            pts3d_list.append(world_coords_points)
            cam_pts3d_list.append(cam_coords_points)
            valid_mask_list.append(point_mask)
            label_list.append(view['label'])
            instance_list.append(view['instance'])
            true_shape_list.append(view['true_shape'])
            origin_shape_list.append(view['origin_shape'])

        # Concatenate the lists along the first dimension (n)
        img = np.stack(img_list) #! n h w 3
        depthmap = np.stack(depthmap_list).astype(np.float32) #! n h w
        camera_extrinsics = np.stack(extrinsics_list).astype(np.float32)
        camera_pose=closed_form_inverse_se3(camera_extrinsics).astype(np.float32)
        camera_intrinsics = np.stack(camera_intrinsics_list).astype(np.float32)
        pts3d = np.stack(pts3d_list).astype(np.float32)
        cam_pts3d = np.stack(cam_pts3d_list).astype(np.float32)
        true_shape = np.array(true_shape_list)
        origin_shape = np.array(origin_shape_list)
        valid_mask = np.stack(valid_mask_list)



        # --- Apply Color Augmentation (training mode only) ---
        img = torch.from_numpy(img.astype(np.float32)).contiguous()
        img = img.permute(0,3,1,2).to(torch.get_default_dtype()).div(255) #! n 3 h w

        if self.training and self.image_aug is not None:
            if self.cojitter and self._rng.random() > self.cojitter_ratio:
                # Apply the same color jittering transformation to all frames
                img = self.image_aug(img)
            else:
                # Apply different color jittering to each frame individually
                for aug_img_idx in range(len(img)):
                    img[aug_img_idx] = self.image_aug(img[aug_img_idx])

        # convert to torch.Tensor
        depthmap = torch.from_numpy(depthmap)
        camera_extrinsics = torch.from_numpy(camera_extrinsics)
        camera_pose = torch.from_numpy(camera_pose)
        camera_intrinsics = torch.from_numpy(camera_intrinsics)
        pts3d = torch.from_numpy(pts3d)
        cam_pts3d = torch.from_numpy(cam_pts3d)
        valid_mask = torch.from_numpy(valid_mask)

        # compute the warp from first image to all left image. The shape would be (N-1, h, w, c)
        warp, warp_conf, warp_mask = self.compute_warps(
            depthmap,
            camera_intrinsics,
            camera_extrinsics,
            [(0,i) for i in range(1, len(depthmap))])

        if self.debug:
            os.makedirs("warp_res", exist_ok=True)
            warped_res = F.grid_sample(
                img[1:], warp, mode="bilinear", padding_mode="zeros", align_corners=False
            )
            warped_res[warp_conf.unsqueeze(1).repeat(1, 3, 1, 1)<0.5] = 0
            warped_res[warp_mask.unsqueeze(1).repeat(1, 3, 1, 1)<0.5] = 0
            save_image(img, f"warp_res/{self.dataset_label}_{idx:010d}_img.png")
            save_image(torch.cat([img[0:1], warped_res]), f"warp_res/{self.dataset_label}_{idx:010d}_img_warp.png")
            save_image(torch.cat([torch.ones((1, img.shape[-2], img.shape[-1])), warp_conf]).unsqueeze(1), f"warp_res/{self.dataset_label}_{idx:010d}_img_warp_conf.png")
            save_image(torch.cat([torch.ones((1, img.shape[-2], img.shape[-1])), warp_mask]).unsqueeze(1), f"warp_res/{self.dataset_label}_{idx:010d}_img_warp_mask.png")


        return dict(
                images=img, #(n, 3, h, w)
                depthmap=depthmap, #(n, h, w)
                camera_pose=camera_pose,
                extrinsics=camera_extrinsics, #(n, 3, 4)
                camera_intrinsics=camera_intrinsics, #(n, 3, 3)
                dataset=self.dataset_label,
                label=label_list,
                instance=instance_list,
                pts3d=pts3d, #(n, h, w, 3)
                cam_points=cam_pts3d,
                true_shape=true_shape,
                original_sizes=origin_shape,
                valid_mask=valid_mask,
                warp=warp,
                warp_conf=warp_conf,
                warp_mask=warp_mask,
            )

    def compute_warps(self, depths, Ks, w2cs, match_pairs, alpha=0.05):
        N, H, W = depths.shape
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing = 'ij')
        x, y = x.reshape(-1).type_as(depths), y.reshape(-1).type_as(depths)
        
        if w2cs.shape[1] == 3:  # (N, 3, 4) -> (N, 4, 4)
            bottom = torch.tensor([0, 0, 0, 1], device=w2cs.device, dtype=w2cs.dtype).view(1, 1, 4)
            w2cs = torch.cat([w2cs, bottom.expand(w2cs.shape[0], -1, -1)], dim=1)



        xyz = torch.stack([x, y, torch.ones_like(x)]) 
        cam_pts = torch.matmul(torch.inverse(Ks[:, :3, :3]), xyz[None] * depths.reshape(N, 1, -1))
        pts = torch.matmul(torch.inverse(w2cs), torch.cat([cam_pts, torch.ones_like(cam_pts[:, :1])], dim=1))
        
        warps = []
        warp_confs = []
        valid_masks = []
        for ref_id, src_id in match_pairs:
            ref_pts = pts[ref_id]   # (4, hw)
            ref_depth = depths[ref_id]  # (h, w)
            
            src_K = Ks[src_id]  # (3, 3)
            src_w2c = w2cs[src_id]  # (4, 4)
            src_depth = depths[src_id]
            
            src_cam_pts = torch.matmul(src_w2c, ref_pts)[:3]
            src_xyz = torch.matmul(src_K[:3, :3], src_cam_pts)
            src_xy = src_xyz[:2] / torch.where(src_xyz[2:]>0, src_xyz[2:], torch.ones_like(src_xyz[2:])*1e8)
            proj_depth = src_xyz[2]
            
            src_norm_x = 2 * src_xy[0] / (W - 1) - 1
            src_norm_y = 2 * src_xy[1] / (H - 1) - 1
            warp = torch.stack([src_norm_x, src_norm_y], dim=-1)
            # (hw, 2), (-1, 1)
            warps.append(warp.reshape(H, W, 2))
            
            src_warp_depth = torch.nn.functional.grid_sample(src_depth.unsqueeze(0).unsqueeze(0), warp.unsqueeze(0).unsqueeze(0), mode="bilinear", align_corners=False)
            src_warp_depth = src_warp_depth.reshape(-1)
            
            depth_conf = (proj_depth - src_warp_depth).abs() / (src_warp_depth + 1e-8)
            
            mask = (warp.abs()<=1).all(dim=-1) & (proj_depth>0) & (depth_conf<alpha)
            warp_confs.append(mask.reshape(H, W).float())
            
            valid_mask = (ref_depth>0) & (
                ((src_warp_depth>0) & (proj_depth>0) & (warp.abs()<=1).all(dim=-1)) | (warp.abs()>1).any(dim=-1)
                ).reshape(H, W)
            valid_masks.append(valid_mask.float())
            
        return torch.stack(warps, 0), torch.stack(warp_confs, 0), torch.stack(valid_masks, 0)


    def _get_target_shape(self, aspect_ratio):
        """
        Calculate the target shape based on the given aspect ratio.

        Args:
            aspect_ratio: Target aspect ratio

        Returns:
            numpy.ndarray: Target image shape [height, width]
        """
        short_size = int(self.img_size * aspect_ratio)
        small_size = self.patch_size

        # ensure the input shape is friendly to vision transformer
        if short_size % small_size != 0:
            short_size = (short_size // small_size) * small_size

        image_shape = np.array([short_size, self.img_size])
        return image_shape

    def _process_one_image(
        self,
        image,
        depth_map,
        extri_opencv,
        intri_opencv,
        original_size,
        target_image_shape,
        track=None,
        filepath=None,
        rotation=None,
        safe_bound=4,
    ):
        """
        Process a single image and its associated data.

        This method handles image transformations, depth processing, and coordinate conversions.

        Args:
            image (numpy.ndarray): Input image array
            depth_map (numpy.ndarray): Depth map array
            extri_opencv (numpy.ndarray): Extrinsic camera matrix (OpenCV convention)
            intri_opencv (numpy.ndarray): Intrinsic camera matrix (OpenCV convention)
            original_size (numpy.ndarray): Original image size [height, width]
            target_image_shape (numpy.ndarray): Target image shape after processing
            track (numpy.ndarray, optional): Optional tracking information. Defaults to None.
            filepath (str, optional): Optional file path for debugging. Defaults to None.
            safe_bound (int, optional): Safety margin for cropping operations. Defaults to 4.

        Returns:
            tuple: (
                image (numpy.ndarray): Processed image,
                depth_map (numpy.ndarray): Processed depth map,
                extri_opencv (numpy.ndarray): Updated extrinsic matrix,
                intri_opencv (numpy.ndarray): Updated intrinsic matrix,
                world_coords_points (numpy.ndarray): 3D points in world coordinates,
                cam_coords_points (numpy.ndarray): 3D points in camera coordinates,
                point_mask (numpy.ndarray): Boolean mask of valid points,
                track (numpy.ndarray, optional): Updated tracking information
            )
        """
        # Make copies to avoid in-place operations affecting original data
        image = np.copy(image)
        depth_map = np.copy(depth_map)
        extri_opencv = np.copy(extri_opencv)
        intri_opencv = np.copy(intri_opencv)
        if track is not None:
            track = np.copy(track)
        if rotation is not None:
            clockwise = rotation
            image, depth_map, extri_opencv, intri_opencv, track = rotate_90_degrees(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                clockwise=clockwise,
                track=track,
            )
        # Apply random scale augmentation during training if enabled
        if self.training and self.aug_scale:
            random_h_scale, random_w_scale = self._rng.uniform(
                self.aug_scale[0], self.aug_scale[1], size=2
            )
            # Avoid random padding by capping at 1.0
            random_h_scale = min(random_h_scale, 1.0)
            random_w_scale = min(random_w_scale, 1.0)
            aug_size = original_size * np.array([random_h_scale, random_w_scale])
            aug_size = aug_size.astype(np.int32)
        else:
            aug_size = original_size

        # Move principal point to the image center and crop if necessary
        image, depth_map, intri_opencv, track = crop_image_depth_and_intrinsic_by_pp(
            image, depth_map, intri_opencv, aug_size, track=track, filepath=filepath,
        )

        original_size = np.array(image.shape[:2])  # update original_size
        target_shape = target_image_shape

        # Handle landscape vs. portrait orientation
        rotate_to_portrait = False
        if self.landscape_check:
            # Switch between landscape and portrait if necessary
            if original_size[0] > 1.25 * original_size[1]:
                if (target_image_shape[0] != target_image_shape[1]) and (self._rng.random() > 0.5):
                    target_shape = np.array([target_image_shape[1], target_image_shape[0]])
                    rotate_to_portrait = True

        # Resize images and update intrinsics
        if self.rescale:
            image, depth_map, intri_opencv, track = resize_image_depth_and_intrinsic(
                image, depth_map, intri_opencv, target_shape, original_size, track=track,
                safe_bound=safe_bound,
                rescale_aug=self.rescale_aug
            )
        else:
            print("Not rescaling the images")

        # Ensure final crop to target shape
        image, depth_map, intri_opencv, track = crop_image_depth_and_intrinsic_by_pp(
            image, depth_map, intri_opencv, target_shape, track=track, filepath=filepath, strict=True,
        )

        # Apply 90-degree rotation if needed
        if rotate_to_portrait:
            assert self.landscape_check
            clockwise = self._rng.random() > 0.5
            image, depth_map, extri_opencv, intri_opencv, track = rotate_90_degrees(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                clockwise=clockwise,
                track=track,
            )

        # Convert depth to world and camera coordinates
        world_coords_points, cam_coords_points, point_mask = (
            depth_to_world_coords_points(depth_map, extri_opencv, intri_opencv)
        )

        return (
            image,
            depth_map,
            extri_opencv,
            intri_opencv,
            world_coords_points,
            cam_coords_points,
            point_mask,
            track,
        )

    def _derive_sub_variables(self, dset):

        def get_own_path(origin_path, own_path):
            origin_path = origin_path.split('/')
            origin_path[0] = own_path
            return osp.join(*origin_path)

        self.json_dict = {
            'rgb_paths': [],
            'depth_paths': [],
            'annotation_paths': [],
            'sky_mask_paths': [],
            'mask_paths': [],
            'outlier_mask_paths': [],
            # 'seg_mask_paths': [] # this is semantic label
        }

        self.joblib_dict = {
            'extrinsics': None,
            'intrinsics': None,
            'rankings': None,
            'max_depths': None,
            'depth_max': None,
            'depth_min': None,
            'sequence_info': None
        }

        self.full_idxs = []


        #!hjr --------------------- Path and File ---------------------
        dataset_location = osp.join(self.annotation_location, dset)
        files_json = [osp.basename(s) for s in glob(osp.join(dataset_location, '*.json'))]
        files_joblib = [osp.basename(s) for s in glob(osp.join(dataset_location, '*.joblib'))]
        
        #!hjr --------------------- File Content ---------------------
        for file in files_json:
            file_key = file.removesuffix('.json') 
            if file == "seg_mask_paths": # this is semantic label
                continue
            assert file_key in self.json_dict #!hjr check
            path2file = osp.join(dataset_location, file)

            with open(path2file, 'r', encoding='utf-8') as a:
                tmp = json.load(a)
            if self.own_path:
                tmp = [get_own_path(tmp[str(i)], self.own_path) for i in range(len(tmp))]
            else:
                tmp = [tmp[str(i)] for i in range(len(tmp))]

            self.json_dict[file_key] = tmp

        for file in files_joblib:
            file_key = file.removesuffix('.joblib')
            assert file_key in self.joblib_dict #!hjr check
            if self.fast_load and file_key == 'rankings':
                continue
            path2file = osp.join(dataset_location, file)
            self.joblib_dict[file_key] = joblib.load(path2file)

        self.full_idxs = list(range(len(self.json_dict['rgb_paths'])))
        self.mask_type = []
        for mask_type in ['sky_mask_paths', 'mask_paths', 'outlier_mask_paths']:
            if len(self.json_dict[mask_type]):
                self.mask_type.append(mask_type)
                


    def _get_views(self, index, num):
        # get the top num frames of the anchor frame
        anchor_frame = self.full_idxs[index]
        if self.fast_load:
            sequence_id = self.joblib_dict['sequence_info']['belongto_seq_list'][index]
            sequence_start, sequence_end = self.joblib_dict['sequence_info']['sequence_length'][sequence_id]
            sequence_length = sequence_end - sequence_start + 1
            if self.random_rank:
                top_k = self._rng.integers(min(num, self.top_k), max(num, self.top_k))
            else:
                top_k = self.top_k
            top_k = top_k if sequence_length > top_k else sequence_length
            extrinsics_in_this_sequence = np.stack(self.joblib_dict['extrinsics'][sequence_start:sequence_end+1])
            index_in_this_sequence = index - sequence_start
            rankings = compute_ranking(extrinsics_in_this_sequence, index_in_this_sequence)[0]
            rest_frame = rankings[1:top_k]+sequence_start
        else:
            if self.random_rank:
                top_k = self._rng.integers(min(num, self.top_k), max(num, self.top_k))
            else:
                top_k = self.top_k
            top_k = top_k if len(self.joblib_dict["rankings"][anchor_frame]) > top_k else len(self.joblib_dict["rankings"][anchor_frame])
            rest_frame = self.joblib_dict["rankings"][anchor_frame][1:top_k]
        replace_sampling = len(rest_frame) < num-1
        rest_frame_indexs = self._rng.choice(list(rest_frame), size=num-1, replace=replace_sampling).tolist()  
        full_idx = [anchor_frame] + rest_frame_indexs

        # load image and depth paths
        rgb_paths = [self.json_dict["rgb_paths"][i] for i in full_idx]
        depth_paths = [self.json_dict["depth_paths"][i] for i in full_idx]

        # load camera params according to different mode
        intrinsics_list = []
        extrinsics_list = []
        if self.joblib_dict["extrinsics"] == None:
            annotations = [self.json_dict["annotation_paths"][i] for i in full_idx]
            for annotation in annotations:
                if annotation.endswith('.npz'):
                    camera_params = np.load(annotation)
                    camera_pose = np.eye(4, dtype=np.float32)
                    camera_pose[:3, :3] = camera_params['R_cam2world']
                    camera_pose[:3, 3] = camera_params['t_cam2world']
                    extrinsics_list.append(camera_pose)
                    intrinsics_list.append(camera_params['intrinsics'])
                elif annotation.endswith('.json'):
                    with open(annotation, 'r') as f:
                        camera_params = json.load(f)
                        camera_pose = np.eye(4, dtype=np.float32)
                        camera_pose[:3, :3] = camera_params['R_cam2world']
                        camera_pose[:3, 3] = camera_params['t_cam2world']
                        extrinsics_list.append(camera_pose)
                        intrinsics_list.append(camera_params['camera_intrinsics'])
                else:
                    raise ValueError('Unknown annotation format')
        else:
            extrinsics_list = [self.joblib_dict["extrinsics"][i] for i in full_idx]
            intrinsics_list = [self.joblib_dict["intrinsics"][i] for i in full_idx]

        # load masks paths
        masks_paths_list = []
        inv_masks_paths_list = []
        for idx, mask_type in enumerate(self.mask_type):
            if mask_type == 'mask_paths':
                inv_masks_paths_list.append([self.json_dict[mask_type][i] for i in full_idx])
            else:
                masks_paths_list.append([self.json_dict[mask_type][i] for i in full_idx])

        max_depths_list = []
        if self.joblib_dict['max_depths'] != None:
            max_depths_list = [self.joblib_dict["max_depths"][i] for i in full_idx]

        views = []

        for i in range(num):
            impath = rgb_paths[i]
            depthpath = depth_paths[i]
            intrinsic = intrinsics_list[i]
            extrinsic = extrinsics_list[i]

            #!hjr special case for Arkit
            if self.dataset_label == 'ArkitScenes' or self.dataset_label == 'ArkitScenesHigh':
                fx, fy = intrinsic[2], intrinsic[3]
                cx, cy = intrinsic[4], intrinsic[5]
                intrinsic = np.array([
                    [fx, 0,  cx],
                    [0,  fy, cy],
                    [0,  0,   1]
                ], dtype=np.float32)


            rgb_image = read_image_cv2(impath) #! h w 3
            depthmap = read_depth(
                depthpath, 
                png_depth_scale=self.depth_scale, 
                valid_threshold=self.depth_valid_threshold,
                matrix_city=self.dataset_label.lower().startswith('matrix')) #! h w
            if self.joblib_dict["max_depths"] != None:
                max_depth = max_depths_list[i]
                depthmap = depthmap * np.nan_to_num(max_depth)
            #!hjr special case for Mapfree
            if self.dataset_label == 'Mapfree' or self.dataset_label == 'TartanAir': #!hjr negative depth value exists in Mapfree dataset
                depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)
                depthmap = np.clip(depthmap, 0, None)  #FIXME: add for all datasets?
                
            depthmap = threshold_depth_map(depthmap, min_percentile=self.min_percentile, max_percentile=self.max_percentile) 

            # processing mask files
            depth_mask = np.ones_like(depthmap, dtype=np.bool_)
            for idx, mask_path in enumerate(masks_paths_list):
                current_mask = cv2.imread(mask_path[i], cv2.IMREAD_GRAYSCALE) == 0 
                depth_mask &= current_mask
            for idx, mask_path in enumerate(inv_masks_paths_list):
                current_mask = cv2.imread(mask_path[i], cv2.IMREAD_GRAYSCALE) == 0
                current_mask = ~current_mask
                depth_mask &= current_mask
            depthmap[~depth_mask] = 0


            original_size = np.array(rgb_image.shape[:2])
            extri_opencv = np.array(extrinsic)
            intri_opencv = np.array(intrinsic)

            extri_opencv = closed_form_inverse_se3(extri_opencv[None])[0] #!hjr inverse c2w -> w2c

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                camera_pose=extri_opencv[:3],  #! w2c (3, 4) because for _process_one_image, the pose 
                camera_intrinsics=intri_opencv,
                original_size=original_size,
                label=impath,
                instance=osp.split(impath)[1],
                filepath=impath
                ))

        return views
