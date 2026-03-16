import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.sparse import lil_matrix, csc_matrix, diags
from sksparse.cholmod import cholesky
from queue import Queue
import tqdm
import torch
from torch import nn
import networkx as nx
from post_processing_utils.tree import BFS
from pi3.utils.geometry import homogenize_points
from dataset_vggt.util import closed_form_inverse_se3
from instantsfm.scene.defs import Ids2PairId, ViewGraph, PairId2Ids
from instantsfm.utils.l1_solver import L1Solver
from instantsfm.controllers.config import Config
from instantsfm.utils.cost_function import pairwise_cost
import pypose as pp
from pypose.optim.kernel import Huber
from bae.utils.pysolvers import PCG
from bae.optim import LM
from bae.autograd.function import TrackingTensor
from instantsfm.utils.cost_function import reproject_funcs
import pypose as pp
from instantsfm.scene.defs import get_camera_model_info, CameraModelId
from post_processing_utils.geometry import project_to_SO3_torch
from post_processing_utils.save_camera_traj import save_kitti_poses
import kornia

config = Config('colmap')
EPSILON = 1e-10

class LocalPostOptimization:

    def __init__(
        self,
        w_origin,
        h_origin,
        intrinsic_normalized
    ):
        self.w_origin = w_origin
        self.h_origin = h_origin
        self.intrinsic_normalized = intrinsic_normalized.clone()
        self.intrinsics = self.intrinsic_normalized.clone()
        self.intrinsics[:, 0] *= self.w_origin
        self.intrinsics[:, 1] *= self.h_origin

    def Initialize(
        self,
        poses,
        depths,
        poses_scales,
        depth_scales,
    ):

        local_points = []
        c2w_pose = []
        for image_idx in range(sorted(list(poses.keys()))):
            view_pose = poses[image_idx]
            view_depth = depths[image_idx]
            view_pose_scale = poses_scales[image_idx]
            view_depth_scale = depth_scales[image_idx]
            if view_pose == None or view_depth == None or view_pose_scale == None or view_depth == None:
                continue
            view_pose[:3, 3] *= view_pose_scale
            view_depth *= view_depth_scale

            c2w_pose.append(view_pose)
            local_points.append(view_depth)
        
        self.c2w_pose = torch.stack(c2w_pose)
        self.w2c_pose = closed_form_inverse_se3(self.c2w_pose)

        local_points = torch.stack(local_points)
        self.point_clouds_world = torch.einsum('nij, nhwj -> nhwi', self.c2w_pose, homogenize_points(local_points))[..., :3]

        self.rotation_estimated = self.w2c_pose[:, :3, :3].to(torch.float64)
        self.rotation_estimated = project_to_SO3_torch(self.rotation_estimated)
        self.translation_estimated_c2w = self.c2w_pose[:, :3, 3].to(torch.float64)
        self.N, self.h, self.w, _ = self.point_clouds_world.shape


    def build_tracks(
        self,
    
    ):
        intrinsic_normalized_inv = torch.inverse(self.intrinsic_normalized)
        tracks = {}
        points_3d_list = []
        camera_ray_list = []
        camera_ray_local_list = []
        points_indices = []
        camera_indices = []
        points_num = 0
        features_2d = []
        rgbs = []

        for center_img_idx, (center_img, matching_info) in enumerate(matching_dict.items()):
            window_index = max(0, (center_img-window_size)//window_size)
            window_start_index = window_size*window_index
            
            center_img_window_index = center_img - window_index*window_size
            
            coords = matching_info['coords'].squeeze()
            conf = matching_info['conf'].squeeze()
            vis = matching_info['vis'].squeeze()
            depth_conf = torch.stack(list(self.scale_per_center_image_dict[center_img]['depth_conf'].values())).squeeze()
            window_end_index = window_start_index + conf.shape[-2]
            # frame = torch.arange(coords.shape[0], device=coords.device)

            ## add tracking results outside the window
            center_img_keyframe_index = selected_idx.index(center_img)
            if keyframe_res!= None:
                outside_window_index = torch.logical_or(torch.tensor(selected_idx) > window_end_index, torch.tensor(selected_idx) < window_start_index)
                outside_coords = keyframe_res["tracking_result"]['fine_track_list'][center_img_keyframe_index][0, outside_window_index]
                outside_conf = keyframe_res["tracking_result"]['conf'][center_img_keyframe_index][0, outside_window_index]
                outside_vis = keyframe_res["tracking_result"]['vis'][center_img_keyframe_index][0, outside_window_index]
                outside_depth_conf = keyframe_res['conf'].squeeze()[outside_window_index]
            else:
                device = conf.device
                outside_window_index = torch.tensor([]).to(device).long()
                outside_coords = torch.tensor([]).to(device)
                outside_conf = torch.tensor([]).to(device)
                outside_vis = torch.tensor([]).to(device)
                outside_depth_conf = torch.tensor([]).to(device)

            # outside_frame = torch.arange(coords.shape[0], coords.shape[0]+outside_coords.shape[0], device=coords.device)

            ## concatenate tracking res inside and outside window
            coords_all = torch.cat([coords, outside_coords])/torch.tensor([scale_w, scale_h])[None, None]
            conf_all = torch.cat([conf, outside_conf])
            vis_all = torch.cat([vis, outside_vis])
            depth_conf_all = torch.cat([depth_conf, outside_depth_conf])




            # ys = coords[..., 1].clip(0, self.h - 1).long()
            # xs = coords[..., 0].clip(0, self.w - 1).long()
            # frames = torch.arange(ys.shape[0], device=ys.device).unsqueeze(1).expand_as(ys)
            # depth_conf = depth_conf[frames, ys, xs]
            ys = coords_all[..., 1].clip(0, self.h - 1).long()
            xs = coords_all[..., 0].clip(0, self.w - 1).long()
            frames = torch.arange(coords_all.shape[0], device=ys.device).unsqueeze(1).expand_as(ys)
            depth_conf_all = torch.sigmoid(depth_conf_all[frames, ys, xs])

            tracking_mask = (conf_all > tracking_conf_thres) & (vis_all > vis_thres) & (depth_conf_all > depth_conf_thres) & (coords_all[..., 0] <= self.w-1) & (coords_all[..., 1] <= self.h-1)

            num_points = conf.shape[-1]
            points_3d = torch.cat([self.point_clouds_global[window_start_index:window_end_index], self.point_clouds_global[torch.tensor(selected_idx)[outside_window_index]]])
            valid_K_inv = torch.cat([intrinsic_normalized_inv[window_start_index:window_end_index], intrinsic_normalized_inv[torch.tensor(selected_idx)[outside_window_index]]])
            rotation_c2w = torch.cat([self.rotation_estimated[window_start_index:window_end_index], self.rotation_estimated[torch.tensor(selected_idx)[outside_window_index]]])
            camera_index = torch.cat([torch.arange(window_start_index, window_end_index), torch.tensor(selected_idx)[outside_window_index]])
            image_related = torch.cat(
                [
                    imgs[window_start_index:window_end_index].to(points_3d.device),
                    imgs[torch.tensor(selected_idx)[outside_window_index]].to(points_3d.device)
                ]
            )
            for points_idx in range(num_points):
                valid_frame = tracking_mask[:, points_idx]
                valid_frame_number = valid_frame.sum()
                if valid_frame_number < 3:
                    continue
                valid_coords = coords_all[..., points_idx, :][valid_frame]
                valid_coords_round = valid_coords.round().long()
                batch_index = torch.arange(valid_frame_number, device=valid_coords_round.device)
                points_3d_valid = points_3d[valid_frame][batch_index, valid_coords_round[..., 1], valid_coords_round[..., 0]]
                rgb_valid = image_related[valid_frame][batch_index, :, valid_coords_round[..., 1], valid_coords_round[..., 0]]
                points_3d_list.append(points_3d_valid.mean(dim=0))
                features_2d.append(valid_coords)
                rgbs.append(rgb_valid.mean(dim=0))

                

                normalized_coords = valid_coords/torch.tensor([self.w, self.h])
                valid_K_inv_valid = valid_K_inv[valid_frame]
                camera_ray_local =  torch.einsum('bij, bj -> bi', valid_K_inv_valid, homogenize_points(normalized_coords))
                camera_ray_local /= torch.norm(camera_ray_local, dim=1, keepdim=True)
                camera_ray_local = camera_ray_local.to(torch.float64)

                
                valid_rotation_c2w = rotation_c2w[valid_frame].transpose(1, 2)
                camera_ray = torch.einsum('bij, bj -> bi', valid_rotation_c2w, camera_ray_local)
                camera_ray_list.append(camera_ray)
                camera_ray_local_list.append(camera_ray_local)
                points_indices.extend([points_num]*valid_frame_number)
                camera_indices.append(camera_index[valid_frame])

                points_num += 1

            pass


        self.tracking_points_3d = torch.stack(points_3d_list).to(torch.float64)
        self.features_2d = torch.cat(features_2d)
        self.camera_rays = torch.cat(camera_ray_list)
        self.camera_rays_local = torch.cat(camera_ray_local_list)
        self.points_indices = torch.tensor(points_indices)
        self.camera_indices = torch.cat(camera_indices)
        self.rgbs = torch.stack(rgbs)
        
    def BA(
            self,
            camera_type=2,
            device="cuda",
            BUNDLE_ADJUSTER_OPTIONS=config.BUNDLE_ADJUSTER_OPTIONS,
        ):
        '''
        class CameraModelId(Enum):
            INVALID = -1
            SIMPLE_PINHOLE = 0
            PINHOLE = 1
            SIMPLE_RADIAL = 2
            RADIAL = 3
            OPENCV = 4
            OPENCV_FISHEYE = 5
            FULL_OPENCV = 6
            FOV = 7
            SIMPLE_RADIAL_FISHEYE = 8
            RADIAL_FISHEYE = 9
            THIN_PRISM_FISHEYE = 10
        '''
        camera_info = get_camera_model_info(CameraModelId(2))
        cost_fn = reproject_funcs[camera_type]

        class ReprojNonBatched(nn.Module):
            def __init__(self, camera_params, points_3d):
                super().__init__()
                self.pose = nn.Parameter(TrackingTensor(camera_params))  # [num_cams, 7 + x], x is the number of intrinsics (excluding pp)
                self.pose.requires_grad_(BUNDLE_ADJUSTER_OPTIONS['optimize_poses'])
                self.points_3d = nn.Parameter(TrackingTensor(points_3d))  # [num_pts, 3]
                self.pose.trim_SE3_grad = True

            def forward(self, points_2d, camera_indices, point_indices, camera_pps):
                camera_params = self.pose
                points_3d = self.points_3d
                points_proj = cost_fn(points_3d[point_indices], camera_params[camera_indices], camera_pps[camera_indices])
                loss = points_proj - points_2d
                return loss


        camera_params_list = []

        for image_idx, ext in enumerate(self.w2c_pose):

            camera_params_list.append(torch.cat([
                pp.mat2SE3(ext).tensor(),
                torch.tensor([
                    (self.intrinsics[image_idx, 0, 0] + self.intrinsics[image_idx, 1, 1])/2,
                    self.w_origin/2,
                    self.h_origin/2,
                    self.distorction_coeffs[image_idx] # distortion k
                    ])
                ]
            ))

        camera_params = torch.stack(camera_params_list, dim=0).to(device).to(torch.float64)
        # because principal point is not optimized, remove it from camera params
        pp_indices = torch.tensor(camera_info['pp'], device=device) + 7 # add 7 for translation and rotation
        camera_pps = camera_params[..., pp_indices]
        all_indices = torch.arange(camera_params.shape[1], device=device)
        remaining_indices = torch.tensor([i for i in all_indices if i not in pp_indices], device=device)
        camera_params = camera_params[..., remaining_indices]


        points_2d_list = []
        camera_indices_list = []
        point_indices_list = []
        points_3d_list = []
        point_indice_last = None

        invalid_ray_set = set(self.invalid_ray)
        invalid_points_set = set(self.invalid_points)
        ## TODO: remove for loop
        for track_idx, point_indice in enumerate(self.points_indices):
            point_indice = point_indice.item()
            if track_idx in invalid_ray_set:
                continue
            if point_indice in invalid_points_set:
                continue
            if point_indice_last is None or point_indice_last != point_indice:
                points_3d_list.append(self.tracking_points_3d_estimated[point_indice])
                point_indice_last = point_indice
            points_2d_list.append(self.features_2d[track_idx])
            camera_indices_list.append(self.camera_indices[track_idx])
            point_indices_list.append(len(points_3d_list)-1)

        points_2d = torch.tensor(np.array(points_2d_list), dtype=torch.float64, device=device)
        camera_indices = torch.tensor(np.array(camera_indices_list), dtype=torch.int32, device=device)
        point_indices = torch.tensor(np.array(point_indices_list), dtype=torch.int32, device=device)  
        points_3d = torch.tensor(np.array(points_3d_list), dtype=torch.float64, device=device)
        points_2d *= torch.tensor([self.scale_w, self.scale_h], device=device)[None]    


        model = ReprojNonBatched(camera_params, points_3d)
        strategy = pp.optim.strategy.TrustRegion(radius=1e4, max=1e10, up=2.0, down=0.5**4)
        sparse_solver = PCG(tol=1e-5)
        huber_kernel = Huber(BUNDLE_ADJUSTER_OPTIONS['thres_loss_function'])
        optimizer = LM(model, strategy=strategy, solver=sparse_solver, kernel=huber_kernel, reject=30)

        input = {
            "points_2d": points_2d,
            "camera_indices": camera_indices,
            "point_indices": point_indices,
            "camera_pps": camera_pps,
        }

        window_size = 4
        loss_history = []
        progress_bar = tqdm.trange(BUNDLE_ADJUSTER_OPTIONS['max_num_iterations'])
        torch.cuda.empty_cache()
        for _ in progress_bar:
            loss = optimizer.step(input)
            loss_history.append(loss.item())
            if len(loss_history) >= 2*window_size:
                avg_recent = np.mean(loss_history[-window_size:])
                avg_previous = np.mean(loss_history[-2*window_size:-window_size])
                improvement = (avg_previous - avg_recent) / avg_previous
                if abs(improvement) < BUNDLE_ADJUSTER_OPTIONS['function_tolerance']:
                    break
                if loss_history[-1] == loss_history[-2]: # no improvement likely because linear solver failed
                    break
            progress_bar.set_postfix({"loss": loss.item()})

            
        progress_bar.close()
        self.update_after_BA(camera_params, points_3d)


        pass

    def update_after_BA(
            self,
            camera_params,
            points_3d,

        ):

        updated_camera_extrinsics = pp.SE3(camera_params[..., :7]).matrix().cpu()
        updated_distortion_coeffs = camera_params[..., 8:].detach().cpu()
        updated_focal_lengths = camera_params[:, 7].detach().cpu()
        updated_points_3d = points_3d.detach().cpu()

        self.extrinsic_estimated = updated_camera_extrinsics.clone()
        self.intrinsics = torch.stack(
                [
                torch.tensor([
                [focal, 0, self.w_origin/2],
                [0, focal, self.h_origin/2],
                [0, 0, 1]
                ]) for focal in updated_focal_lengths]
        )
        valid_list = torch.ones(len(self.tracking_points_3d_estimated), dtype=torch.bool)
        valid_list[self.invalid_points] = False
        self.tracking_points_3d_estimated[valid_list] = updated_points_3d.clone()
        self.distorction_coeffs = updated_distortion_coeffs.clone()


        pass


    def reproj2images():
        

    def BA_iteration(self, save_path=None):
        if not hasattr(self, 'distortion_coeffs'):
            self.distorction_coeffs = torch.zeros(self.N, 1)
        for iter in range(3):
            self.BA()
            self.FilterTracksByReprojectionNormalized(max_reprojection_error=config.INLIER_THRESHOLD_OPTIONS['max_reprojection_error'] * max(1, 3 - iter))
        if save_path is not None:
            import os
            from plyfile import PlyData, PlyElement
            os.makedirs(save_path, exist_ok=True)
            valid_list = torch.ones(len(self.tracking_points_3d_estimated), dtype=torch.bool)
            valid_list[self.invalid_points] = False
            points_np = self.tracking_points_3d_estimated[valid_list].detach().cpu().numpy().astype(np.float32)
            rgbs_np = self.rgbs[valid_list].detach().cpu().numpy()
            rgbs_np = np.clip(rgbs_np * 255.0, 0, 255).astype(np.uint8)
            vertex = np.empty(
                points_np.shape[0],
                dtype=[
                    ('x', 'f4'),
                    ('y', 'f4'),
                    ('z', 'f4'),
                    ('red', 'u1'),
                    ('green', 'u1'),
                    ('blue', 'u1')
                ]
            )
            vertex['x'] = points_np[:, 0]
            vertex['y'] = points_np[:, 1]
            vertex['z'] = points_np[:, 2]
            vertex['red'] = rgbs_np[:, 0]
            vertex['green'] = rgbs_np[:, 1]
            vertex['blue'] = rgbs_np[:, 2]


            ply_el = PlyElement.describe(vertex, 'vertex')
            PlyData([ply_el], text=False).write(os.path.join(save_path, 'points.ply'))  # text=True 为 ASCII，False 为 binary
            save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_final.txt"), w2c=True)
        pass

    def FilterTracksByReprojectionNormalized(self, max_reprojection_error):
        counter = 0


        valid_mask = torch.ones(len(self.points_indices), dtype=torch.bool)
        valid_mask[torch.tensor(self.invalid_ray, dtype=torch.int)] = False

        point_invalid = torch.isin(self.points_indices, torch.tensor(self.invalid_points))
        valid_mask &= ~point_invalid

        valid_idx = torch.where(valid_mask)[0]
        world_points = self.tracking_points_3d_estimated[self.points_indices[valid_idx]]
        feature_2d = self.features_2d[valid_idx]* torch.tensor([self.scale_w, self.scale_h])[None]  
        intrinsics = self.intrinsics[self.camera_indices[valid_idx]]
        disto_coeff = self.distorction_coeffs[self.camera_indices[valid_idx]]
        image_world2cams = self.extrinsic_estimated[self.camera_indices[valid_idx]]
        num_valid = len(disto_coeff)

        local_points = torch.einsum('bij, bj -> bi', image_world2cams, homogenize_points(world_points))[:, :3]
        
        valid_mask_tracking = local_points[:, 2] > EPSILON # (X)

        feature_undisto = kornia.geometry.calibration.undistort_points(
                                            feature_2d.unsqueeze(1),
                                            intrinsics,
                                            torch.hstack([disto_coeff, torch.zeros(num_valid, 3)]),
                                            torch.eye(3).unsqueeze(0)
                                        ).squeeze()

        local_points_normalized = (local_points / (local_points[:, 2:]+EPSILON))[:, :2]

        reprojection_errors = torch.norm(feature_undisto - local_points_normalized, dim=1)
        valid_mask_tracking = torch.logical_and(valid_mask_tracking, (reprojection_errors < max_reprojection_error))

        self.invalid_ray += valid_idx[~valid_mask_tracking].tolist()

        # invalid points
        num_rays = len(self.points_indices)
        ray_valid_mask = torch.ones(num_rays, dtype=torch.bool)
        if self.invalid_ray:
            ray_valid_mask[torch.tensor(self.invalid_ray, dtype=torch.long)] = False
        max_point_id = self.points_indices.max().item() + 1
        valid_ray_count_per_point = torch.bincount(
            self.points_indices[ray_valid_mask],  # 只统计有效 ray 对应的 point id
            minlength=max_point_id
        )
        insufficient_obs_mask = valid_ray_count_per_point < config.BUNDLE_ADJUSTER_OPTIONS['min_num_view_per_track']
        points_with_insufficient_obs = torch.where(insufficient_obs_mask)[0].tolist()
        self.invalid_points = points_with_insufficient_obs


        print(f'Filtered {len(self.invalid_ray)} invalid ray and {len(self.invalid_points)} invalid points by reprojection error')
        return counter