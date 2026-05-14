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
from pi3.utils.geometry import homogenize_points, depth_edge
from dataset_vggt.util import closed_form_inverse_se3
from instantsfm.scene.defs import Ids2PairId, ViewGraph, PairId2Ids
from instantsfm.utils.l1_solver import L1Solver
from instantsfm.controllers.config import Config
from instantsfm.utils.cost_function import pairwise_cost
import pypose as pp
from pypose.optim.kernel import Huber
from bae.utils.pysolvers import PCG
from bae.optim import LM
from bae.autograd.function import TrackingTensor, map_transform
from bae.utils.ba import rotate_quat
from instantsfm.utils.cost_function import reproject_funcs
import pypose as pp
from instantsfm.scene.defs import get_camera_model_info, CameraModelId
from post_processing_utils.geometry import project_to_SO3_torch
from post_processing_utils.save_camera_traj import save_kitti_poses
import kornia
import open3d as o3d
import gtsam
from gtsam import symbol
import os
import time

config = Config('colmap')
EPSILON = 1e-10
config.INLIER_THRESHOLD_OPTIONS['max_angle_error'] = 5.0
# config.GLOBAL_POSITIONER_OPTIONS['max_num_iterations'] = 300

# functions that reproject points from cameras to images, each function is based on a different camera model
@map_transform
def reproject_simple_pinhole(points, ext, int, pp):
    points_proj = rotate_quat(points, ext)
    points_proj = points_proj[..., :2] / points_proj[..., 2].unsqueeze(-1)  # add dimension for broadcasting
    f = int[..., -1].unsqueeze(-1)
    points_proj = points_proj * f + pp
    return points_proj
@map_transform
def reproject_simple_radial(points, ext, int, pp):
    points_proj = rotate_quat(points, ext)
    points_proj = points_proj[..., :2] / points_proj[..., 2].unsqueeze(-1)  # add dimension for broadcasting
    f = int[..., -2].unsqueeze(-1)
    k = int[..., -1].unsqueeze(-1)
    r2 = torch.sum(points_proj[..., :2]**2, dim=-1).unsqueeze(-1)
    points_proj = points_proj * (1 + k * r2) * f + pp
    return points_proj

class PostOptimization:

    def __init__(
        self,
        scale_per_center_image_dict
    ):
        self.scale_per_center_image_dict = scale_per_center_image_dict
        pass


    def InitializeFromMaximumSpanningTree(
        self,
        G,
        N,
        selected_idx,
        local_points_list,
        depth_conf_list,
        final_scale,
        scale_per_center_image_dict,
        keyframes_connection_dict,
        loop_results,
    ):

        # initialize rotation and translation using maximmum spanning tree
        mst = nx.maximum_spanning_tree(G, weight='weight')
        edges_list = [[] for _ in range(N)]
        for u, v in mst.edges():
            edges_list[u].append(v)
            edges_list[v].append(u)

        root = selected_idx[0]
        self.root = root
        parents_idx = BFS(edges_list, selected_idx[0])
        parents = [parents_idx[i] for i in range(len(parents_idx))]
        children = [[] for _ in range(N)]
        for idx, parent in enumerate(parents):
            if idx != root:
                children[parent].append(idx)
        q = Queue()
        q.put(root)

        cam2world_dict = {}
        pointclouds_dict = {}
        mask_dict = {}

        # the world coordinate system
        cam2world_dict[root] = torch.eye(4)
        pointclouds_dict[root] = local_points_list[0][0, root] * final_scale[root]
        mask_dict[root] = depth_conf_list[0][0, root]

        while not q.empty():
            current = q.get()
            for child in children[current]:
                q.put(child)
            if current == root or parents[current] == -1:
                continue
            
            current_parent = parents[current]
            # the keyframe may link to non keyframe, we switch the current and parent
            transpose_pose_signal = False
            if current in selected_idx and current_parent not in selected_idx:
                current, current_parent = current_parent, current
                transpose_pose_signal = True
            # if keyframe link to keyframe, 
            elif current in selected_idx and current_parent in selected_idx:
                # if current link have no valid tracking
                if scale_per_center_image_dict[current_parent]['pose_scale'][current] == None:
                    current, current_parent = current_parent, current
                    transpose_pose_signal = True
                # if have valid tracking number, we compare the number ofvalid tracking 
                elif (current, current_parent) in keyframes_connection_dict:
                    current, current_parent = current_parent, current
                    transpose_pose_signal = True   

            # get the averaging results and relative pose
            pose_scale_within_window = scale_per_center_image_dict[current_parent]['pose_scale'][current]
            depth_scale_within_window = scale_per_center_image_dict[current_parent]['depth_scale'][current]
            global_scale = final_scale[current_parent]
            assert pose_scale_within_window != None

            # apply the averaging results
            relative_pose = scale_per_center_image_dict[current_parent]['relative_pose'][current].clone()
            # frame_related_mask = scale_per_center_image_dict[current_parent]['depth_conf'][current_parent].clone()
            relative_pose[:3, 3] *= (pose_scale_within_window*global_scale)
            if transpose_pose_signal:
                frame_related_depth = scale_per_center_image_dict[current_parent]['depth_related'][current_parent].clone()
                cam2world_dict[current_parent] = cam2world_dict[current] @ closed_form_inverse_se3(relative_pose[None]).squeeze()
                pointclouds_dict[current_parent] = frame_related_depth * depth_scale_within_window * global_scale
                mask_dict[current_parent] = scale_per_center_image_dict[current_parent]['depth_conf'][current_parent].clone()
            else:
                frame_related_depth = scale_per_center_image_dict[current_parent]['depth_related'][current].clone()
                cam2world_dict[current] = cam2world_dict[current_parent] @ relative_pose
                pointclouds_dict[current] = frame_related_depth * depth_scale_within_window * global_scale
                mask_dict[current] = scale_per_center_image_dict[current_parent]['depth_conf'][current].clone()

        # failed_index = []
        # for i in range(N):
        #     if i not in cam2world_dict:
        #         failed_index.append(i)
        # print(f'failed index: {failed_index}')
        # print(f'selected_idx: {selected_idx}')
        self.c2w_pose = torch.stack([cam2world_dict[i] for i in range(N)])
        self.point_clouds_local = torch.stack([pointclouds_dict[i] for i in range(N)])
        self.NormalizeReconstruction_init()
        self.w2c_pose = closed_form_inverse_se3(self.c2w_pose)

        self.point_clouds_global = torch.einsum('nij, nhwj -> nhwi', self.c2w_pose, homogenize_points(self.point_clouds_local))[..., :3]
        self.point_masks = torch.sigmoid(torch.stack([mask_dict[i] for i in range(N)]).squeeze()) > 0.1
        self.point_conf = torch.sigmoid(torch.stack([mask_dict[i] for i in range(N)]).squeeze())
        
        # the estimation may not be SO(3), we project it to SO(3) using float64
        self.rotation_estimated = self.w2c_pose[:, :3, :3].to(torch.float64)
        self.rotation_estimated = project_to_SO3_torch(self.rotation_estimated)
        
        self.translation_estimated_c2w = self.c2w_pose[:, :3, 3].to(torch.float64)
        self.N, self.h, self.w, _ = self.point_clouds_local.shape

    def NormalizeReconstruction_init(self, fixed_scale=False, extent=10., p0=0.1, p1=0.9):
        coords = self.c2w_pose[:, :3, 3].clone()
        coords_sorted = torch.sort(coords, dim=0)[0]
        P0 = int(p0 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else 0
        P1 = int(p1 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else coords.shape[0] - 1
        bbox_min = coords_sorted[P0]
        bbox_max = coords_sorted[P1]
        mean_coord = torch.mean(coords_sorted[P0:P1+1], dim=0)

        # default normalization
        scale = 1.
        if not fixed_scale:
            old_extent = np.linalg.norm(bbox_max - bbox_min)
            if old_extent >= 1e-6:
                    scale = extent / old_extent
            
        
        self.c2w_pose[:, :3, 3] = (coords - mean_coord) * scale
        self.point_clouds_local = self.point_clouds_local * scale
        # self.point_clouds_local = (self.point_clouds_local - mean_coord) * scale

    def coarse_loop_estimation(
        self,
        matching_dict,
        loop_results,
        selected_idx,
        keyframe_res,
        tracking_conf_thres, vis_thres, depth_conf_thres,
    ):
        self.loop_relative_pose = {}
        for center_img_idx, (center_img, matching_info) in enumerate(matching_dict.items()):
            center_img_keyframe_index = selected_idx.index(center_img)
            if center_img_keyframe_index in loop_results:
                loop_corres_list = loop_results[center_img_keyframe_index]
                idx_in_loop_list = loop_corres_list.index(center_img_keyframe_index)
                if loop_corres_list[0] > loop_corres_list[1]:
                    continue
                query_coords = self.scale_per_center_image_dict[center_img]['tracking'][center_img]
                center_image_query_y = torch.clip(query_coords.round()[:, 1], min=0, max=self.h-1).long()
                center_image_query_x = torch.clip(query_coords.round()[:, 0], min=0, max=self.w-1).long()
                # depth_conf = torch.stack(list(self.scale_per_center_image_dict[center_img]['depth_conf'].values()))
                coords = keyframe_res[center_img_keyframe_index]['finer_matching_AB']['warp_AB'][idx_in_loop_list, 1:][:, center_image_query_y, center_image_query_x]
                coords = (coords+1)/2 * torch.tensor([self.w-1,self.h-1])[None, None]
                conf = keyframe_res[center_img_keyframe_index]["finer_matching_AB"]['confidence_AB'][idx_in_loop_list, 1:][:, center_image_query_y, center_image_query_x, 0]
                
                src_pts = self.point_clouds_local[center_img][center_image_query_y, center_image_query_x]
                num_sim_trans = 50

                loop_res = {}
                for idx, loop_res_idx in enumerate(loop_corres_list[1:]):
                    coords_y = torch.clip(coords[idx, :, 1].round(), min=0, max=self.h-1).long()
                    coords_x = torch.clip(coords[idx, :, 0].round(), min=0, max=self.w-1).long()
                    dst_pts = self.point_clouds_local[selected_idx[loop_res_idx]][coords_y, coords_x]
                    dst_conf = conf[idx]
                    sorted_values, sorted_indices = torch.sort(dst_conf, descending=True)
                    mask = sorted_values.sigmoid() > tracking_conf_thres
                    num_sim_trans = min(num_sim_trans, sum(mask))
                    if num_sim_trans < 10:
                        continue

                    source = o3d.geometry.PointCloud()
                    source.points = o3d.utility.Vector3dVector(src_pts[sorted_indices][:num_sim_trans].numpy())

                    target = o3d.geometry.PointCloud()
                    target.points = o3d.utility.Vector3dVector(dst_pts[sorted_indices][:num_sim_trans].numpy())

                    # 对应关系：假设点是按顺序一一对应的
                    corres = o3d.utility.Vector2iVector(np.arange(num_sim_trans).reshape(-1, 1).repeat(2, axis=1))

                    # 计算变换矩阵 (包含 R, t, s)
                    # with_scaling=True 对应 Sim3 (Horn算法的核心需求)
                    # with_scaling=False 对应 SE3
                    result = o3d.pipelines.registration.TransformationEstimationPointToPoint(
                        with_scaling=True).compute_transformation(source, target, corres)
                    scale = np.cbrt(np.linalg.det(result[:3, :3]))
                    loop_res[selected_idx[loop_res_idx]] = {
                        "scale": scale,
                        "R": result[:3, :3]/scale,
                        "t": result[:3, 3],
                    }
                self.loop_relative_pose[center_img] = loop_res
                    
    def SetupLinearSystem(
        self,
        N,
        scale_per_center_image_dict
    ):
    
        self.rel_temp_info = {}
        for center_img, center_img_attribu in scale_per_center_image_dict.items():
            center_img_relative_pose = center_img_attribu['relative_pose']
            for related_img, relative_pose in center_img_relative_pose.items():
                if relative_pose == None:
                    continue
                # relative_pose is from related_img to center_img
                self.rel_temp_info[(related_img, center_img)] = {'R_rel': relative_pose[:3, :3].to(torch.float64)}
                
        self.sparse_matrix = lil_matrix((len(self.rel_temp_info) * 3 + 3, 3 * N))

        curr_pos = 0
        for center_img, center_img_attribu in scale_per_center_image_dict.items():
            center_img_relative_pose = center_img_attribu['relative_pose']
            for related_img, relative_pose in center_img_relative_pose.items():
                if relative_pose == None:
                    continue
                self.rel_temp_info[(related_img, center_img)]['index'] = curr_pos
                for i in range(3):
                    self.sparse_matrix[curr_pos + i, 3 * related_img + i] = -1
                for i in range(3):
                    self.sparse_matrix[curr_pos + i, 3 * center_img + i] = 1
                curr_pos += 3
        
        for i in range(3):
            self.sparse_matrix[curr_pos + i, 3 * self.root + i] = 1
        curr_pos += 3

        self.sparse_matrix = self.sparse_matrix.tocsc()

        self.tangent_space_step = np.zeros(N)
        self.tangent_space_residual = np.zeros(curr_pos)
    

    def ComputeResiduals(self):
        for pair_id, pair_info in self.rel_temp_info.items():
            related_img, center_img = (pair_id)

            R1 = self.rotation_estimated[related_img]
            R2 = self.rotation_estimated[center_img]

            self.tangent_space_residual[pair_info['index']:pair_info['index']+3] = -R.from_matrix(R2.T @ pair_info['R_rel'] @ R1).as_rotvec()
    
        self.tangent_space_residual[-3:] = R.from_matrix(torch.eye(3, dtype=torch.float64) @ self.rotation_estimated[self.root]).as_rotvec()

    def SolveL1Regression(self, ROTATION_ESTIMATOR_OPTIONS=config.ROTATION_ESTIMATOR_OPTIONS, L1_SOLVER_OPTIONS=config.L1_SOLVER_OPTIONS):
        self.ComputeResiduals()
        iteration = 0
        curr_norm = 0
        l1_solver = L1Solver(self.sparse_matrix)
        LOCAL_L1_SOLVER_OPTIONS = L1_SOLVER_OPTIONS.copy()
        LOCAL_L1_SOLVER_OPTIONS['max_num_iterations'] = 10

        while iteration < ROTATION_ESTIMATOR_OPTIONS['max_num_l1_iterations']:
            last_norm = curr_norm
            self.tangent_space_step = l1_solver.solve(self.tangent_space_residual, LOCAL_L1_SOLVER_OPTIONS)
            if np.any(np.isnan(self.tangent_space_step)):
                print('nan error')
                return False

            curr_norm = np.linalg.norm(self.tangent_space_step)
            self.UpdateGlobalRotations()
            self.ComputeResiduals()

            iteration += 1
            EPS = 1e-6
            if self.ComputeAverageStepSize() < ROTATION_ESTIMATOR_OPTIONS['l1_step_convergence_threshold'] or np.abs(last_norm - curr_norm) < EPS:
                break
            LOCAL_L1_SOLVER_OPTIONS['max_num_iterations'] = min(LOCAL_L1_SOLVER_OPTIONS['max_num_iterations'] * 2, 100)
        return True


    def UpdateGlobalRotations(self):
        for image_id in range(len(self.rotation_estimated)):
            self.rotation_estimated[image_id] @= torch.tensor(R.from_rotvec(-self.tangent_space_step[3*image_id:3*image_id+3]).as_matrix())

    def ComputeAverageStepSize(self):
        total_update = 0.
        for image_id in range(len(self.rotation_estimated)):
            total_update += np.linalg.norm(self.tangent_space_step[3*image_id:3*image_id+3])
        return total_update / len(self.rotation_estimated)


    def SolveIRLS(self, ROTATION_ESTIMATOR_OPTIONS):
        llt = cholesky(csc_matrix(self.sparse_matrix.T @ self.sparse_matrix))

        sigma = np.deg2rad(ROTATION_ESTIMATOR_OPTIONS['irls_loss_parameter_sigma'])

        weights_irls = np.ones(self.sparse_matrix.shape[0])

        self.ComputeResiduals()
        for _ in range(ROTATION_ESTIMATOR_OPTIONS['max_num_irls_iterations']):
            for pair_info in self.rel_temp_info.values():
                image_pair_pos = pair_info['index']
                err_squared = 0
                err_squared = np.sum(self.tangent_space_residual[image_pair_pos:image_pair_pos+3]**2)

                # use GEMAN_MCCLURE loss function
                tmp = err_squared + sigma**2
                w = sigma**2 / (tmp**2)

                if np.isnan(w):
                    print("nan weight!")
                    return False

                weights_irls[image_pair_pos:image_pair_pos+3] = w

            at_weight = self.sparse_matrix.T @ diags(weights_irls)

            llt = cholesky(csc_matrix(at_weight @ self.sparse_matrix))

            self.tangent_space_step.fill(0)
            self.tangent_space_step = llt(at_weight @ self.tangent_space_residual)
            self.UpdateGlobalRotations()
            self.ComputeResiduals()

            if self.ComputeAverageStepSize() < ROTATION_ESTIMATOR_OPTIONS['irls_step_convergence_threshold']:
                break
        return True


    def EstimateRotations(
        self,
        G,
        N,
        selected_idx,
        local_points_list,
        depth_conf_list,
        final_scale,
        scale_per_center_image_dict,
        keyframes_connection_dict,
        loop_results,
        save_path,
        ROTATION_ESTIMATOR_OPTIONS=config.ROTATION_ESTIMATOR_OPTIONS,
        L1_SOLVER_OPTIONS=config.L1_SOLVER_OPTIONS,
    ):
        self.selected_idx = selected_idx
        self.scale_per_center_image_dict = scale_per_center_image_dict

        # we first initialize the pose from the maximum spanning tree
        self.InitializeFromMaximumSpanningTree(
            G,
            N,
            selected_idx,
            local_points_list,
            depth_conf_list,
            final_scale,
            scale_per_center_image_dict,
            keyframes_connection_dict,
            loop_results,
        )
        save_kitti_poses(self.w2c_pose, os.path.join(save_path, "poses_init.txt"))
        self.SetupLinearSystem(N, scale_per_center_image_dict)
        if ROTATION_ESTIMATOR_OPTIONS['max_num_l1_iterations'] > 0:
            if not self.SolveL1Regression(ROTATION_ESTIMATOR_OPTIONS, L1_SOLVER_OPTIONS):
                return False
            
        if ROTATION_ESTIMATOR_OPTIONS['max_num_irls_iterations'] > 0:
            if not self.SolveIRLS(ROTATION_ESTIMATOR_OPTIONS):
                return False
        self.FilterRotations()

        # TODO: Whether the filtering break the maximum spanning tree?

        return True


    def FilterRotations(self, max_angle=config.INLIER_THRESHOLD_OPTIONS['max_rotation_error']):
        num_invalid = 0
        self.invalid_pairs = []
        for pair_id, pair_info in self.rel_temp_info.items():
            related_img, center_img = (pair_id)
            R1 = self.rotation_estimated[related_img]
            R2 = self.rotation_estimated[center_img]

            # world to related image @ (world to center image).T = center to related image
            pose1 = R1 @ R2.T
            # related to center image
            pose2 = pair_info['R_rel']

            rotation_matrix = pose1 @ pose2[:3, :3]
            trace = np.trace(rotation_matrix)
            cos_r = np.clip((trace - 1) / 2, -1.0, 1.0)
            angle = np.rad2deg(np.arccos(cos_r))
            if angle > max_angle:
                self.invalid_pairs.append(pair_id)
                num_invalid += 1
        print('Filtered', num_invalid, 'relative rotation with angle >', max_angle, 'degrees')


    def build_tracks(
        self,
        matching_dict,
        scale_w, scale_h,
        tracking_conf_thres, vis_thres, depth_conf_thres,
        window_size,
        intrinsic_normalized,
        keyframe_res,
        loop_results,
        selected_idx,
        imgs,
        only_keyframe=False,
        ):
        
        intrinsic_normalized_inv = torch.inverse(intrinsic_normalized)
        tracks = {}
        points_3d_list = []
        camera_ray_list = []
        camera_ray_local_list = []
        points_indices = []
        camera_indices = []
        points_num = 0
        features_2d = []
        rgbs = []
        conf_list = []

        for center_img_idx, (center_img, matching_info) in enumerate(matching_dict.items()):
            window_index = max(0, (center_img-window_size)//window_size)
            window_start_index = window_size*window_index
            
            center_img_window_index = center_img - window_index*window_size
            
            query_coords = self.scale_per_center_image_dict[center_img]['tracking'][center_img]
            center_image_query_y = torch.clip(query_coords.round()[:, 1], min=0, max=self.h-1).long()
            center_image_query_x = torch.clip(query_coords.round()[:, 0], min=0, max=self.w-1).long()
            coords = matching_info['warp'][0, :, center_image_query_y, center_image_query_x]
            coords = (coords+1)/2 * torch.tensor([self.w-1,self.h-1])[None, None]
            conf = matching_info['conf'][0, :, center_image_query_y, center_image_query_x]
            depth_conf = torch.stack(list(self.scale_per_center_image_dict[center_img]['depth_conf'].values())).squeeze()
            window_end_index = window_start_index + conf.shape[-2]
            if only_keyframe:
                conf = torch.tensor([i in selected_idx for i in range(window_start_index, window_start_index + conf.shape[-2])])[:, None] * conf
            # frame = torch.arange(coords.shape[0], device=coords.device)

            ## add tracking results outside the window
            center_img_keyframe_index = selected_idx.index(center_img)
            if keyframe_res!= {} and center_img_keyframe_index in loop_results:
                loop_corres_list = loop_results[center_img_keyframe_index]
                idx_in_loop_list = loop_corres_list.index(center_img_keyframe_index)
                assert idx_in_loop_list == 0
                # outside_window_index = torch.logical_or(torch.tensor(loop_corres_list) > window_end_index/window_size, torch.tensor(loop_corres_list) < window_start_index/window_size)
                outside_window_index = torch.tensor(loop_corres_list) > window_end_index/window_size
                # outside_coords = keyframe_res["tracking_result"]['fine_track_list'][center_img_keyframe_index][0, outside_window_index]
                outside_coords = keyframe_res[center_img_keyframe_index]['finer_matching_AB']['warp_AB'][idx_in_loop_list, outside_window_index][:, center_image_query_y, center_image_query_x]
                outside_coords = (outside_coords+1)/2 * torch.tensor([self.w-1,self.h-1])[None, None]
                outside_conf = keyframe_res[center_img_keyframe_index]["finer_matching_AB"]['confidence_AB'][idx_in_loop_list, outside_window_index][:, center_image_query_y, center_image_query_x, 0].sigmoid()
                # outside_vis = keyframe_res["tracking_result"]['vis'][center_img_keyframe_index][0, outside_window_index]
                outside_depth_conf = keyframe_res[center_img_keyframe_index]['conf'].squeeze()[outside_window_index]
                outside_window_index = torch.tensor(loop_corres_list)[outside_window_index]
            else:
                device = conf.device
                outside_window_index = torch.tensor([]).to(device).long()
                outside_coords = torch.tensor([]).to(device)
                outside_conf = torch.tensor([]).to(device)
                # outside_vis = torch.tensor([]).to(device)
                outside_depth_conf = torch.tensor([]).to(device)

            # outside_frame = torch.arange(coords.shape[0], coords.shape[0]+outside_coords.shape[0], device=coords.device)

            ## concatenate tracking res inside and outside window
            coords_all = torch.cat([coords, outside_coords]) # /torch.tensor([scale_w, scale_h])[None, None]
            conf_all = torch.cat([conf, outside_conf])
            depth_conf_all = torch.cat([depth_conf, outside_depth_conf])




            # ys = coords[..., 1].clip(0, self.h - 1).long()
            # xs = coords[..., 0].clip(0, self.w - 1).long()
            # frames = torch.arange(ys.shape[0], device=ys.device).unsqueeze(1).expand_as(ys)
            # depth_conf = depth_conf[frames, ys, xs]
            ys = coords_all[..., 1].clip(0, self.h - 1).long()
            xs = coords_all[..., 0].clip(0, self.w - 1).long()
            frames = torch.arange(coords_all.shape[0], device=ys.device).unsqueeze(1).expand_as(ys)
            depth_conf_all = torch.sigmoid(depth_conf_all[frames, ys, xs])

            tracking_mask = (conf_all > tracking_conf_thres) & (depth_conf_all > depth_conf_thres) & (coords_all[..., 0] <= self.w-1) & (coords_all[..., 1] <= self.h-1)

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
                if (only_keyframe and valid_frame_number < 2) or (not only_keyframe and valid_frame_number < 3):
                    continue
                valid_coords = coords_all[..., points_idx, :][valid_frame]
                valid_coords_round = valid_coords.round().long()
                batch_index = torch.arange(valid_frame_number, device=valid_coords_round.device)
                points_3d_valid = points_3d[valid_frame][batch_index, valid_coords_round[..., 1], valid_coords_round[..., 0]]
                rgb_valid = image_related[valid_frame][batch_index, :, valid_coords_round[..., 1], valid_coords_round[..., 0]]
                points_3d_list.append(points_3d_valid.mean(dim=0))
                features_2d.append(valid_coords)
                rgbs.append(rgb_valid.mean(dim=0))
                conf_list.append(conf_all[valid_frame, points_idx])

                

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
        self.conf = torch.cat(conf_list)
        self.rgbs = torch.stack(rgbs)
        if only_keyframe:
            max_keyframe_idx = max(selected_idx) + 1
            self.lookup = torch.full((max_keyframe_idx,), -1, dtype=torch.long)  # 初始化为 -1（表示无效）
            for i, j in enumerate(selected_idx):
                self.lookup[j] = i
            self.selected_idx = selected_idx

    def build_tracks_optimized(
        self,
        matching_dict,
        scale_w, scale_h,
        tracking_conf_thres, vis_thres, depth_conf_thres,
        window_size,
        intrinsic_normalized,
        keyframe_res,
        loop_results,
        selected_idx,
        imgs,
        only_keyframe=False,
    ):
        intrinsic_normalized_inv = torch.inverse(intrinsic_normalized)
        
        # 预先移动图像到计算设备 (假设 self.point_clouds_global 在哪个设备，就在哪里计算)
        device = self.point_clouds_global.device
        imgs = imgs.to(device)
        intrinsic_normalized_inv = intrinsic_normalized_inv.to(device)
        self.rotation_estimated = self.rotation_estimated.to(device)
        
        # 用于收集所有 center_img 的结果，减少 cat 次数
        all_points_3d = []
        all_features_2d = []
        all_camera_rays = []
        all_camera_rays_local = []
        all_points_indices = []
        all_camera_indices = []
        all_conf = []
        all_rgbs = []
        
        global_point_offset = 0

        for center_img, matching_info in matching_dict.items():
            # --- 1. 准备索引和坐标 (保持原逻辑) ---
            window_index = max(0, (center_img - window_size) // window_size)
            window_start_index = window_size * window_index
            
            query_coords = self.scale_per_center_image_dict[center_img]['tracking'][center_img]
            center_image_query_y = torch.clip(query_coords.round()[:, 1], min=0, max=self.h-1).long()
            center_image_query_x = torch.clip(query_coords.round()[:, 0], min=0, max=self.w-1).long()
            
            # 获取基础匹配数据
            coords = matching_info['warp'][0, :, center_image_query_y, center_image_query_x]
            coords = (coords + 1) / 2 * torch.tensor([self.w - 1, self.h - 1], device=device)[None, None]
            conf = matching_info['conf'][0, :, center_image_query_y, center_image_query_x]
            depth_conf = torch.stack(list(self.scale_per_center_image_dict[center_img]['depth_conf'].values())).squeeze().to(device)
            
            window_end_index = window_start_index + conf.shape[0]
            
            if only_keyframe:
                # 向量化 keyframe mask 逻辑
                frame_indices = torch.arange(window_start_index, window_end_index, device=device)
                is_keyframe = torch.isin(frame_indices, torch.tensor(selected_idx, device=device))
                conf = is_keyframe[:, None] * conf

            # --- 2. 处理 Loop Closure (Outside Window) ---
            center_img_keyframe_index = selected_idx.index(center_img) if center_img in selected_idx else -1
            
            if keyframe_res != {} and center_img_keyframe_index in loop_results:
                loop_corres_list = loop_results[center_img_keyframe_index]
                loop_tensor = torch.tensor(loop_corres_list, device=device)
                outside_mask = loop_tensor > (window_end_index / window_size)
                
                idx_in_loop = 0 # 假设原逻辑中 center_img 始终在 loop 第一个
                
                res = keyframe_res[center_img_keyframe_index]
                outside_coords = res['finer_matching_AB']['warp_AB'][idx_in_loop, outside_mask][:, center_image_query_y, center_image_query_x]
                outside_coords = (outside_coords + 1) / 2 * torch.tensor([self.w - 1, self.h - 1], device=device)[None, None]
                outside_conf = res['finer_matching_AB']['confidence_AB'][idx_in_loop, outside_mask][:, center_image_query_y, center_image_query_x, 0].sigmoid()
                outside_depth_conf = res['conf'].squeeze()[outside_mask]
                outside_global_indices = torch.tensor(selected_idx, device=device)[loop_tensor[outside_mask]]
            else:
                outside_coords = torch.empty((0, coords.shape[1], 2), device=device)
                outside_conf = torch.empty((0, coords.shape[1]), device=device)
                outside_depth_conf = torch.empty((0,), device=device)
                outside_global_indices = torch.empty((0,), dtype=torch.long, device=device)

            # --- 3. 合并数据 ---
            coords_all = torch.cat([coords, outside_coords], dim=0)
            conf_all = torch.cat([conf, outside_conf], dim=0)
            depth_conf_raw = torch.cat([depth_conf, outside_depth_conf], dim=0)
            camera_index_all = torch.cat([torch.arange(window_start_index, window_end_index, device=device), outside_global_indices])

            # 向量化获取 depth_conf
            ys = coords_all[..., 1].clip(0, self.h - 1).long()
            xs = coords_all[..., 0].clip(0, self.w - 1).long()
            # 使用高级索引替代循环
            depth_conf_all = torch.sigmoid(depth_conf_raw[torch.arange(coords_all.shape[0], device=device)[:, None], ys, xs])
            
            # 计算 Mask
            tracking_mask = (conf_all > tracking_conf_thres) & (depth_conf_all > depth_conf_thres) & \
                            (coords_all[..., 0] <= self.w-1) & (coords_all[..., 1] <= self.h-1)

            # --- 4. 向量化处理 Points (核心加速点) ---
            # 统计每个 query point 的有效观测数量
            valid_counts = tracking_mask.sum(dim=0)
            min_obs = 2 if only_keyframe else 3
            point_mask = valid_counts >= min_obs
            
            if not point_mask.any():
                continue

            # 仅保留有效的 query points
            tracking_mask = tracking_mask[:, point_mask]
            coords_all = coords_all[:, point_mask]
            conf_all = conf_all[:, point_mask]
            
            # 【关键修改】：转置 mask 后提取索引
            # 原来是 f_idx, p_idx = torch.where(tracking_mask) -> Frame-major
            # 现在是 p_idx, f_idx = torch.where(tracking_mask.T) -> Point-major
            p_idx, f_idx = torch.where(tracking_mask.T) 
            
            # 此时：
            # p_idx 是 [0, 0, 0, 1, 1, 1, 2, 2...] 这样的顺序
            # f_idx 是对应这些点出现的帧索引
            
            # 获取对应的全局帧索引和坐标
            curr_camera_indices = camera_index_all[f_idx]
            curr_coords = coords_all[f_idx, p_idx] # 注意 coords_all 还是 [T, N, 2]，所以用 [f_idx, p_idx]
            curr_coords_rnd = curr_coords.round().long()
            
            # 批量索引 3D 点和 RGB
            pts_3d_obs = self.point_clouds_global[curr_camera_indices, curr_coords_rnd[:, 1], curr_coords_rnd[:, 0]]
            rgbs_obs = imgs[curr_camera_indices, :, curr_coords_rnd[:, 1], curr_coords_rnd[:, 0]]

            # 计算均值 (index_add_ 不受顺序影响，结果依然正确)
            num_valid_tracks = point_mask.sum().item()
            track_pts_sum = torch.zeros((num_valid_tracks, 3), device=device, dtype=torch.float64)
            track_rgb_sum = torch.zeros((num_valid_tracks, 3), device=device)
            track_counts = valid_counts[point_mask].to(torch.float64)

            track_pts_sum.index_add_(0, p_idx, pts_3d_obs.to(torch.float64))
            track_rgb_sum.index_add_(0, p_idx, rgbs_obs.to(torch.float))
            
            mean_pts_3d = track_pts_sum / track_counts[:, None]
            mean_rgbs = track_rgb_sum / track_counts[:, None]

            # --- 5. 计算 Camera Rays (保持向量化) ---
            norm_coords = curr_coords / torch.tensor([self.w, self.h], device=device)
            homo_coords = torch.cat([norm_coords, torch.ones((norm_coords.shape[0], 1), device=device)], dim=-1)
            
            K_inv_obs = intrinsic_normalized_inv[curr_camera_indices]
            R_c2w_obs = self.rotation_estimated[curr_camera_indices].transpose(1, 2)
            
            rays_local = torch.bmm(K_inv_obs.float(), homo_coords.unsqueeze(-1)).squeeze(-1)
            rays_local /= torch.norm(rays_local, dim=1, keepdim=True)
            rays_world = torch.bmm(R_c2w_obs.float(), rays_local.unsqueeze(-1)).squeeze(-1)

            # --- 6. 收集结果 ---
            all_points_3d.append(mean_pts_3d)
            all_features_2d.append(curr_coords)
            all_camera_rays.append(rays_world)
            all_camera_rays_local.append(rays_local)
            # 此时 p_idx 已经是 0 0 0 1 1 1... 格式了
            all_points_indices.append(p_idx + global_point_offset)
            all_camera_indices.append(curr_camera_indices)
            all_conf.append(conf_all[f_idx, p_idx]) # 注意索引顺序
            all_rgbs.append(mean_rgbs)
            
            global_point_offset += num_valid_tracks

        # --- 7. 合并最终张量 ---
        if len(all_points_3d) > 0:
            self.tracking_points_3d = torch.cat(all_points_3d).to(torch.float64)
            self.features_2d = torch.cat(all_features_2d)
            self.camera_rays = torch.cat(all_camera_rays).to(torch.float64)
            self.camera_rays_local = torch.cat(all_camera_rays_local).to(torch.float64)
            self.points_indices = torch.cat(all_points_indices)
            self.camera_indices = torch.cat(all_camera_indices)
            self.conf = torch.cat(all_conf)
            self.rgbs = torch.cat(all_rgbs)
        
        # Keyframe Lookup Table 逻辑 (保持不变但移动到外部)
        if only_keyframe:
            max_keyframe_idx = max(selected_idx) + 1
            self.lookup = torch.full((max_keyframe_idx,), -1, dtype=torch.long, device=device)
            self.lookup[torch.tensor(selected_idx, device=device)] = torch.arange(len(selected_idx), device=device)
            self.selected_idx = selected_idx

    def global_positioning_optim(
        self,
        only_keyframe=False,
        GLOBAL_POSITIONER_OPTIONS=config.GLOBAL_POSITIONER_OPTIONS,
        device="cuda",
        ):

        cost_fn = pairwise_cost
        class PairwiseNonBatched(nn.Module):
            def __init__(self, camera_translations, points_3d, scales, scale_indices=None):
                super().__init__()
                self.translations = nn.Parameter(TrackingTensor(camera_translations))  # [num_cams, 3]
                self.points_3d = nn.Parameter(TrackingTensor(points_3d))  # [num_pts, 3]
                self.scales = nn.Parameter(TrackingTensor(scales))
                if scale_indices is not None:
                    all_indices = torch.arange(scales.shape[0], device=scales.device)
                    self.scales.optimize_indices = all_indices[~torch.isin(all_indices, scale_indices)]
                    # self.scale_indices = scale_indices
                    # self.orig_scales = scales.clone()

            def forward(self, translations, camera_indices, point_indices, is_calibrated, conf):
                camera_translations = self.translations
                points_3d = self.points_3d
                loss = cost_fn(points_3d[point_indices], camera_translations[camera_indices], self.scales, translations, is_calibrated[camera_indices])
                loss = loss * conf.unsqueeze(-1)
                # add L1 loss between original scales and optimized scales
                '''if hasattr(self, 'scale_indices') and len(self.scale_indices) > 0:
                    l1_loss = self.scales[self.scale_indices] - self.orig_scales[self.scale_indices]
                    loss[self.scale_indices, 3] = l1_loss.squeeze(1) * 0.001 # GLOBAL_POSITIONER_OPTIONS['depth_l1_loss_weight']'''
                return loss

        
        if only_keyframe:
            model_param_camera_translations = self.translation_estimated_c2w[self.selected_idx].to(device) 
        else:
            model_param_camera_translations = self.translation_estimated_c2w.to(device)
        model_param_points_3d = self.tracking_points_3d.to(device)
        model_param_scales = torch.ones(len(self.camera_rays), 1, dtype=torch.float64, device=device)

        model = PairwiseNonBatched(
            model_param_camera_translations, 
            model_param_points_3d,
            model_param_scales, 
            scale_indices=None)
        strategy = pp.optim.strategy.TrustRegion(radius=1e3, max=1e8, up=2.0, down=0.5**4)
        sparse_solver = PCG(tol=1e-5)
        huber_kernel = Huber(GLOBAL_POSITIONER_OPTIONS['thres_loss_function'])
        optimizer = LM(model, strategy=strategy, solver=sparse_solver, kernel=huber_kernel, reject=30)


        input = {
            "translations": self.camera_rays.to(device),
            "camera_indices":  self.lookup[self.camera_indices].to(device) if only_keyframe else self.camera_indices.to(device),
            "point_indices": self.points_indices.to(device),
            "is_calibrated": torch.ones(self.N, dtype=torch.bool, device=device),
            "conf": self.conf.to(device),
        }

        window_size = 4
        loss_history = []
        progress_bar = tqdm.trange(GLOBAL_POSITIONER_OPTIONS['max_num_iterations'])
        for _ in progress_bar:
            loss = optimizer.step(input)
            loss_history.append(loss.item())
            if len(loss_history) >= 2*window_size:
                avg_recent = np.mean(loss_history[-window_size:])
                avg_previous = np.mean(loss_history[-2*window_size:-window_size])
                improvement = (avg_previous - avg_recent) / avg_previous
                if abs(improvement) < GLOBAL_POSITIONER_OPTIONS['function_tolerance']:
                    break
            progress_bar.set_postfix({"loss": loss.item()})

        if not hasattr(self, "translation_estimated_c2w_refined"):
            self.translation_estimated_c2w_refined = torch.zeros((self.N, 3), dtype=torch.float64)
            self.translation_estimated_w2c_refined = torch.zeros((self.N, 3), dtype=torch.float64)
        if not hasattr(self, "extrinsic_estimated"):
            self.extrinsic_estimated =  torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(self.N, 1, 1)
        if only_keyframe:
            self.translation_estimated_c2w[self.selected_idx] = model_param_camera_translations.detach().cpu()
            # self.translation_estimated_w2c[self.selected_idx] = -torch.einsum('bij, bj -> bi', self.rotation_estimated[self.selected_idx], self.translation_estimated_c2w_refined[self.selected_idx])
            self.extrinsic_estimated[self.selected_idx, :3, :3] = self.rotation_estimated[self.selected_idx]
            self.extrinsic_estimated[self.selected_idx, :3, 3] = -torch.einsum('bij, bj -> bi', self.rotation_estimated[self.selected_idx], self.translation_estimated_c2w[self.selected_idx])
            self.tracking_points_3d_estimated = model_param_points_3d.detach().cpu()
        else:
            self.translation_estimated_c2w_refined = model_param_camera_translations.detach().cpu()
            self.translation_estimated_w2c_refined = -torch.einsum('bij, bj -> bi', self.rotation_estimated, self.translation_estimated_c2w_refined)
            self.extrinsic_estimated[:, :3, :3] = self.rotation_estimated
            self.extrinsic_estimated[:, :3, 3] = self.translation_estimated_w2c_refined
            self.tracking_points_3d_estimated = model_param_points_3d.detach().cpu()
        progress_bar.close()


    def FilterTracksByAngle(self, max_angle_error=config.INLIER_THRESHOLD_OPTIONS['max_angle_error']):
        counter = 0
        thres = np.cos(np.deg2rad(max_angle_error))
        invalid_ray = []

        num_points = len(self.tracking_points_3d_estimated)
        total_obs_per_point   = np.zeros(num_points, dtype=int)
        invalid_obs_per_point = np.zeros(num_points, dtype=int)

        for track_idx, point_indice in enumerate(self.points_indices):
            point_3d = self.tracking_points_3d_estimated[point_indice]
            camera_ray_local = self.camera_rays_local[track_idx]
            camera_idx = self.camera_indices[track_idx]
            camera_extrinsic = self.extrinsic_estimated[camera_idx]

            total_obs_per_point[point_indice] += 1

            pt_calc = camera_extrinsic[:3, :3] @ point_3d + camera_extrinsic[:3, 3]
            if pt_calc[2] < EPSILON:
                continue
            pt_calc = pt_calc / np.linalg.norm(pt_calc)
            if not np.dot(pt_calc, camera_ray_local) > thres:
                invalid_ray.append(track_idx)
                invalid_obs_per_point[point_indice] += 1

        self.invalid_ray = invalid_ray
        print(f'find {len(self.invalid_ray)} invalid ray by angle error')

        invalid_points = []
        for point_idx in range(num_points):
            if total_obs_per_point[point_idx] > 0 and \
            total_obs_per_point[point_idx] - invalid_obs_per_point[point_idx] < config.BUNDLE_ADJUSTER_OPTIONS['min_num_view_per_track']:
                invalid_points.append(point_idx)

        self.invalid_points = invalid_points
        print(f'find {len(self.invalid_points)} invalid points (all rays invalid)')

    def coarse_loop(
            self,
            matching_dict,
            tracking_conf_thres, vis_thres, depth_conf_thres,
            keyframe_res,
            loop_results_idx,
            selected_idx,
            window_size,
            pgo_noise,
        ):
        self.coarse_loop_estimation(
            matching_dict,
            loop_results_idx,
            selected_idx,
            keyframe_res,
            tracking_conf_thres, vis_thres, depth_conf_thres,
        )
        # self.keyframe_scale_estimation(
        #     selected_idx,
        #     matching_dict,
        #     window_size,
        #     tracking_conf_thres
        # )
        loop_res = self.coarse_loop_optim(
            selected_idx,
            pgo_noise=pgo_noise
        )

        poses_list = []
        for i in range(self.N):

            Xi = loop_res.atSimilarity3(symbol('x', i))

            R = Xi.rotation()          # Rot3
            t = Xi.translation()       # numpy (3,1) 或 (3,) 取决于版本
            t = np.asarray(t).reshape(3, 1)  # 展平成 (3,)
            poses_list.append(np.hstack([R.matrix(), t.reshape(3, 1)])) 
        self.c2w_pose = torch.tensor(poses_list, dtype=torch.float64)
        self.w2c_pose = closed_form_inverse_se3(self.c2w_pose)
        self.point_clouds_global = torch.einsum('nij, nhwj -> nhwi', self.c2w_pose, homogenize_points(self.point_clouds_local).to(torch.float64))[..., :3]
        self.rotation_estimated = self.w2c_pose[:, :3, :3].to(torch.float64)
        self.rotation_estimated = project_to_SO3_torch(self.rotation_estimated)
        
        self.translation_estimated_c2w = self.c2w_pose[:, :3, 3].to(torch.float64)


    def keyframe_scale_estimation(
        self,
        selected_idx,
        matching_dict,
        window_size,
        tracking_conf_thres
    ):
        self.keyframe_relative_pose = {}
        for center_img_idx, (center_img, matching_info) in enumerate(matching_dict.items()):
            if center_img == selected_idx[-1]:
                continue
            window_index = max(0, (center_img-window_size)//window_size)
            window_start_index = window_size*window_index
            
            center_img_window_index = center_img - window_index*window_size
            
            query_coords = self.scale_per_center_image_dict[center_img]['tracking'][center_img]
            center_image_query_y = torch.clip(query_coords.round()[:, 1], min=0, max=self.h-1).long()
            center_image_query_x = torch.clip(query_coords.round()[:, 0], min=0, max=self.w-1).long()
            next_keyframe = selected_idx[selected_idx.index(center_img)+1]
            next_keyframe_window_index = next_keyframe - window_index*window_size

            next_keyframe_coords = matching_info['warp'][0, next_keyframe_window_index, center_image_query_y, center_image_query_x]
            next_keyframe_coords = (next_keyframe_coords+1)/2 * torch.tensor([self.w-1,self.h-1])[None]
            conf = matching_info['conf'][0, next_keyframe_window_index, center_image_query_y, center_image_query_x]

            coords_y = torch.clip(next_keyframe_coords[:, 1].round(), min=0, max=self.h-1).long()
            coords_x = torch.clip(next_keyframe_coords[:, 0].round(), min=0, max=self.w-1).long()
            src_pts = self.point_clouds_local[center_img][center_image_query_y, center_image_query_x]
            dst_pts = self.point_clouds_local[next_keyframe][coords_y, coords_x]

            sorted_values, sorted_indices = torch.sort(conf, descending=True)
            mask = sorted_values.sigmoid() > tracking_conf_thres


            num_sim_trans = 50
            num_sim_trans = min(num_sim_trans, sum(mask))
            if num_sim_trans < 10:
                continue

            source = o3d.geometry.PointCloud()
            source.points = o3d.utility.Vector3dVector(src_pts[sorted_indices][:num_sim_trans].numpy())

            target = o3d.geometry.PointCloud()
            target.points = o3d.utility.Vector3dVector(dst_pts[sorted_indices][:num_sim_trans].numpy())

            corres = o3d.utility.Vector2iVector(np.arange(num_sim_trans).reshape(-1, 1).repeat(2, axis=1))
            result = o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=True).compute_transformation(source, target, corres)
            scale = np.cbrt(np.linalg.det(result[:3, :3]))
            self.keyframe_relative_pose[center_img] = {
                next_keyframe: {
                    "scale": scale,
                    "R": result[:3, :3]/scale,
                    "t": result[:3, 3],
                }
            }

    def global_positioning(
            self,
            matching_dict,
            scale_w, scale_h,
            tracking_conf_thres, vis_thres, depth_conf_thres,
            window_size,
            intrinsic_normalized,
            keyframe_res,
            loop_results_idx,
            selected_idx,
            imgs,
            save_path
        ):
        self.intrinsic_normalized = intrinsic_normalized
        self.h_origin = self.h  * scale_h
        self.w_origin = self.w  * scale_w
        self.intrinsics = intrinsic_normalized.clone()
        self.intrinsics[:, 0] *= self.w_origin
        self.intrinsics[:, 1] *= self.h_origin
        self.scale_w = scale_w
        self.scale_h = scale_h
        # self.coarse_loop_estimation(
        #     matching_dict,
        #     loop_results_idx,
        #     selected_idx,
        #     keyframe_res,
        #     tracking_conf_thres, vis_thres, depth_conf_thres,
        # )

        # self.build_tracks(
        #     matching_dict,
        #     scale_w, scale_h,
        #     tracking_conf_thres, vis_thres, depth_conf_thres,
        #     window_size,
        #     intrinsic_normalized,
        #     keyframe_res,
        #     loop_results_idx,
        #     selected_idx,
        #     imgs,
        #     only_keyframe=True,
        # )
        # self.global_positioning_optim(only_keyframe=True)
        self.build_tracks_optimized(
            matching_dict,
            scale_w, scale_h,
            tracking_conf_thres, vis_thres, depth_conf_thres,
            window_size,
            intrinsic_normalized,
            keyframe_res,
            loop_results_idx,
            selected_idx,
            imgs,
        )
        del self.point_clouds_global
        torch.cuda.empty_cache() 
        self.global_positioning_optim()
        self.FilterTracksByAngle()
        self.NormalizeReconstruction()
        save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_gp.txt"))
        pass

    def coarse_loop_optim(
            self,
            selected_idx,
            keyframe_scale_optim=False,
            pgo_noise=0.1,
            ):

        graph = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()
        def make_sim3(R, t, s):
            rot = gtsam.Rot3(R)
            trans = np.array(t, dtype=float).reshape(3)
            return gtsam.Similarity3(rot, trans, float(s))

        def get_relative_pose_Rt(R_i, t_i, R_i1, t_i1):
            """
            c2w_i:  R_i, t_i
            c2w_i1: R_i1, t_i1
            
            inv(c2w_i) = [R_i^T | -R_i^T @ t_i]
            
            relative = inv(c2w_i) @ c2w_i1
            R_rel = R_i^T @ R_i1
            t_rel = R_i^T @ (t_i1 - t_i)
            """
            R_rel = R_i.T @ R_i1
            t_rel = R_i.T @ (t_i1 - t_i)
            return R_rel, t_rel
        for i in range(self.N):
            R = self.rotation_estimated[i].T
            t = self.translation_estimated_c2w[i]
            s = 1.0
            Xi = make_sim3(R, t, s)
            initial.insert(symbol('x', i), Xi)
        prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.ones(7) * 1e-6)
        X0 = make_sim3(np.eye(3), [0.0, 0.0, 0.0], 1.0)
        graph.add(gtsam.PriorFactorSimilarity3(symbol('x', selected_idx[0]), X0, prior_noise))


        # 噪声模型 (Rot, Trans, Scale)
        sig_rot = 0.001
        sig_trans = 0.001
        sig_scale = 0.001
        noise7 = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([sig_rot, sig_rot, sig_rot,
                    sig_trans, sig_trans, sig_trans,
                    sig_scale], dtype=float)
        )
        for i in range(self.N - 1):
            R_rel, t_rel = get_relative_pose_Rt(
                self.rotation_estimated[i].T, self.translation_estimated_c2w[i],
                self.rotation_estimated[i + 1].T, self.translation_estimated_c2w[i + 1]
            )
            Zij = make_sim3(R_rel, t_rel, 1.0)
            graph.add(gtsam.BetweenFactorSimilarity3(symbol('x', i), symbol('x', i+1), Zij, noise7))
        # 噪声模型 (Rot, Trans, Scale)
        sig_rot = pgo_noise
        sig_trans = pgo_noise
        sig_scale = pgo_noise
        noise7 = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([sig_rot, sig_rot, sig_rot,
                    sig_trans, sig_trans, sig_trans,
                    sig_scale], dtype=float)
        )
        for center_img, loop_res in self.loop_relative_pose.items():
            for loop_target, loop_pose in loop_res.items():
                # 在添加因子前打印检查
                # 计算当前初始估计中的相对位姿，与 result 比较
                # initial_R_rel = get_relative_pose_Rt(
                #                 self.rotation_estimated[center_img].T, self.translation_estimated_c2w[center_img],
                #                 self.rotation_estimated[loop_target].T, self.translation_estimated_c2w[loop_target]
                #             ) # 从 initial values 计算
                # print(center_img, loop_target)
                # print(f"Measured:\n{loop_pose}")
                # print(f"Expected:\n{initial_R_rel}")
                Zij = make_sim3(loop_pose['R'], loop_pose['t'], loop_pose['scale'])
                graph.add(gtsam.BetweenFactorSimilarity3(symbol('x', loop_target), symbol('x', center_img), Zij, noise7))

        if keyframe_scale_optim:
            for center_img, keyframe_scale_res in self.keyframe_relative_pose.items():
                for next_keyframe, kf_res in keyframe_scale_res.items():
                    # 在添加因子前打印检查
                    # 计算当前初始估计中的相对位姿，与 result 比较
                    initial_R_rel = get_relative_pose_Rt(
                                    self.rotation_estimated[next_keyframe].T, self.translation_estimated_c2w[next_keyframe],
                                    self.rotation_estimated[center_img].T, self.translation_estimated_c2w[center_img]
                                ) # 从 initial values 计算
                    print(next_keyframe, center_img)
                    print(f"Measured:\n{kf_res}")
                    print(f"Expected:\n{initial_R_rel}")

                    Zij = make_sim3(kf_res['R'], initial_R_rel[1], kf_res['scale'])
                    graph.add(gtsam.BetweenFactorSimilarity3(symbol('x', next_keyframe), symbol('x', center_img), Zij, noise7))
        
        
        params = gtsam.LevenbergMarquardtParams()
        # params.setVerbosityLM("SUMMARY")
        optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
        result = optimizer.optimize()
        return result

    def NormalizeReconstruction(self, fixed_scale=False, extent=10., p0=0.1, p1=0.9):
        coords = self.translation_estimated_c2w_refined.clone()
        coords_sorted = torch.sort(coords, dim=0)[0]
        P0 = int(p0 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else 0
        P1 = int(p1 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else coords.shape[0] - 1
        bbox_min = coords_sorted[P0]
        bbox_max = coords_sorted[P1]
        mean_coord = torch.mean(coords_sorted[P0:P1+1], dim=0)

        # default normalization
        scale = 1.
        if not fixed_scale:
            old_extent = np.linalg.norm(bbox_max - bbox_min)
            if old_extent >= 1e-6:
                    scale = extent / old_extent
            
        
        coords = (coords - mean_coord) * scale
        for idx, ext in enumerate(self.extrinsic_estimated):
            ext[:3, 3] = -ext[:3, :3] @ coords[idx]
        for points in self.tracking_points_3d_estimated:
            points[:] = (points[:] - mean_coord) * scale
        
    def BA(
            self,
            return_reproj_res=False,
            shared_intrinsics=False,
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
        cost_fn = reproject_simple_radial if camera_type == 2 else reproject_simple_pinhole

        class ReprojNonBatched(nn.Module):
            def __init__(self, extrinsics, intrinsics, points_3d, shared):
                super().__init__()
                self.shared = shared
                self.extrinsics = nn.Parameter(TrackingTensor(extrinsics)) 
                self.intrinsics = nn.Parameter(TrackingTensor(intrinsics))
                
                self.extrinsics.requires_grad_(BUNDLE_ADJUSTER_OPTIONS['optimize_poses'])
                self.intrinsics.requires_grad_(BUNDLE_ADJUSTER_OPTIONS['optimize_poses'])
                
                self.points_3d = nn.Parameter(TrackingTensor(points_3d))
                self.extrinsics.trim_SE3_grad = True

            def forward(self, points_2d, camera_indices, point_indices, camera_pps):
                ext = self.extrinsics[camera_indices]
                
                if not self.shared:
                    intrin = self.intrinsics[camera_indices]
                else:
                    intrin = self.intrinsics[torch.zeros_like(camera_indices)]
                    
                # camera_params = torch.cat([ext, intrin], dim=-1)
                points_3d = self.points_3d
                points_proj = cost_fn(points_3d[point_indices], ext, intrin, camera_pps[camera_indices])
                loss = points_proj - points_2d
                return loss

            def reproj_result(self, points_2d, camera_indices, point_indices, camera_pps):
                ext = self.extrinsics[camera_indices]
                
                if not self.shared:
                    intrin = self.intrinsics[camera_indices]
                else:
                    intrin = self.intrinsics[torch.zeros_like(camera_indices)]
                # camera_params = torch.cat([ext, intrin], dim=-1)
                points_3d = self.points_3d
                points_proj = cost_fn(points_3d[point_indices], ext, intrin, camera_pps[camera_indices])
                reproj_loss = points_proj - points_2d
                return points_proj, reproj_loss

        extrinsics_list = []
        intrinsics_list = []

        for image_idx, ext in enumerate(self.extrinsic_estimated):
            extrinsics_list.append(pp.mat2SE3(ext).tensor())
            if camera_type == 2:
                intrinsics_list.append(torch.tensor([
                    (self.intrinsics[image_idx, 0, 0] + self.intrinsics[image_idx, 1, 1])/2,
                    self.distorction_coeffs[image_idx] 
                ]))
            else:
                intrinsics_list.append(torch.tensor([
                    (self.intrinsics[image_idx, 0, 0] + self.intrinsics[image_idx, 1, 1])/2
                ]))
        extrinsics = torch.stack(extrinsics_list, dim=0).to(device).to(torch.float64)
        
        if shared_intrinsics:
            intrinsics = torch.stack(intrinsics_list, dim=0).mean(dim=0, keepdim=True).to(device).to(torch.float64)
        else:
            intrinsics = torch.stack(intrinsics_list, dim=0).to(device).to(torch.float64)
        # because principal point is not optimized, remove it from camera params
        camera_pps = torch.tensor([self.w_origin/2, self.h_origin/2], device=device, dtype=torch.float64).repeat(len(extrinsics), 1)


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


        model = ReprojNonBatched(extrinsics, intrinsics, points_3d, shared=shared_intrinsics)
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
        
        time_start = time.time()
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
            progress_bar.set_postfix({"loss": loss.item()/len(camera_indices)})
            time_elapse = time.time()- time_start
            # if time_elapse > 300:
            #     break

            
        progress_bar.close()
        self.update_after_BA(extrinsics, intrinsics, points_3d, shared_intrinsics)

        if return_reproj_res:
            self.reproj = {}
            reproj_res, reproj_loss = model.reproj_result(**input)
            self.reproj_res = reproj_res
            self.reproj_loss = reproj_loss
            for camera_idx in range(self.N):
                reproj_index = camera_indices == camera_idx
                reproj_points_idx =  point_indices[reproj_index]
                reproj_loss_i = torch.max(reproj_loss.abs(), dim=1)[0][reproj_index]
                reproj_mask = reproj_loss_i<1
                reproj_points_world = points_3d[reproj_points_idx][reproj_mask]
                reproj_points_local = torch.einsum('ij, nj -> ni', self.extrinsic_estimated[camera_idx].cuda(), homogenize_points(reproj_points_world))[..., :3]

                self.reproj[camera_idx] = {
                        "3d_points": reproj_points_local,
                        "2d_points": reproj_res[reproj_index][reproj_mask],
                    }
            pass


    def update_after_BA(
            self,
            extrinsics,
            intrinsics,
            points_3d,
            shared_intrinsics=False,
        ):

        updated_camera_extrinsics = pp.SE3(extrinsics).matrix().cpu()
        try:
            updated_distortion_coeffs = intrinsics[..., 1:].detach().cpu()
        except:
            updated_distortion_coeffs = None
        updated_focal_lengths = intrinsics[:, 0].detach().cpu()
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
        if updated_distortion_coeffs != None:
            self.distorction_coeffs = updated_distortion_coeffs.clone()
        if shared_intrinsics:
            self.intrinsics = self.intrinsics.repeat(self.N, 1, 1)
            if updated_distortion_coeffs != None:
                self.distorction_coeffs = self.distorction_coeffs.repeat(self.N, 1)

        pass

    def get_scale_ransac(self, X, Y, iterations=100, threshold=0.05):
        """
        X, Y: 一维 Tensor (N,)
        """
        best_scale = 1.0
        max_inliers = 0
        
        n = X.shape[0]
        if n < 2: return (X @ Y) / (X @ X + 1e-12)

        for _ in range(iterations):
            # 1. 随机选一个点计算 scale
            idx = torch.randint(0, n, (1,))
            s = Y[idx] / (X[idx] + 1e-12)
            
            # 2. 计算残差
            residuals = (s * X - Y).abs()
            
            # 3. 统计内点 (Inliers)
            inliers = residuals < threshold
            num_inliers = inliers.sum()
            
            # 4. 更新最优模型
            if num_inliers > max_inliers:
                max_inliers = num_inliers
                # 用所有内点重新计算最小二乘 (Refinement)
                X_in = X[inliers]
                Y_in = Y[inliers]
                best_scale = (X_in @ Y_in) / (X_in @ X_in + 1e-12)
                
        return best_scale

    def recompute_depth_scales(self):
        self.scale = []
        grid = torch.zeros((self.N, self.h, self.w, 3), dtype=self.point_clouds_local.dtype, device=self.point_clouds_local.device)
        for cam_idx in range(self.N):
            points = self.reproj[cam_idx]["3d_points"].cpu().to(torch.float32)
            pixels = self.reproj[cam_idx]["2d_points"].cpu()

            point_origin = self.point_clouds_local[cam_idx]

            rows = (pixels[:, 0]//self.scale_w).long()
            cols = (pixels[:, 1]//self.scale_h).long()
            grid[cam_idx, cols, rows] = points

            point_origin = point_origin[cols, rows]
            X = point_origin[..., -1].reshape(-1)
            Y = points[..., -1].reshape(-1)

            self.scale.append(self.get_scale_ransac(X, Y).item())
        self.scale = torch.tensor(self.scale)

    def BA_iteration(self, save_path=None, save_dense=False, imgs=None, shared_intrinsics=False,):
        save_dense = save_dense
        config.INLIER_THRESHOLD_OPTIONS['max_reprojection_error'] = 0.001
        if not hasattr(self, 'distortion_coeffs'):
            self.distorction_coeffs = torch.zeros(self.N, 1)
        for iter in range(3):
            self.BA(return_reproj_res=(iter==2), shared_intrinsics=shared_intrinsics)
            self.FilterTracksByReprojectionNormalized(max_reprojection_error=config.INLIER_THRESHOLD_OPTIONS['max_reprojection_error'] * max(1, 10*(3 - iter)))
        # self.BA(return_reproj_res=(iter==2), shared_intrinsics=shared_intrinsics)
        
        if save_path is not None:
            if save_dense:
                self.recompute_depth_scales()
                depth = self.point_clouds_local[self.selected_idx][..., 2:3]  # (N, H, W, 1)
                non_edge = ~depth_edge(depth, rtol=0.03)
                depth_scaled = depth * self.scale[self.selected_idx][..., None, None, None]  # (N, H, W, 1)
                self.point_clouds_local_refine = self._project_depth_to_3d(depth_scaled, self.intrinsics[self.selected_idx], self.distorction_coeffs[self.selected_idx], self.scale_h, self.scale_w).to(torch.float32)
                # self.point_clouds_local_refine = self.scale[self.selected_idx][..., None, None, None] * self.point_clouds_local[self.selected_idx]
                self.c2w_estimated = closed_form_inverse_se3(self.extrinsic_estimated[self.selected_idx]).to(torch.float32)
                self.point_clouds_global_refine = torch.einsum('nij, nhwj -> nhwi', self.c2w_estimated, homogenize_points(self.point_clouds_local_refine))[..., :3]
                import os
                from plyfile import PlyData, PlyElement
                os.makedirs(save_path, exist_ok=True)
                points_np = self.point_clouds_global_refine.reshape(-1, 3).detach().cpu().numpy().astype(np.float32)
                rgbs_np = imgs[self.selected_idx].permute(0, 2, 3, 1).reshape(-1, 3).detach().cpu().numpy().astype(np.float32)
                # points_mask = self.point_masks[self.selected_idx].reshape(-1).detach().cpu().numpy()
                points_mask = np.logical_and(self.point_conf[self.selected_idx].reshape(-1).detach().cpu().numpy()>0.2, non_edge.reshape(-1).cpu().numpy())
                points_np = points_np[points_mask]
                rgbs_np = rgbs_np[points_mask]
                rgbs_np = np.clip(rgbs_np * 255.0, 0, 255).astype(np.uint8)
                N = points_np.shape[0]
                idx = np.random.choice(N, size=max(1, N // 1), replace=False)

                points_np_ds = points_np[idx]
                rgbs_np_ds   = rgbs_np[idx]
                vertex = np.empty(
                    points_np_ds.shape[0],
                    dtype=[
                        ('x', 'f4'),
                        ('y', 'f4'),
                        ('z', 'f4'),
                        ('red', 'u1'),
                        ('green', 'u1'),
                        ('blue', 'u1')
                    ]
                )
                vertex['x'] = points_np_ds[:, 0]
                vertex['y'] = points_np_ds[:, 1]
                vertex['z'] = points_np_ds[:, 2]
                vertex['red'] = rgbs_np_ds[:, 0]
                vertex['green'] = rgbs_np_ds[:, 1]
                vertex['blue'] = rgbs_np_ds[:, 2]
                ply_el = PlyElement.describe(vertex, 'vertex')
                PlyData([ply_el], text=False).write(os.path.join(save_path, 'points_dense.ply'))  # text=True 为 ASCII，False 为 binary
                save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_final.txt"), w2c=True)
            else:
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
            np.savetxt(os.path.join(save_path, "intrinsics.txt"), self.intrinsics.reshape(-1, 9).numpy())
            np.savetxt(os.path.join(save_path, "distortions.txt"), self.distorction_coeffs.numpy())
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
                                            torch.hstack([disto_coeff, torch.zeros(num_valid, 3)]) if disto_coeff.shape[1] != 0 else torch.zeros(num_valid, 4),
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

    def _project_depth_to_3d(self, depth, intrinsics, distortion_coeffs, scale_h, scale_w, scale_factor=1.0):
        """
        将深度图投影到相机坐标系 3D 点
        
        Args:
            depth: (N, H, W, 1) 缩放后的深度
            intrinsics: (N, 3, 3) 内参矩阵
            distortion_coeffs: (N, 1) [k1] 径向畸变系数
            scale_factor: 额外放大倍数
        
        Returns:
            points_3d: (N, H, W, 3) 相机坐标系下的 3D 点 [x, y, z]
        """
        N, H, W, _ = depth.shape
        device = depth.device
        
        # 创建网格坐标
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float64),
            torch.arange(W, device=device, dtype=torch.float64),
            indexing='ij'
        )  # (H, W)
        
        # 提取内参
        fx = intrinsics[:, 0, 0].view(N, 1, 1)/scale_w  # (N, 1, 1, 1)
        fy = intrinsics[:, 1, 1].view(N, 1, 1)/scale_h 
        cx = intrinsics[:, 0, 2].view(N, 1, 1)/scale_w 
        cy = intrinsics[:, 1, 2].view(N, 1, 1)/scale_h 
        
        # 像素坐标 → 归一化坐标
        x_norm = (x_grid - cx) / fx  # (N, H, W)
        y_norm = (y_grid - cy) / fy
        
        # 径向畸变
        r2 = x_norm ** 2 + y_norm ** 2
        r4 = r2 ** 2
        k1 = distortion_coeffs[:, 0].view(N, 1, 1)

        
        distortion_factor = 1.0 + k1 * r2 
        
        # 归一化坐标应用畸变
        x_norm_distorted = x_norm * distortion_factor
        y_norm_distorted = y_norm * distortion_factor
        
        # 乘以深度得到相机坐标系 3D 点
        x_cam = depth.squeeze(-1) * x_norm_distorted * scale_factor
        y_cam = depth.squeeze(-1) * y_norm_distorted * scale_factor
        z_cam = depth.squeeze(-1) * scale_factor
        
        return torch.stack([x_cam, y_cam, z_cam], dim=-1)  # (N, H, W, 3)