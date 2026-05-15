import numpy as np
import os
from queue import Queue

import kornia
import networkx as nx
import open3d as o3d
import pypose as pp
import torch
import tqdm
from pypose.optim.kernel import Huber
from scipy.sparse import csc_matrix, diags, lil_matrix
from scipy.spatial.transform import Rotation as R
from sksparse.cholmod import cholesky
from torch import nn
from bae.autograd.function import TrackingTensor, map_transform
from bae.optim import LM
from bae.utils.ba import rotate_quat
from bae.utils.pysolvers import PCG
from dataset_vggt.util import closed_form_inverse_se3
from instantsfm.controllers.config import Config
from instantsfm.utils.cost_function import pairwise_cost
from instantsfm.utils.l1_solver import L1Solver
from pi3.utils.geometry import depth_edge, homogenize_points
from post_processing_utils.geometry import project_to_SO3_torch
from post_processing_utils.save_camera_traj import save_kitti_poses
from post_processing_utils.tree import BFS


config = Config('colmap')
EPSILON = 1e-10
config.INLIER_THRESHOLD_OPTIONS['max_angle_error'] = 5.0


@map_transform
def reproject_simple_pinhole(points, ext, intrinsics, principal_point):
    """Project world points into pixels with a simple pinhole camera.

    Inputs:
        points: Tensor[..., 3], world-space points.
        ext: Tensor[..., 7], PyPose SE(3) camera transform parameters.
        intrinsics: Tensor[..., 1], focal length.
        principal_point: Tensor[..., 2], pixel-space principal point.
    Output:
        points_proj: Tensor[..., 2], pixel coordinates.
    """
    points_proj = rotate_quat(points, ext)
    points_proj = points_proj[..., :2] / points_proj[..., 2].unsqueeze(-1)
    focal = intrinsics[..., -1].unsqueeze(-1)
    points_proj = points_proj * focal + principal_point
    return points_proj


@map_transform
def reproject_simple_radial(points, ext, intrinsics, principal_point):
    """Project world points into pixels with one radial distortion term.

    Inputs:
        points: Tensor[..., 3], world-space points.
        ext: Tensor[..., 7], PyPose SE(3) camera transform parameters.
        intrinsics: Tensor[..., 2], [focal, k1].
        principal_point: Tensor[..., 2], pixel-space principal point.
    Output:
        points_proj: Tensor[..., 2], pixel coordinates.
    """
    points_proj = rotate_quat(points, ext)
    points_proj = points_proj[..., :2] / points_proj[..., 2].unsqueeze(-1)
    focal = intrinsics[..., -2].unsqueeze(-1)
    radial_k1 = intrinsics[..., -1].unsqueeze(-1)
    r2 = torch.sum(points_proj[..., :2]**2, dim=-1).unsqueeze(-1)
    points_proj = points_proj * (1 + radial_k1 * r2) * focal + principal_point
    return points_proj


class PostOptimization:
    """Post-process Pi3X window predictions into global poses and points.

    State shape conventions:
        N: number of images.
        H, W: network-space image height and width.
        P: number of optimized 3D tracks.
        O: number of 2D observations/rays across all tracks.
    """

    def __init__(
        self,
        scale_per_center_image_dict
    ):
        """Store per-keyframe relative predictions.

        Inputs:
            scale_per_center_image_dict: dict keyed by center image id. Each value
                stores per-related-frame relative pose, depth, confidence, and tracks.
        Output:
            None. The dict is stored on self.
        """
        self.scale_per_center_image_dict = scale_per_center_image_dict

    def _make_loop_observation_weights(self, loop_weight, device=None, dtype=torch.float64):
        """Build per-observation weights for tracks created from loop matches.

        Inputs:
            loop_weight: float multiplier for loop-closure observations.
            device: optional torch device for the returned tensor.
            dtype: torch dtype for the returned tensor.
        Output:
            Tensor[O] with value loop_weight on loop observations and 1 otherwise.
        """
        num_observations = len(self.camera_rays)
        target_device = device
        if target_device is None and hasattr(self, "loop_observation_mask"):
            target_device = self.loop_observation_mask.device
        weights = torch.ones(num_observations, dtype=dtype, device=target_device)
        if hasattr(self, "loop_observation_mask"):
            loop_mask = self.loop_observation_mask.to(device=target_device)
            weights[loop_mask] = loop_weight
        return weights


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
        """Initialize global cameras and local point clouds from a spanning tree.

        Inputs:
            G: networkx.Graph over N image ids. Edge weight is match support.
            N: int, number of images.
            selected_idx: list[int] of keyframe image ids.
            local_points_list: list of Tensor[1, T, H, W, 3], per-window local points.
            depth_conf_list: list of Tensor[1, T, H, W, 1], per-window depth logits.
            final_scale: dict[int, float], global scale per keyframe.
            scale_per_center_image_dict: dict, relative pose/depth/track cache.
            keyframes_connection_dict: dict used to choose edge orientation.
            loop_results: dict of loop candidates, currently not used here.
        Outputs:
            Sets self.c2w_pose Tensor[N, 4, 4], self.w2c_pose Tensor[N, 4, 4],
            self.point_clouds_local Tensor[N, H, W, 3], self.point_clouds_global
            Tensor[N, H, W, 3], confidence masks, rotations, translations, N/H/W.
        """
        self.selected_idx = selected_idx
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
            transpose_pose_signal = False
            if current in selected_idx and current_parent not in selected_idx:
                current, current_parent = current_parent, current
                transpose_pose_signal = True
            elif current in selected_idx and current_parent in selected_idx:
                if current not in scale_per_center_image_dict[current_parent]['pose_scale'] or \
                        scale_per_center_image_dict[current_parent]['pose_scale'][current] == None:
                    current, current_parent = current_parent, current
                    transpose_pose_signal = True
                elif (current, current_parent) in keyframes_connection_dict:
                    current, current_parent = current_parent, current
                    transpose_pose_signal = True   

            pose_scale_within_window = scale_per_center_image_dict[current_parent]['pose_scale'][current]
            depth_scale_within_window = scale_per_center_image_dict[current_parent]['depth_scale'][current]
            global_scale = final_scale[current_parent]
            assert pose_scale_within_window != None

            relative_pose = scale_per_center_image_dict[current_parent]['relative_pose'][current].clone()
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

        self.c2w_pose = torch.stack([cam2world_dict[i] for i in range(N)])
        self.point_clouds_local = torch.stack([pointclouds_dict[i] for i in range(N)])

        self.NormalizeReconstruction_init()
        self.w2c_pose = closed_form_inverse_se3(self.c2w_pose)

        self.point_clouds_global = torch.einsum('nij, nhwj -> nhwi', self.c2w_pose, homogenize_points(self.point_clouds_local))[..., :3]
        self.point_masks = torch.sigmoid(torch.stack([mask_dict[i] for i in range(N)]).squeeze()) > 0.1
        self.point_conf = torch.sigmoid(torch.stack([mask_dict[i] for i in range(N)]).squeeze())
        
        # Project numerical estimates back to SO(3) before rotation averaging.
        self.rotation_estimated = self.w2c_pose[:, :3, :3].to(torch.float64)
        self.rotation_estimated = project_to_SO3_torch(self.rotation_estimated)
        
        self.translation_estimated_c2w = self.c2w_pose[:, :3, 3].to(torch.float64)
        self.N, self.h, self.w, _ = self.point_clouds_local.shape

    def NormalizeReconstruction_init(self, fixed_scale=False, extent=10., p0=0.1, p1=0.9):
        """Normalize the initial reconstruction extent.

        Inputs:
            fixed_scale: bool. If True, keep scale at 1.0.
            extent: float. Target percentile-bbox diagonal when scaling is enabled.
            p0, p1: float. Percentiles used to ignore translation outliers.
        Outputs:
            Updates self.c2w_pose[:, :3, 3] Tensor[N, 3] and
            self.point_clouds_local Tensor[N, H, W, 3] in place.
        """
        coords = self.c2w_pose[:, :3, 3].clone()
        coords_sorted = torch.sort(coords, dim=0)[0]
        P0 = int(p0 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else 0
        P1 = int(p1 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else coords.shape[0] - 1
        bbox_min = coords_sorted[P0]
        bbox_max = coords_sorted[P1]
        mean_coord = torch.mean(coords_sorted[P0:P1+1], dim=0)

        scale = 1.
        if not fixed_scale:
            old_extent = np.linalg.norm(bbox_max - bbox_min)
            if old_extent >= 1e-6:
                    scale = extent / old_extent
            
        
        self.c2w_pose[:, :3, 3] = (coords - mean_coord) * scale
        self.point_clouds_local = self.point_clouds_local * scale

    def coarse_loop_estimation(
        self,
        matching_dict,
        loop_results,
        selected_idx,
        keyframe_res,
        tracking_conf_thres, vis_thres, depth_conf_thres,
    ):
        """Estimate Sim3 loop constraints from keyframe-to-keyframe matches.

        Inputs:
            matching_dict: dict keyed by center image id, with warp/conf tensors.
            loop_results: dict[int, list[int]], indices in selected_idx.
            selected_idx: list[int], global image ids for keyframes.
            keyframe_res: dict of Pi3X keyframe inference outputs.
            tracking_conf_thres: float confidence threshold.
            vis_thres: float, accepted for API compatibility.
            depth_conf_thres: float, accepted for API compatibility.
        Outputs:
            Sets self.loop_relative_pose as dict[center_img][target_img] with
            scale: float, R: ndarray[3, 3], t: ndarray[3].
        """
        self.loop_relative_pose = {}
        for center_img, matching_info in matching_dict.items():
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

                loop_res = {}
                for idx, loop_res_idx in enumerate(loop_corres_list[1:]):
                    coords_y = torch.clip(coords[idx, :, 1].round(), min=0, max=self.h-1).long()
                    coords_x = torch.clip(coords[idx, :, 0].round(), min=0, max=self.w-1).long()
                    dst_pts = self.point_clouds_local[selected_idx[loop_res_idx]][coords_y, coords_x]
                    dst_conf = conf[idx]
                    sorted_values, sorted_indices = torch.sort(dst_conf, descending=True)
                    mask = sorted_values.sigmoid() > tracking_conf_thres
                    num_sim_trans = min(50, int(mask.sum().item()))
                    if num_sim_trans < 10:
                        continue

                    source_np = src_pts[sorted_indices][:num_sim_trans].numpy()
                    target_np = dst_pts[sorted_indices][:num_sim_trans].numpy()

                    source = o3d.geometry.PointCloud()
                    source.points = o3d.utility.Vector3dVector(source_np)

                    target = o3d.geometry.PointCloud()
                    target.points = o3d.utility.Vector3dVector(target_np)

                    # Correspondences are aligned by construction after sorting.
                    corres = o3d.utility.Vector2iVector(np.arange(num_sim_trans).reshape(-1, 1).repeat(2, axis=1))

                    # with_scaling=True estimates a Sim3 transform.
                    result = o3d.pipelines.registration.TransformationEstimationPointToPoint(
                        with_scaling=True).compute_transformation(source, target, corres)
                    scale = np.cbrt(np.linalg.det(result[:3, :3]))
                    transformed_source = source_np @ result[:3, :3].T + result[:3, 3]
                    residual = np.linalg.norm(transformed_source - target_np, axis=1)
                    loop_res[selected_idx[loop_res_idx]] = {
                        "scale": scale,
                        "R": result[:3, :3]/scale,
                        "t": result[:3, 3],
                        "num_matches": num_sim_trans,
                        "rmse": float(np.sqrt(np.mean(residual ** 2))),
                        "median_residual": float(np.median(residual)),
                    }
                self.loop_relative_pose[center_img] = loop_res
                    
    def SetupLinearSystem(
        self,
        N,
        scale_per_center_image_dict
    ):
        """Build the sparse rotation averaging system.

        Inputs:
            N: int, number of images.
            scale_per_center_image_dict: dict with relative_pose entries.
        Outputs:
            Sets self.rel_temp_info, self.sparse_matrix with shape
            [3 * num_relative_pairs + 3, 3 * N], self.tangent_space_step
            ndarray[N], and self.tangent_space_residual ndarray[3 * pairs + 3].
        """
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
        """Compute tangent-space rotation residuals.

        Inputs:
            Uses self.rotation_estimated Tensor[N, 3, 3] and self.rel_temp_info.
        Outputs:
            Updates self.tangent_space_residual ndarray[3 * pairs + 3].
        """
        for pair_id, pair_info in self.rel_temp_info.items():
            related_img, center_img = (pair_id)

            R1 = self.rotation_estimated[related_img]
            R2 = self.rotation_estimated[center_img]

            self.tangent_space_residual[pair_info['index']:pair_info['index']+3] = -R.from_matrix(R2.T @ pair_info['R_rel'] @ R1).as_rotvec()
    
        self.tangent_space_residual[-3:] = R.from_matrix(torch.eye(3, dtype=torch.float64) @ self.rotation_estimated[self.root]).as_rotvec()

    def SolveL1Regression(self, ROTATION_ESTIMATOR_OPTIONS=config.ROTATION_ESTIMATOR_OPTIONS, L1_SOLVER_OPTIONS=config.L1_SOLVER_OPTIONS):
        """Run L1 rotation averaging.

        Inputs:
            ROTATION_ESTIMATOR_OPTIONS: dict with iteration/convergence settings.
            L1_SOLVER_OPTIONS: dict passed to InstantSFM L1Solver.
        Output:
            bool indicating solver success. Updates self.rotation_estimated.
        """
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
        """Apply the current tangent-space update to all global rotations.

        Inputs:
            self.tangent_space_step: ndarray[3 * N].
        Output:
            Updates self.rotation_estimated Tensor[N, 3, 3] in place.
        """
        for image_id in range(len(self.rotation_estimated)):
            self.rotation_estimated[image_id] @= torch.tensor(R.from_rotvec(-self.tangent_space_step[3*image_id:3*image_id+3]).as_matrix())

    def ComputeAverageStepSize(self):
        """Return the mean SO(3) tangent update norm across cameras.

        Inputs:
            self.tangent_space_step: ndarray[3 * N].
        Output:
            float average update norm.
        """
        total_update = 0.
        for image_id in range(len(self.rotation_estimated)):
            total_update += np.linalg.norm(self.tangent_space_step[3*image_id:3*image_id+3])
        return total_update / len(self.rotation_estimated)


    def SolveIRLS(self, ROTATION_ESTIMATOR_OPTIONS):
        """Refine rotations with IRLS after L1 initialization.

        Inputs:
            ROTATION_ESTIMATOR_OPTIONS: dict with IRLS sigma and iteration settings.
        Output:
            bool indicating solver success. Updates self.rotation_estimated.
        """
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
        """Estimate globally consistent rotations from pairwise relative poses.

        Inputs:
            G: networkx.Graph over N images.
            N: int, number of images.
            selected_idx: list[int] of keyframe image ids.
            local_points_list: list[Tensor[1, T, H, W, 3]].
            depth_conf_list: list[Tensor[1, T, H, W, 1]].
            final_scale: dict[int, float].
            scale_per_center_image_dict: relative prediction cache.
            keyframes_connection_dict: edge-orientation hints.
            loop_results: dict of loop candidates.
            save_path: path where poses_init.txt is written.
        Outputs:
            bool. Updates self.rotation_estimated Tensor[N, 3, 3] and filters
            invalid relative rotations into self.invalid_pairs.
        """
        self.selected_idx = selected_idx
        self.scale_per_center_image_dict = scale_per_center_image_dict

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

        return True


    def FilterRotations(self, max_angle=config.INLIER_THRESHOLD_OPTIONS['max_rotation_error']):
        """Mark relative rotations whose angular error exceeds a threshold.

        Inputs:
            max_angle: float degrees.
        Outputs:
            Sets self.invalid_pairs as list[(related_img, center_img)].
        """
        num_invalid = 0
        self.invalid_pairs = []
        for pair_id, pair_info in self.rel_temp_info.items():
            related_img, center_img = (pair_id)
            R1 = self.rotation_estimated[related_img]
            R2 = self.rotation_estimated[center_img]

            pose1 = R1 @ R2.T
            pose2 = pair_info['R_rel']

            rotation_matrix = pose1 @ pose2[:3, :3]
            trace = np.trace(rotation_matrix)
            cos_r = np.clip((trace - 1) / 2, -1.0, 1.0)
            angle = np.rad2deg(np.arccos(cos_r))
            if angle > max_angle:
                self.invalid_pairs.append(pair_id)
                num_invalid += 1
        print('Filtered', num_invalid, 'relative rotation with angle >', max_angle, 'degrees')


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
        """Build 3D tracks and camera rays from dense keyframe match grids.

        Inputs:
            matching_dict: dict keyed by center image id. For each key:
                warp: Tensor[1, T, H, W, 2] in normalized [-1, 1] grid coords.
                conf: Tensor[1, T, H, W] confidence probabilities.
                window_index: int.
            scale_w/scale_h: float network-to-original pixel scale.
            tracking_conf_thres: float minimum match confidence.
            vis_thres: float, accepted for API compatibility.
            depth_conf_thres: float minimum depth confidence probability.
            window_size: int sliding-window stride.
            intrinsic_normalized: Tensor[N, 3, 3] normalized intrinsics.
            keyframe_res: optional dict of loop inference outputs.
            loop_results: dict[int, list[int]], indices into selected_idx.
            selected_idx: list[int] global keyframe ids.
            imgs: Tensor[N, 3, H, W].
            only_keyframe: bool. If True, keep only keyframe observations.
        Outputs:
            Sets:
                self.tracking_points_3d: Tensor[P, 3].
                self.features_2d: Tensor[O, 2] in network pixels.
                self.camera_rays: Tensor[O, 3] world-frame unit rays.
                self.camera_rays_local: Tensor[O, 3] camera-frame unit rays.
                self.points_indices: LongTensor[O], observation-to-point ids.
                self.camera_indices: LongTensor[O], observation-to-camera ids.
                self.conf: Tensor[O], observation confidences.
                self.rgbs: Tensor[P, 3], mean RGB per point in [0, 1].
        """
        intrinsic_normalized_inv = torch.inverse(intrinsic_normalized)
        
        device = self.point_clouds_global.device
        imgs = imgs.to(device)
        intrinsic_normalized_inv = intrinsic_normalized_inv.to(device)
        self.rotation_estimated = self.rotation_estimated.to(device)
        
        # Collect per-center chunks and concatenate once at the end.
        all_points_3d = []
        all_features_2d = []
        all_camera_rays = []
        all_camera_rays_local = []
        all_points_indices = []
        all_camera_indices = []
        all_conf = []
        all_loop_observation_masks = []
        all_rgbs = []
        
        global_point_offset = 0

        for center_img, matching_info in matching_dict.items():
            window_index = matching_info['window_index']
            window_start_index = window_size * window_index
            
            query_coords = self.scale_per_center_image_dict[center_img]['tracking'][center_img]
            center_image_query_y = torch.clip(query_coords.round()[:, 1], min=0, max=self.h-1).long()
            center_image_query_x = torch.clip(query_coords.round()[:, 0], min=0, max=self.w-1).long()
            
            coords = matching_info['warp'][0, :, center_image_query_y, center_image_query_x]
            coords = (coords + 1) / 2 * torch.tensor([self.w - 1, self.h - 1], device=device)[None, None]
            conf = matching_info['conf'][0, :, center_image_query_y, center_image_query_x]
            depth_conf = torch.stack(list(self.scale_per_center_image_dict[center_img]['depth_conf'].values())).squeeze().to(device)
            
            window_end_index = window_start_index + conf.shape[0]
            
            if only_keyframe:
                frame_indices = torch.arange(window_start_index, window_end_index, device=device)
                is_keyframe = torch.isin(frame_indices, torch.tensor(selected_idx, device=device))
                conf = is_keyframe[:, None] * conf

            center_img_keyframe_index = selected_idx.index(center_img) if center_img in selected_idx else -1
            
            if keyframe_res != {} and center_img_keyframe_index in loop_results:
                loop_corres_list = loop_results[center_img_keyframe_index]
                loop_tensor = torch.tensor(loop_corres_list, device=device)
                loop_global_indices = torch.tensor(selected_idx, device=device)[loop_tensor]
                outside_mask = (loop_global_indices < window_start_index) | (loop_global_indices >= window_end_index)
                
                idx_in_loop = 0
                
                res = keyframe_res[center_img_keyframe_index]
                outside_coords = res['finer_matching_AB']['warp_AB'][idx_in_loop, outside_mask][:, center_image_query_y, center_image_query_x]
                outside_coords = (outside_coords + 1) / 2 * torch.tensor([self.w - 1, self.h - 1], device=device)[None, None]
                outside_conf = res['finer_matching_AB']['confidence_AB'][idx_in_loop, outside_mask][:, center_image_query_y, center_image_query_x, 0].sigmoid()
                outside_depth_conf = res['conf'][0, outside_mask, ..., 0]
                outside_global_indices = loop_global_indices[outside_mask]
            else:
                outside_coords = torch.empty((0, coords.shape[1], 2), device=device)
                outside_conf = torch.empty((0, coords.shape[1]), device=device)
                outside_depth_conf = torch.empty((0, self.h, self.w), device=device)
                outside_global_indices = torch.empty((0,), dtype=torch.long, device=device)

            coords_all = torch.cat([coords, outside_coords], dim=0)
            conf_all = torch.cat([conf, outside_conf], dim=0)
            loop_observation_mask = torch.cat(
                [
                    torch.zeros_like(conf, dtype=torch.bool),
                    torch.ones_like(outside_conf, dtype=torch.bool),
                ],
                dim=0,
            )
            depth_conf_raw = torch.cat([depth_conf, outside_depth_conf], dim=0)
            camera_index_all = torch.cat([torch.arange(window_start_index, window_end_index, device=device), outside_global_indices])

            ys = coords_all[..., 1].clip(0, self.h - 1).long()
            xs = coords_all[..., 0].clip(0, self.w - 1).long()
            depth_conf_all = torch.sigmoid(depth_conf_raw[torch.arange(coords_all.shape[0], device=device)[:, None], ys, xs])
            
            tracking_mask = (conf_all > tracking_conf_thres) & (depth_conf_all > depth_conf_thres) & \
                            (coords_all[..., 0] >= 0) & (coords_all[..., 1] >= 0) & \
                            (coords_all[..., 0] <= self.w-1) & (coords_all[..., 1] <= self.h-1)

            valid_counts = tracking_mask.sum(dim=0)
            min_obs = 2 if only_keyframe else 3
            point_mask = valid_counts >= min_obs
            
            if not point_mask.any():
                continue

            tracking_mask = tracking_mask[:, point_mask]
            coords_all = coords_all[:, point_mask]
            conf_all = conf_all[:, point_mask]
            loop_observation_mask = loop_observation_mask[:, point_mask]
            
            # Transpose first so observations are grouped by point id.
            p_idx, f_idx = torch.where(tracking_mask.T) 

            curr_camera_indices = camera_index_all[f_idx]
            curr_coords = coords_all[f_idx, p_idx]
            curr_coords_rnd = curr_coords.round().long()
            curr_coords_rnd[:, 0].clamp_(0, self.w - 1)
            curr_coords_rnd[:, 1].clamp_(0, self.h - 1)
            
            pts_3d_obs = self.point_clouds_global[curr_camera_indices, curr_coords_rnd[:, 1], curr_coords_rnd[:, 0]]
            rgbs_obs = imgs[curr_camera_indices, :, curr_coords_rnd[:, 1], curr_coords_rnd[:, 0]]

            num_valid_tracks = point_mask.sum().item()
            track_pts_sum = torch.zeros((num_valid_tracks, 3), device=device, dtype=torch.float64)
            track_rgb_sum = torch.zeros((num_valid_tracks, 3), device=device)
            track_counts = valid_counts[point_mask].to(torch.float64)

            track_pts_sum.index_add_(0, p_idx, pts_3d_obs.to(torch.float64))
            track_rgb_sum.index_add_(0, p_idx, rgbs_obs.to(torch.float))
            
            mean_pts_3d = track_pts_sum / track_counts[:, None]
            mean_rgbs = track_rgb_sum / track_counts[:, None]

            norm_coords = curr_coords / torch.tensor([self.w, self.h], device=device)
            homo_coords = torch.cat([norm_coords, torch.ones((norm_coords.shape[0], 1), device=device)], dim=-1)
            
            K_inv_obs = intrinsic_normalized_inv[curr_camera_indices]
            R_c2w_obs = self.rotation_estimated[curr_camera_indices].transpose(1, 2)
            
            rays_local = torch.bmm(K_inv_obs.float(), homo_coords.unsqueeze(-1)).squeeze(-1)
            rays_local /= torch.norm(rays_local, dim=1, keepdim=True)
            rays_world = torch.bmm(R_c2w_obs.float(), rays_local.unsqueeze(-1)).squeeze(-1)

            all_points_3d.append(mean_pts_3d)
            all_features_2d.append(curr_coords)
            all_camera_rays.append(rays_world)
            all_camera_rays_local.append(rays_local)
            all_points_indices.append(p_idx + global_point_offset)
            all_camera_indices.append(curr_camera_indices)
            all_conf.append(conf_all[f_idx, p_idx])
            all_loop_observation_masks.append(loop_observation_mask[f_idx, p_idx])
            all_rgbs.append(mean_rgbs)
            
            global_point_offset += num_valid_tracks

        if len(all_points_3d) > 0:
            self.tracking_points_3d = torch.cat(all_points_3d).to(torch.float64)
            self.features_2d = torch.cat(all_features_2d)
            self.camera_rays = torch.cat(all_camera_rays).to(torch.float64)
            self.camera_rays_local = torch.cat(all_camera_rays_local).to(torch.float64)
            self.points_indices = torch.cat(all_points_indices)
            self.camera_indices = torch.cat(all_camera_indices)
            self.conf = torch.cat(all_conf)
            self.loop_observation_mask = torch.cat(all_loop_observation_masks)
            self.rgbs = torch.cat(all_rgbs)
        
        if only_keyframe:
            max_keyframe_idx = max(selected_idx) + 1
            self.lookup = torch.full((max_keyframe_idx,), -1, dtype=torch.long, device=device)
            self.lookup[torch.tensor(selected_idx, device=device)] = torch.arange(len(selected_idx), device=device)
            self.selected_idx = selected_idx

        self._validate_track_state_shapes()

    def _validate_track_state_shapes(self):
        """Validate the sparse track tensors used by GP and BA.

        Inputs:
            Uses current instance state after build_tracks_optimized().
        Outputs:
            None. Raises AssertionError with shape details if a contract is broken.
        """
        num_points = self.tracking_points_3d.shape[0]
        num_observations = self.features_2d.shape[0]
        assert self.tracking_points_3d.shape == (num_points, 3), self.tracking_points_3d.shape
        assert self.features_2d.shape == (num_observations, 2), self.features_2d.shape
        assert self.camera_rays.shape == (num_observations, 3), self.camera_rays.shape
        assert self.camera_rays_local.shape == (num_observations, 3), self.camera_rays_local.shape
        assert self.points_indices.shape[0] == num_observations, self.points_indices.shape
        assert self.camera_indices.shape[0] == num_observations, self.camera_indices.shape
        assert self.conf.shape[0] == num_observations, self.conf.shape
        assert self.loop_observation_mask.shape[0] == num_observations, self.loop_observation_mask.shape
        assert self.rgbs.shape == (num_points, 3), self.rgbs.shape
        if num_observations > 0:
            assert int(self.points_indices.max()) < num_points, (self.points_indices.max(), num_points)
            assert int(self.camera_indices.max()) < self.N, (self.camera_indices.max(), self.N)

    def global_positioning_optim(
        self,
        only_keyframe=False,
        loop_weight=1.0,
        GLOBAL_POSITIONER_OPTIONS=config.GLOBAL_POSITIONER_OPTIONS,
        device="cuda",
        ):
        """Optimize camera centers and sparse 3D tracks from bearing rays.

        Inputs:
            only_keyframe: bool. If True, optimize selected keyframe centers only.
            loop_weight: float residual weight multiplier for loop observations.
            GLOBAL_POSITIONER_OPTIONS: dict with LM iteration/loss settings.
            device: str or torch.device.
        Required state:
            self.translation_estimated_c2w: Tensor[N, 3].
            self.tracking_points_3d: Tensor[P, 3].
            self.camera_rays: Tensor[O, 3].
            self.points_indices: LongTensor[O].
            self.camera_indices: LongTensor[O].
            self.conf: Tensor[O].
        Outputs:
            Updates self.translation_estimated_c2w_refined Tensor[N, 3],
            self.extrinsic_estimated Tensor[N, 4, 4], and
            self.tracking_points_3d_estimated Tensor[P, 3].
        """

        cost_fn = pairwise_cost
        class PairwiseNonBatched(nn.Module):
            """Non-batched bearing-only global positioning residual model."""

            def __init__(self, camera_translations, points_3d, scales, scale_indices=None):
                """Create optimizable camera centers, points, and per-ray scales.

                Inputs:
                    camera_translations: Tensor[N or K, 3].
                    points_3d: Tensor[P, 3].
                    scales: Tensor[O, 1].
                    scale_indices: optional LongTensor of scale rows to freeze.
                Outputs:
                    None. Registers PyTorch parameters.
                """
                super().__init__()
                self.translations = nn.Parameter(TrackingTensor(camera_translations))  # [num_cams, 3]
                self.points_3d = nn.Parameter(TrackingTensor(points_3d))  # [num_pts, 3]
                self.scales = nn.Parameter(TrackingTensor(scales))
                if scale_indices is not None:
                    all_indices = torch.arange(scales.shape[0], device=scales.device)
                    self.scales.optimize_indices = all_indices[~torch.isin(all_indices, scale_indices)]

            def forward(self, translations, camera_indices, point_indices, is_calibrated, conf, obs_weights):
                """Compute bearing residuals for all observations.

                Inputs:
                    translations: Tensor[O, 3], observed world-frame unit rays.
                    camera_indices: LongTensor[O].
                    point_indices: LongTensor[O].
                    is_calibrated: BoolTensor[N or K].
                    conf: Tensor[O].
                    obs_weights: Tensor[O], extra observation weights.
                Output:
                    Tensor[O, 4] residuals expected by InstantSFM pairwise_cost.
                """
                camera_translations = self.translations
                points_3d = self.points_3d
                loss = cost_fn(points_3d[point_indices], camera_translations[camera_indices], self.scales, translations, is_calibrated[camera_indices])
                loss = loss * conf.unsqueeze(-1) * obs_weights.sqrt().unsqueeze(-1)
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
            "obs_weights": self._make_loop_observation_weights(loop_weight, device=device),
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
        """Reject ray observations with large 3D bearing disagreement.

        Inputs:
            max_angle_error: float degrees.
        Required state:
            self.tracking_points_3d_estimated: Tensor[P, 3].
            self.camera_rays_local: Tensor[O, 3].
            self.points_indices: LongTensor[O].
            self.camera_indices: LongTensor[O].
            self.extrinsic_estimated: Tensor[N, 4, 4].
        Outputs:
            Sets self.invalid_ray list[int] and self.invalid_points list[int].
        """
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
        ):
        """Apply coarse loop Sim3 optimization to the current reconstruction.

        Inputs:
            matching_dict: keyframe match cache.
            tracking_conf_thres: float match confidence threshold.
            vis_thres: float, accepted for API compatibility.
            depth_conf_thres: float, accepted for API compatibility.
            keyframe_res: dict of loop inference outputs.
            loop_results_idx: dict[int, list[int]], indices into selected_idx.
            selected_idx: list[int] global keyframe ids.
            window_size: int.
        Outputs:
            Updates self.c2w_pose Tensor[N, 4, 4], self.w2c_pose Tensor[N, 4, 4],
            self.point_clouds_global Tensor[N, H, W, 3], rotations, and translations.
        """
        self.coarse_loop_estimation(
            matching_dict,
            loop_results_idx,
            selected_idx,
            keyframe_res,
            tracking_conf_thres, vis_thres, depth_conf_thres,
        )
        optimized_c2w = self.coarse_loop_optim(
            selected_idx
        )

        poses_list = []
        for i in range(self.N):
            poses_list.append(optimized_c2w[i, :3, :4])
        self.c2w_pose = torch.tensor(np.stack(poses_list), dtype=torch.float64)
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
        """Estimate Sim3 scale constraints between consecutive keyframes.

        Inputs:
            selected_idx: list[int] global keyframe ids.
            matching_dict: keyframe match cache.
            window_size: int.
            tracking_conf_thres: float.
        Outputs:
            Sets self.keyframe_relative_pose as nested dict with scale/R/t entries.
        """
        self.keyframe_relative_pose = {}
        for center_img, matching_info in matching_dict.items():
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


            num_sim_trans = min(50, int(mask.sum().item()))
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
            save_path, 
            skip_gp=False,
            loop_weight_gp=1.0,
        ):
        """Build tracks and estimate global camera translations.

        Inputs:
            matching_dict: keyframe match cache.
            scale_w/scale_h: float network-to-original pixel scale.
            tracking_conf_thres: float.
            vis_thres: float, accepted for API compatibility.
            depth_conf_thres: float.
            window_size: int.
            intrinsic_normalized: Tensor[N, 3, 3].
            keyframe_res: optional loop inference outputs.
            loop_results_idx: dict[int, list[int]], indices into selected_idx.
            selected_idx: list[int] global keyframe ids.
            imgs: Tensor[N, 3, H, W].
            save_path: output directory for poses_gp.txt.
            skip_gp: bool. If True, use current poses and skip LM.
            loop_weight_gp: float residual weight multiplier for loop observations.
        Outputs:
            Sets intrinsics Tensor[N, 3, 3] in original pixels, track tensors,
            self.extrinsic_estimated Tensor[N, 4, 4], and writes poses_gp.txt.
        """
        self.intrinsic_normalized = intrinsic_normalized
        self.h_origin = self.h  * scale_h
        self.w_origin = self.w  * scale_w
        self.intrinsics = intrinsic_normalized.clone()
        self.intrinsics[:, 0] *= self.w_origin
        self.intrinsics[:, 1] *= self.h_origin
        self.scale_w = scale_w
        self.scale_h = scale_h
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
        if skip_gp:
            self.extrinsic_estimated = self.w2c_pose.clone()
            self.invalid_points = []
            self.invalid_ray = []
            self.tracking_points_3d_estimated = self.tracking_points_3d.clone()
        else:
            self.global_positioning_optim(loop_weight=loop_weight_gp)
            self.FilterTracksByAngle()
            self.NormalizeReconstruction()
        save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_gp.txt"))

    def coarse_loop_optim(
            self,
            selected_idx,
            keyframe_scale_optim=False,
            ):
        """Optimize a robust Sim3 pose graph with PyPose.

        Inputs:
            selected_idx: list[int] global keyframe ids. The first keyframe is fixed.
            keyframe_scale_optim: bool. If True, add consecutive keyframe scale factors.
        Required state:
            self.rotation_estimated: Tensor[N, 3, 3] world-to-camera rotations.
            self.translation_estimated_c2w: Tensor[N, 3].
            self.loop_relative_pose: dict from coarse_loop_estimation().
        Outputs:
            ndarray[N, 4, 4] optimized c2w matrices. The rotation block is
            projected back to SE3 by removing each node's Sim3 scale.
        """

        translations_np = self.translation_estimated_c2w.detach().cpu().numpy()
        bbox_min = np.percentile(translations_np, 10, axis=0)
        bbox_max = np.percentile(translations_np, 90, axis=0)
        scene_extent = max(float(np.linalg.norm(bbox_max - bbox_min)), 1.0)
        adjacent_steps = np.linalg.norm(np.diff(translations_np, axis=0), axis=1)
        valid_steps = adjacent_steps[adjacent_steps > 1e-6]
        median_step = float(np.median(valid_steps)) if len(valid_steps) > 0 else 0.02 * scene_extent

        def make_sim3_matrix(R, t, s):
            """Build a 4x4 Sim3 matrix using the [sR | t] convention.

            Inputs:
                R: ndarray[3, 3].
                t: array-like[3], matrix translation.
                s: float scale.
            Output:
                ndarray[4, 4].
            """
            R = np.asarray(R.detach().cpu() if torch.is_tensor(R) else R, dtype=float)
            trans = np.asarray(t.detach().cpu() if torch.is_tensor(t) else t, dtype=float).reshape(3)
            scale = float(s)
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = scale * R
            matrix[:3, 3] = trans
            return matrix

        def make_sigmas(sig_rot, sig_trans, sig_scale):
            """Create a 7D Sim3 sigma vector for residual whitening."""
            return np.array([
                sig_rot, sig_rot, sig_rot,
                sig_trans, sig_trans, sig_trans,
                sig_scale,
            ], dtype=np.float64)

        def get_relative_pose_Rt(R_i, t_i, R_i1, t_i1):
            """
            c2w_i:  R_i, t_i
            c2w_i1: R_i1, t_i1
            
            inv(c2w_i) = [R_i^T | -R_i^T @ t_i]
            
            relative = inv(c2w_i) @ c2w_i1
            R_rel = R_i^T @ R_i1
            t_rel = R_i^T @ (t_i1 - t_i)
            """
            R_i = np.asarray(R_i.detach().cpu() if torch.is_tensor(R_i) else R_i, dtype=float)
            t_i = np.asarray(t_i.detach().cpu() if torch.is_tensor(t_i) else t_i, dtype=float)
            R_i1 = np.asarray(R_i1.detach().cpu() if torch.is_tensor(R_i1) else R_i1, dtype=float)
            t_i1 = np.asarray(t_i1.detach().cpu() if torch.is_tensor(t_i1) else t_i1, dtype=float)
            R_rel = R_i.T @ R_i1
            t_rel = R_i.T @ (t_i1 - t_i)
            return R_rel, t_rel

        def rotation_angle(R_delta):
            """Return the SO3 angle in radians for a relative rotation matrix."""
            cos_theta = (np.trace(R_delta) - 1.0) * 0.5
            return float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))

        def should_accept_loop(loop_target, center_img, loop_pose):
            """Reject loop edges that disagree too much with the current trajectory."""
            scale = float(loop_pose["scale"])
            if not np.isfinite(scale) or scale < 0.5 or scale > 2.0:
                return False, "scale"

            R_pred, t_pred = get_relative_pose_Rt(
                self.rotation_estimated[loop_target].T,
                self.translation_estimated_c2w[loop_target],
                self.rotation_estimated[center_img].T,
                self.translation_estimated_c2w[center_img],
            )
            R_meas = np.asarray(loop_pose["R"], dtype=float)
            t_meas = np.asarray(loop_pose["t"], dtype=float).reshape(3)

            rot_err = rotation_angle(R_meas @ R_pred.T)
            trans_ref = max(float(np.linalg.norm(t_pred)), median_step, 1e-6)
            trans_err = float(np.linalg.norm(t_meas - t_pred) / trans_ref)
            if rot_err > np.deg2rad(45.0):
                return False, "rotation"
            if trans_err > 5.0:
                return False, "translation"
            return True, "accepted"

        def loop_noise(loop_pose):
            """Use match support and point residuals to weaken uncertain loops."""
            num_matches = max(int(loop_pose.get("num_matches", 10)), 1)
            rmse = float(loop_pose.get("rmse", 0.0))
            residual_ref = max(0.02 * scene_extent, 1e-3)
            match_factor = np.sqrt(50.0 / max(num_matches, 10))
            residual_factor = max(1.0, rmse / residual_ref)
            quality_factor = float(np.clip(match_factor * residual_factor, 1.0, 5.0))
            return make_sigmas(
                sig_rot=0.25 * quality_factor,
                sig_trans=max(0.08 * scene_extent, 5.0 * median_step) * quality_factor,
                sig_scale=0.30 * quality_factor,
            )

        initial_mats = []
        for i in range(self.N):
            R = self.rotation_estimated[i].T
            t = self.translation_estimated_c2w[i]
            initial_mats.append(make_sim3_matrix(R, t, 1.0))

        edges = []
        measurements = []
        sigmas = []
        seq_sigmas = make_sigmas(
            sig_rot=0.03,
            sig_trans=max(0.01 * scene_extent, 0.05 * median_step, 1e-3),
            sig_scale=0.03,
        )
        for i in range(self.N - 1):
            R_rel, t_rel = get_relative_pose_Rt(
                self.rotation_estimated[i].T, self.translation_estimated_c2w[i],
                self.rotation_estimated[i + 1].T, self.translation_estimated_c2w[i + 1]
            )
            edges.append([i, i + 1])
            measurements.append(make_sim3_matrix(R_rel, t_rel, 1.0))
            sigmas.append(seq_sigmas)

        accepted_loops = 0
        rejected_loops = {}
        for center_img, loop_res in self.loop_relative_pose.items():
            for loop_target, loop_pose in loop_res.items():
                accept, reason = should_accept_loop(loop_target, center_img, loop_pose)
                if not accept:
                    rejected_loops[reason] = rejected_loops.get(reason, 0) + 1
                    continue
                edges.append([loop_target, center_img])
                measurements.append(make_sim3_matrix(loop_pose['R'], loop_pose['t'], loop_pose['scale']))
                sigmas.append(loop_noise(loop_pose))
                accepted_loops += 1
        if self.loop_relative_pose:
            print(
                "coarse_loop_optim: "
                f"accepted {accepted_loops} loop edges, rejected {sum(rejected_loops.values())} {rejected_loops}"
            )

        if keyframe_scale_optim:
            for center_img, keyframe_scale_res in self.keyframe_relative_pose.items():
                for next_keyframe, kf_res in keyframe_scale_res.items():
                    initial_R_rel = get_relative_pose_Rt(
                                    self.rotation_estimated[next_keyframe].T, self.translation_estimated_c2w[next_keyframe],
                                    self.rotation_estimated[center_img].T, self.translation_estimated_c2w[center_img]
                                )
                    print(next_keyframe, center_img)
                    print(f"Measured:\n{kf_res}")
                    print(f"Expected:\n{initial_R_rel}")

                    edges.append([next_keyframe, center_img])
                    measurements.append(make_sim3_matrix(kf_res['R'], initial_R_rel[1], kf_res['scale']))
                    sigmas.append(loop_noise(kf_res))

        class PoseGraph(nn.Module):
            """PyPose Sim3 graph with a hard root prior in whitened residual space."""

            def __init__(self, nodes, root_index):
                super().__init__()
                self.nodes = pp.Parameter(nodes)
                self.root_index = root_index

            def forward(self, graph_edges, graph_measurements, graph_sigmas):
                """Return whitened Sim3 residuals for all edges plus the root prior."""
                node_i = self.nodes[graph_edges[:, 0]]
                node_j = self.nodes[graph_edges[:, 1]]
                edge_error = graph_measurements.Inv() @ node_i.Inv() @ node_j
                edge_residual = edge_error.Log().tensor() / graph_sigmas
                prior_residual = self.nodes[self.root_index].Log().tensor() / 1e-6
                return torch.cat([edge_residual, prior_residual[None]], dim=0)

        initial_tensor = torch.as_tensor(np.stack(initial_mats), dtype=torch.float64)
        edge_tensor = torch.as_tensor(np.asarray(edges), dtype=torch.long)
        measurement_tensor = torch.as_tensor(np.stack(measurements), dtype=torch.float64)
        sigma_tensor = torch.as_tensor(np.stack(sigmas), dtype=torch.float64)

        graph = PoseGraph(pp.mat2Sim3(initial_tensor), selected_idx[0])
        import pypose.optim.solver as ppos
        import pypose.optim.strategy as ppost
        from pypose.optim.scheduler import StopOnPlateau

        optimizer = pp.optim.LM(
            graph,
            solver=ppos.Cholesky(),
            strategy=ppost.TrustRegion(radius=1e4),
            kernel=Huber(1.345),
            min=1e-6,
            vectorize=False,
        )
        scheduler = StopOnPlateau(optimizer, steps=100, patience=5, decreasing=1e-3, verbose=False)
        scheduler.optimize(input=(
            edge_tensor,
            pp.mat2Sim3(measurement_tensor),
            sigma_tensor,
        ))

        optimized_mats = graph.nodes.matrix().detach().cpu().numpy()
        for i in range(optimized_mats.shape[0]):
            scale = np.cbrt(max(np.linalg.det(optimized_mats[i, :3, :3]), 1e-12))
            optimized_mats[i, :3, :3] /= scale
        return optimized_mats

    def NormalizeReconstruction(self, fixed_scale=False, extent=10., p0=0.1, p1=0.9):
        """Normalize refined camera centers and sparse points.

        Inputs:
            fixed_scale: bool. If True, keep scale at 1.0.
            extent: float target percentile-bbox diagonal.
            p0, p1: float percentile range for robust translation bounds.
        Outputs:
            Updates self.extrinsic_estimated Tensor[N, 4, 4] and
            self.tracking_points_3d_estimated Tensor[P, 3] in place.
        """
        coords = self.translation_estimated_c2w_refined.clone()
        coords_sorted = torch.sort(coords, dim=0)[0]
        P0 = int(p0 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else 0
        P1 = int(p1 * (coords.shape[0] - 1)) if coords.shape[0] > 3 else coords.shape[0] - 1
        bbox_min = coords_sorted[P0]
        bbox_max = coords_sorted[P1]
        mean_coord = torch.mean(coords_sorted[P0:P1+1], dim=0)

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
            loop_weight=1.0,
            device="cuda",
            BUNDLE_ADJUSTER_OPTIONS=config.BUNDLE_ADJUSTER_OPTIONS,
        ):
        """Run bundle adjustment over poses, focal/distortion, and 3D points.

        Inputs:
            return_reproj_res: bool. If True, cache per-camera reprojection results.
            shared_intrinsics: bool. If True, optimize one shared intrinsic vector.
            camera_type: int. 2 uses SIMPLE_RADIAL; otherwise simple pinhole.
            loop_weight: float residual weight multiplier for loop observations.
            device: str or torch.device for LM tensors.
            BUNDLE_ADJUSTER_OPTIONS: dict with LM and optimization flags.
        Required state:
            self.extrinsic_estimated: Tensor[N, 4, 4].
            self.intrinsics: Tensor[N, 3, 3] in original pixels.
            self.distorction_coeffs: Tensor[N, 1] or Tensor[1, 1].
            self.features_2d: Tensor[O, 2] in network pixels.
            self.camera_indices: LongTensor[O].
            self.points_indices: LongTensor[O].
            self.tracking_points_3d_estimated: Tensor[P, 3].
        Outputs:
            Updates camera/point state via update_after_BA(). If requested, sets
            self.reproj, self.reproj_res Tensor[O_valid, 2], and
            self.reproj_loss Tensor[O_valid, 2].
        """
        cost_fn = reproject_simple_radial if camera_type == 2 else reproject_simple_pinhole

        class ReprojNonBatched(nn.Module):
            """Non-batched reprojection residual model for BA."""

            def __init__(self, extrinsics, intrinsics, points_3d, shared):
                """Create BA parameters.

                Inputs:
                    extrinsics: Tensor[N, 7], PyPose SE(3) parameters.
                    intrinsics: Tensor[N or 1, C], C is 1 or 2.
                    points_3d: Tensor[P_valid, 3].
                    shared: bool, whether intrinsics has one shared row.
                Outputs:
                    None. Registers PyTorch parameters.
                """
                super().__init__()
                self.shared = shared
                self.extrinsics = nn.Parameter(TrackingTensor(extrinsics)) 
                self.intrinsics = nn.Parameter(TrackingTensor(intrinsics))
                
                self.extrinsics.requires_grad_(BUNDLE_ADJUSTER_OPTIONS['optimize_poses'])
                self.intrinsics.requires_grad_(BUNDLE_ADJUSTER_OPTIONS['optimize_poses'])
                
                self.points_3d = nn.Parameter(TrackingTensor(points_3d))
                self.extrinsics.trim_SE3_grad = True

            def forward(self, points_2d, camera_indices, point_indices, camera_pps, obs_weights):
                """Compute reprojection residuals.

                Inputs:
                    points_2d: Tensor[O_valid, 2] in original pixels.
                    camera_indices: LongTensor[O_valid].
                    point_indices: LongTensor[O_valid].
                    camera_pps: Tensor[N, 2], fixed principal points.
                    obs_weights: Tensor[O_valid], extra observation weights.
                Output:
                    Tensor[O_valid, 2] pixel residuals.
                """
                ext = self.extrinsics[camera_indices]
                
                if not self.shared:
                    intrin = self.intrinsics[camera_indices]
                else:
                    intrin = self.intrinsics[torch.zeros_like(camera_indices)]
                    
                points_3d = self.points_3d
                points_proj = cost_fn(points_3d[point_indices], ext, intrin, camera_pps[camera_indices])
                loss = points_proj - points_2d
                loss = loss * obs_weights.sqrt().unsqueeze(-1)
                return loss

            def reproj_result(self, points_2d, camera_indices, point_indices, camera_pps, obs_weights):
                """Return projected points and residuals for diagnostics.

                Inputs:
                    points_2d: Tensor[O_valid, 2].
                    camera_indices: LongTensor[O_valid].
                    point_indices: LongTensor[O_valid].
                    camera_pps: Tensor[N, 2].
                    obs_weights: Tensor[O_valid], accepted for API parity.
                Outputs:
                    points_proj: Tensor[O_valid, 2].
                    reproj_loss: Tensor[O_valid, 2].
                """
                ext = self.extrinsics[camera_indices]
                
                if not self.shared:
                    intrin = self.intrinsics[camera_indices]
                else:
                    intrin = self.intrinsics[torch.zeros_like(camera_indices)]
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
        # Principal point is fixed at image center and is not optimized.
        camera_pps = torch.tensor([self.w_origin/2, self.h_origin/2], device=device, dtype=torch.float64).repeat(len(extrinsics), 1)


        points_2d_list = []
        camera_indices_list = []
        point_indices_list = []
        points_3d_list = []
        obs_weights_list = []
        point_indice_last = None

        invalid_ray_set = set(self.invalid_ray)
        invalid_points_set = set(self.invalid_points)
        obs_weights_all = self._make_loop_observation_weights(loop_weight)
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
            obs_weights_list.append(float(obs_weights_all[track_idx].item()))

        points_2d = torch.tensor(np.array(points_2d_list), dtype=torch.float64, device=device)
        camera_indices = torch.tensor(np.array(camera_indices_list), dtype=torch.int32, device=device)
        point_indices = torch.tensor(np.array(point_indices_list), dtype=torch.int32, device=device)  
        points_3d = torch.tensor(np.array(points_3d_list), dtype=torch.float64, device=device)
        obs_weights = torch.tensor(np.array(obs_weights_list), dtype=torch.float64, device=device)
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
            "obs_weights": obs_weights,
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
                if loss_history[-1] == loss_history[-2]:
                    break
            progress_bar.set_postfix({"loss": loss.item()/len(camera_indices)})

            
        progress_bar.close()
        self.update_after_BA(extrinsics, intrinsics, points_3d, shared_intrinsics)

        if return_reproj_res:
            self.reproj = {}
            with torch.no_grad():
                reproj_res, reproj_loss = model.reproj_result(**input)
                self.reproj_res = reproj_res.detach().cpu()
                self.reproj_loss = reproj_loss.detach().cpu()
                for camera_idx in range(self.N):
                    reproj_index = camera_indices == camera_idx
                    reproj_points_idx = point_indices[reproj_index]
                    reproj_loss_i = torch.max(reproj_loss.abs(), dim=1)[0][reproj_index]
                    reproj_mask = reproj_loss_i < 1
                    reproj_points_world = points_3d[reproj_points_idx][reproj_mask]
                    camera_ext = self.extrinsic_estimated[camera_idx].to(
                        device=reproj_points_world.device,
                        dtype=reproj_points_world.dtype,
                    )
                    reproj_points_local = torch.einsum(
                        'ij, nj -> ni',
                        camera_ext,
                        homogenize_points(reproj_points_world.tensor()),
                    )[..., :3]

                    self.reproj[camera_idx] = {
                            "3d_points": reproj_points_local.detach().cpu(),
                            "2d_points": reproj_res[reproj_index][reproj_mask].detach().cpu(),
                        }

    def update_after_BA(
            self,
            extrinsics,
            intrinsics,
            points_3d,
            shared_intrinsics=False,
        ):
        """Copy optimized BA parameters back to module state.

        Inputs:
            extrinsics: TrackingTensor/Tensor[N, 7], PyPose SE(3) parameters.
            intrinsics: TrackingTensor/Tensor[N or 1, C], where C is 1 or 2.
            points_3d: TrackingTensor/Tensor[P_valid, 3].
            shared_intrinsics: bool. If True, repeat one optimized intrinsic to N.
        Outputs:
            Updates self.extrinsic_estimated Tensor[N, 4, 4],
            self.intrinsics Tensor[N, 3, 3], self.distorction_coeffs Tensor[N, 1],
            and valid rows of self.tracking_points_3d_estimated Tensor[P, 3].
        """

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

        return None

    def get_scale_ransac(self, X, Y, iterations=100, threshold=0.05):
        """Estimate a robust scalar scale with one-point RANSAC.

        Inputs:
            X: Tensor[M], source depths.
            Y: Tensor[M], target depths.
            iterations: int number of random hypotheses.
            threshold: float inlier residual threshold.
        Output:
            Tensor scalar scale mapping X to Y.
        """
        best_scale = 1.0
        max_inliers = 0
        
        n = X.shape[0]
        if n < 2: return (X @ Y) / (X @ X + 1e-12)

        for _ in range(iterations):
            idx = torch.randint(0, n, (1,))
            s = Y[idx] / (X[idx] + 1e-12)
            
            residuals = (s * X - Y).abs()
            
            inliers = residuals < threshold
            num_inliers = inliers.sum()
            
            if num_inliers > max_inliers:
                max_inliers = num_inliers
                X_in = X[inliers]
                Y_in = Y[inliers]
                best_scale = (X_in @ Y_in) / (X_in @ X_in + 1e-12)
                
        return best_scale

    def recompute_depth_scales(self):
        """Estimate per-camera depth scale from final reprojection cache.

        Inputs:
            Uses self.reproj[cam_idx]["3d_points"] Tensor[M_i, 3] and
            self.reproj[cam_idx]["2d_points"] Tensor[M_i, 2].
        Outputs:
            Sets self.scale Tensor[N].
        """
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



    def _write_point_cloud(self, save_path, filename, points_np, rgbs_np):
        """Write a colored point cloud as binary PLY.

        Inputs:
            save_path: output directory.
            filename: output filename.
            points_np: ndarray[P, 3] float32.
            rgbs_np: ndarray[P, 3] uint8.
        Outputs:
            None. Writes a PLY file.
        """
        from plyfile import PlyData, PlyElement

        vertex = np.empty(
            points_np.shape[0],
            dtype=[
                ('x', 'f4'),
                ('y', 'f4'),
                ('z', 'f4'),
                ('red', 'u1'),
                ('green', 'u1'),
                ('blue', 'u1'),
            ],
        )
        vertex['x'] = points_np[:, 0]
        vertex['y'] = points_np[:, 1]
        vertex['z'] = points_np[:, 2]
        vertex['red'] = rgbs_np[:, 0]
        vertex['green'] = rgbs_np[:, 1]
        vertex['blue'] = rgbs_np[:, 2]
        ply_el = PlyElement.describe(vertex, 'vertex')
        PlyData([ply_el], text=False).write(os.path.join(save_path, filename))

    def BA_iteration(self, save_path=None, save_dense=False, imgs=None, shared_intrinsics=False, loop_weight=1.0):
        """Run repeated BA and reprojection filtering, then save artifacts.

        Inputs:
            save_path: optional output directory.
            save_dense: bool. If True, save a dense depth-derived PLY.
            imgs: Tensor[N, 3, H, W], required when saving point colors.
            shared_intrinsics: bool. If True, optimize one shared intrinsic vector.
            loop_weight: float residual weight multiplier for loop observations.
        Outputs:
            Updates optimized camera/point state. Writes poses_final.txt,
            intrinsics.txt, distortions.txt, and either points_dense.ply or points.ply.
        """
        config.INLIER_THRESHOLD_OPTIONS['max_reprojection_error'] = 0.001
        if not hasattr(self, 'distorction_coeffs'):
            self.distorction_coeffs = torch.zeros(self.N, 1)
        for iter_idx in range(3):
            self.BA(return_reproj_res=False, shared_intrinsics=shared_intrinsics, loop_weight=loop_weight)
            reproj_thres = config.INLIER_THRESHOLD_OPTIONS['max_reprojection_error'] * max(1, 10 * (3 - iter_idx))
            self.FilterTracksByReprojectionNormalized(max_reprojection_error=reproj_thres)
            torch.cuda.empty_cache()
        self.BA(return_reproj_res=True, shared_intrinsics=shared_intrinsics, loop_weight=loop_weight)
        torch.cuda.empty_cache()
        
        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)
            if save_dense:
                self.recompute_depth_scales()
                depth = self.point_clouds_local[self.selected_idx][..., 2:3]  # (N, H, W, 1)
                non_edge = ~depth_edge(depth, rtol=0.03)
                depth_scaled = depth * self.scale[self.selected_idx][..., None, None, None]  # (N, H, W, 1)
                self.point_clouds_local_refine = self._project_depth_to_3d(depth_scaled, self.intrinsics[self.selected_idx], self.distorction_coeffs[self.selected_idx], self.scale_h, self.scale_w).to(torch.float32)
                self.c2w_estimated = closed_form_inverse_se3(self.extrinsic_estimated[self.selected_idx]).to(torch.float32)
                self.point_clouds_global_refine = torch.einsum('nij, nhwj -> nhwi', self.c2w_estimated, homogenize_points(self.point_clouds_local_refine))[..., :3]
                points_np = self.point_clouds_global_refine.reshape(-1, 3).detach().cpu().numpy().astype(np.float32)
                rgbs_np = imgs[self.selected_idx].permute(0, 2, 3, 1).reshape(-1, 3).detach().cpu().numpy().astype(np.float32)
                points_mask = np.logical_and(
                    self.point_conf[self.selected_idx].reshape(-1).detach().cpu().numpy() > 0.5,
                    non_edge.reshape(-1).cpu().numpy(),
                )
                points_np = points_np[points_mask]
                rgbs_np = rgbs_np[points_mask]
                rgbs_np = np.clip(rgbs_np * 255.0, 0, 255).astype(np.uint8)
                num_points = points_np.shape[0]
                idx = np.random.choice(num_points, size=max(1, num_points), replace=False)
                points_np_ds = points_np[idx]
                rgbs_np_ds = rgbs_np[idx]
                self._write_point_cloud(save_path, 'points_dense.ply', points_np_ds, rgbs_np_ds)
                save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_final.txt"), w2c=True)
            else:
                valid_list = torch.ones(len(self.tracking_points_3d_estimated), dtype=torch.bool)
                valid_list[self.invalid_points] = False
                points_np = self.tracking_points_3d_estimated[valid_list].detach().cpu().numpy().astype(np.float32)
                rgbs_np = self.rgbs[valid_list].detach().cpu().numpy()
                rgbs_np = np.clip(rgbs_np * 255.0, 0, 255).astype(np.uint8)
                self._write_point_cloud(save_path, 'points.ply', points_np, rgbs_np)
                save_kitti_poses(self.extrinsic_estimated, os.path.join(save_path, "poses_final.txt"), w2c=True)
            np.savetxt(os.path.join(save_path, "intrinsics.txt"), self.intrinsics.reshape(-1, 9).numpy())
            np.savetxt(os.path.join(save_path, "distortions.txt"), self.distorction_coeffs.numpy())

    def FilterTracksByReprojectionNormalized(self, max_reprojection_error):
        """Reject observations by normalized-camera reprojection error.

        Inputs:
            max_reprojection_error: float threshold in normalized image coordinates.
        Required state:
            self.features_2d: Tensor[O, 2] in network pixels.
            self.points_indices: LongTensor[O].
            self.camera_indices: LongTensor[O].
            self.tracking_points_3d_estimated: Tensor[P, 3].
            self.extrinsic_estimated: Tensor[N, 4, 4].
            self.intrinsics: Tensor[N, 3, 3].
            self.distorction_coeffs: Tensor[N, 1].
        Outputs:
            Extends self.invalid_ray and recomputes self.invalid_points.
        """
        counter = 0


        valid_mask = torch.ones(len(self.points_indices), dtype=torch.bool)
        if self.invalid_ray:
            valid_mask[torch.tensor(self.invalid_ray, dtype=torch.long)] = False

        point_invalid = torch.isin(self.points_indices, torch.tensor(self.invalid_points, dtype=torch.long))
        valid_mask &= ~point_invalid

        valid_idx = torch.where(valid_mask)[0]
        world_points = self.tracking_points_3d_estimated[self.points_indices[valid_idx]]
        feature_2d = self.features_2d[valid_idx]* torch.tensor([self.scale_w, self.scale_h])[None]  
        intrinsics = self.intrinsics[self.camera_indices[valid_idx]]
        disto_coeff = self.distorction_coeffs[self.camera_indices[valid_idx]]
        image_world2cams = self.extrinsic_estimated[self.camera_indices[valid_idx]]
        num_valid = len(disto_coeff)

        local_points = torch.einsum('bij, bj -> bi', image_world2cams, homogenize_points(world_points))[:, :3]
        
        valid_mask_tracking = local_points[:, 2] > EPSILON

        feature_undisto = kornia.geometry.calibration.undistort_points(
                                            feature_2d.unsqueeze(1),
                                            intrinsics,
                                            torch.hstack([disto_coeff, torch.zeros(num_valid, 3, device=disto_coeff.device)]) if disto_coeff.shape[1] != 0 else torch.zeros(num_valid, 4, device=disto_coeff.device),
                                            torch.eye(3, device=feature_2d.device, dtype=feature_2d.dtype).unsqueeze(0)
                                        ).squeeze(1)

        local_points_normalized = (local_points / (local_points[:, 2:]+EPSILON))[:, :2]

        reprojection_errors = torch.norm(feature_undisto - local_points_normalized, dim=1)
        valid_mask_tracking = torch.logical_and(valid_mask_tracking, (reprojection_errors < max_reprojection_error))

        self.invalid_ray += valid_idx[~valid_mask_tracking].tolist()

        num_rays = len(self.points_indices)
        ray_valid_mask = torch.ones(num_rays, dtype=torch.bool)
        if self.invalid_ray:
            ray_valid_mask[torch.tensor(self.invalid_ray, dtype=torch.long)] = False
        max_point_id = self.points_indices.max().item() + 1
        valid_ray_count_per_point = torch.bincount(
            self.points_indices[ray_valid_mask],
            minlength=max_point_id
        )
        insufficient_obs_mask = valid_ray_count_per_point < config.BUNDLE_ADJUSTER_OPTIONS['min_num_view_per_track']
        points_with_insufficient_obs = torch.where(insufficient_obs_mask)[0].tolist()
        self.invalid_points = points_with_insufficient_obs


        print(f'Filtered {len(self.invalid_ray)} invalid ray and {len(self.invalid_points)} invalid points by reprojection error')
        return counter

    def _project_depth_to_3d(self, depth, intrinsics, distortion_coeffs, scale_h, scale_w, scale_factor=1.0):
        """Project depth maps into camera-frame 3D points.

        Inputs:
            depth: Tensor[N, H, W, 1], scaled depth.
            intrinsics: Tensor[N, 3, 3], original-pixel intrinsics.
            distortion_coeffs: Tensor[N, 1], simple radial k1.
            scale_h/scale_w: float original-to-network image scale factors.
            scale_factor: float extra depth multiplier.
        Output:
            Tensor[N, H, W, 3], camera-frame xyz points.
        """
        N, H, W, _ = depth.shape
        device = depth.device
        
        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float64),
            torch.arange(W, device=device, dtype=torch.float64),
            indexing='ij'
        )
        
        fx = intrinsics[:, 0, 0].view(N, 1, 1)/scale_w
        fy = intrinsics[:, 1, 1].view(N, 1, 1)/scale_h 
        cx = intrinsics[:, 0, 2].view(N, 1, 1)/scale_w 
        cy = intrinsics[:, 1, 2].view(N, 1, 1)/scale_h 
        
        x_norm = (x_grid - cx) / fx
        y_norm = (y_grid - cy) / fy
        
        r2 = x_norm ** 2 + y_norm ** 2
        k1 = distortion_coeffs[:, 0].view(N, 1, 1)

        
        distortion_factor = 1.0 + k1 * r2 
        
        x_norm_distorted = x_norm * distortion_factor
        y_norm_distorted = y_norm * distortion_factor
        
        x_cam = depth.squeeze(-1) * x_norm_distorted * scale_factor
        y_cam = depth.squeeze(-1) * y_norm_distorted * scale_factor
        z_cam = depth.squeeze(-1) * scale_factor
        
        return torch.stack([x_cam, y_cam, z_cam], dim=-1)
