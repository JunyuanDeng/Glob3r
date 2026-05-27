import torch
import argparse
import numpy as np
import cv2
import os
import networkx as nx
from scipy.spatial.transform import rotation
from torch._tensor import Tensor
from queue import Queue
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm

from pi3.utils.basic import load_images_as_tensor, write_ply, load_and_preprocess_images, load_and_preprocess_images_origin_size
from pi3.utils.geometry import depth_edge
from pi3.models.pi3post import Pi3
#from pi3.models.pi3x import Pi3X
from pi3.models.pi3x_training import Pi3X

from pi3.utils.device import to_cpu
from pi3.utils.geometry import homogenize_points
from pi3.utils.vggsfm_utils import generate_rank_by_dino
from dataset_vggt.util import closed_form_inverse_se3
from pi3.models.layers.matcher import sample_multiview, save_refined_matches, to_pixel_coordinates, sample_coords_weighted


from post_processing_utils.tree import BFS
from post_processing_utils.save_camera_traj import save_cameras_with_axes_to_ply_torch, save_tum_txt
from post_processing_utils.post_optimization import PostOptimization
from post_processing_utils.feature_extractor import extract_keypoints, initialize_feature_extractors

from LoopModels.LoopModel import LoopDetector
from loop_utils.config_utils import load_config
from loop_utils.connected_component import merge_indices, build_index_multi, get_sorted_adjacency, get_special_sorted_adjacency
from post_processing_utils.triangulate import triangulate_per_candidate


import networkx as nx
import heapq

def get_reordered_sequence_optimized(pairs, batch_size=50, overlap_ratio=0.1):
    """
    基于贪心链式生长算法的图片序列重排
    
    Args:
        pairs: list of tuples (idx_i, idx_j, score)
        batch_size: int
        overlap_ratio: float (0.0 to 1.0)
        
    Returns:
        batches: list of lists containing image indices
    """
    if not pairs:
        return []

    # 1. 构建无向加权图
    G = nx.Graph()
    for i, j, score in pairs:
        # 确保分数为正，避免负权问题
        if score > 0:
            G.add_edge(i, j, weight=score)
            
    if G.number_of_nodes() == 0:
        return []

    # 2. 提取连通分量，按规模降序排列
    # 注意：nx.connected_components 返回的是集合的迭代器
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    
    full_sequence = []
    
    # 3. 在每个分量内寻找最优线性路径 (Greedy Chain Building)
    for comp in components:
        subgraph = G.subgraph(comp).copy() # copy to avoid modifying original graph during iteration if needed
        
        if len(subgraph) == 1:
            full_sequence.append(list(subgraph.nodes())[0])
            continue
            
        # --- 核心算法：贪心链式生长 ---
        visited = set()
        chains = [] # 存储该分量内生成的所有子链（防止因断点产生多个碎片）
        
        # 获取所有边，按权重降序排列，优先处理高置信度的连接
        edges_sorted = sorted(subgraph.edges(data=True), key=lambda x: x[2]['weight'], reverse=True)
        
        for u, v, data in edges_sorted:
            if u in visited and v in visited:
                continue # 两端都已访问，跳过
            
            # 尝试将这条边加入现有的链，或者开启新链
            # 为了简化，我们采用一种更直观的“端点扩展法”
            pass 
        
        # 重新采用更稳健的“端点扩展法”而非直接遍历边
        # 这种方法更能保证线性连续性
        unvisited_nodes = set(subgraph.nodes())
        
        while unvisited_nodes:
            # 选择一个起始点：选择度数最大且未访问的节点，或者随机
            # 这里选择未访问节点中，拥有最大权重边的节点作为起点，有助于从强连接处开始
            start_node = None
            max_edge_weight = -1
            for node in unvisited_nodes:
                neighbors = subgraph.neighbors(node)
                for nbr in neighbors:
                    if nbr in unvisited_nodes: # 只看未访问的邻居
                        w = subgraph[node][nbr]['weight']
                        if w > max_edge_weight:
                            max_edge_weight = w
                            start_node = node
            
            if start_node is None:
                # 剩下的都是孤立点或已完全断开
                start_node = next(iter(unvisited_nodes))
                
            # 开始构建一条链
            current_chain = [start_node]
            visited.add(start_node)
            unvisited_nodes.remove(start_node)
            
            # 双向扩展：向左扩展和向右扩展
            # 为了方便，我们维护链的头和尾
            head = start_node
            tail = start_node
            
            # 标记当前链涉及的节点，用于快速查找邻居
            # 注意：在扩展过程中，我们只关心未访问的节点
            
            changed = True
            while changed:
                changed = False
                
                # 1. 尝试扩展 Tail
                tail_neighbors = [(nbr, subgraph[tail][nbr]['weight']) 
                                  for nbr in subgraph.neighbors(tail) 
                                  if nbr in unvisited_nodes]
                if tail_neighbors:
                    # 选择权重最大的邻居
                    best_nbr, best_w = max(tail_neighbors, key=lambda x: x[1])
                    current_chain.append(best_nbr)
                    visited.add(best_nbr)
                    unvisited_nodes.remove(best_nbr)
                    tail = best_nbr
                    changed = True
                    
                # 2. 尝试扩展 Head (插入到列表前端)
                head_neighbors = [(nbr, subgraph[head][nbr]['weight']) 
                                  for nbr in subgraph.neighbors(head) 
                                  if nbr in unvisited_nodes]
                if head_neighbors:
                    best_nbr, best_w = max(head_neighbors, key=lambda x: x[1])
                    current_chain.insert(0, best_nbr)
                    visited.add(best_nbr)
                    unvisited_nodes.remove(best_nbr)
                    head = best_nbr
                    changed = True
            
            chains.append(current_chain)
            
        # 将该分量内的所有链按某种逻辑拼接
        # 简单策略：直接按生成顺序拼接。
        # 高级策略：计算链与链之间的潜在相似度（如果原图中有跨链边），但这里假设分量内已通过贪心尽量连起来了。
        # 由于我们是按最大边启动的，通常主链会很长，剩下的可能是小的孤立分支。
        # 我们可以按链的长度降序排列，长的在前
        chains.sort(key=len, reverse=True)
        
        for chain in chains:
            full_sequence.extend(chain)

    # 4. 生成伪流式 Batches
    if not full_sequence:
        return []

    overlap = int(batch_size * overlap_ratio)
    step = batch_size - overlap
    if step <= 0:
        raise ValueError("Overlap is too large, step size must be positive.")

    batches = []
    # 使用滑动窗口
    for i in range(0, len(full_sequence), step):
        batch = full_sequence[i:i + batch_size]
        if len(batch) > 1: 
            batches.append(batch)
        elif len(batch) == 1 and i == 0:
             # 如果总共只有一张图，也保留
             batches.append(batch)
            
    return batches
    
    batches = get_reordered_sequence_optimized(loop_detector.loop_closures, batch_size=100, overlap_ratio=0.5)
    

def seed_all_random_engines(seed: int) -> None:
    import random
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

if __name__ == '__main__':
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Run inference with the Pi3 model.")
    
    parser.add_argument("--data_path", type=str, default='/mnt/bt/dengjunyuan/datasets/tanks_and_temples/image_set/Barn',
                        help="Path to the input image directory or a video file.")
    parser.add_argument("--save_path", type=str, default='/mnt/bt/dengjunyuan/experiments/pi3_roma/tnt/Barn',
                        help="Path to save the output .ply file.")
    parser.add_argument("--interval", type=int, default=-1,
                        help="Interval to sample image. Default: 1 for images dir, 10 for video")
    parser.add_argument("--window_size", type=int, default=20,
                        help="window_size")
    parser.add_argument("--num_points", type=int, default=512,
                        help="num_points per view")
    parser.add_argument("--anchor_imgs_per_window", type=int, default=2,
                        help="anchor_imgs_per_window")
    parser.add_argument("--ckpt", type=str, default="/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine/ckpts/best_model/pytorch_model.bin",
                        help="Path to the model checkpoint file. Default: None")
    parser.add_argument("--device", type=str, default='cuda',
                        help="Device to run inference on ('cuda' or 'cpu'). Default: 'cuda'")
    parser.add_argument(
        "--running_keyframe",
        action="store_true",
        help="enable running keyframe mode"
    )   
    parser.add_argument(
        "--save_tum_pose",
        action="store_true",
        help="save_tum_pose"
    )   
    parser.add_argument(
        "--save_dense",
        action="store_true",
        help="save_dense pts"
    )   

    
    parser.add_argument(
        "--coarse_loop",
        action="store_true",
        help="enable running keyframe mode"
    )    
    parser.add_argument("--depth_conf", type=float, default=0.1,
                        help="depth_conf")
    parser.add_argument("--tracking_conf", type=float, default=0.6,
                        help="tracking_conf")
    parser.add_argument("--min_overlap", type=float, default=0.25,
                        help="min_overlap")
    parser.add_argument("--loop_conf", type=float, default=0.6,
                        help="loop_conf")
    parser.add_argument("--start", type=int, default=0,
                        help="start")
    parser.add_argument("--end", type=int, default=100000,
                        help="end")
    parser.add_argument(
        "--plot_matching",
        action="store_true",
        help="enable running keyframe mode"
    ) 
    args = parser.parse_args()
    if args.interval < 0:
        args.interval = 10 if args.data_path.endswith('.mp4') else 1
    print(f'Sampling interval: {args.interval}')

    # 0. Set random seed
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # Set seed for reproducibility
    seed_all_random_engines(0)


    # 1. Prepare model
    print(f"Loading model...")
    device = torch.device(args.device)
    if args.ckpt is not None:
        # model = Pi3(
        #     train_conf=True,
        #     load_vggt=False,
        #     fine_matching=True,
        #     fine_matching_ckpt='ckpts/roma_model_refiners_part.pth',
        #     geo_prediction=True
        # ).to(device).eval()
        from safetensors.torch import load_file
        # weight = load_file("/mnt/bt/dengjunyuan/Programmes/Pi3/ckpts/model.safetensors")
        # missing_keys, unexpected_keys = model.load_state_dict(weight, strict=False)
        modelX = Pi3X(
            use_multimodal=False,
            geo_prediction=True,
            coarse_matching=True,
            fine_matching=True,
            fine_matching_ckpt='ckpts/roma_model_refiners_part.pth'
            ).to(device).eval()
        
        ## ==============================================================================================================
        ## load original model
        ## ==============================================================================================================
        
        missing_keys, unexpected_keys = modelX.load_state_dict(torch.load(args.ckpt), strict=False)
        # weight = load_file("/mnt/bt/dengjunyuan/Programmes/Pi3/ckpts/model.safetensors")
        # missing_keys, unexpected_keys = model.load_state_dict(weight, strict=False)
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")

        # if args.ckpt.endswith('.safetensors'):
        #     from safetensors.torch import load_file
        #     weight = load_file(args.ckpt)
        # else:
        #     weight = torch.load(args.ckpt, map_location=device, weights_only=False)
        
        # missing_keys, unexpected_keys = model.load_state_dict(weight, strict=False)
        # print(f"Missing keys: {missing_keys}")
        # print(f"Unexpected keys: {unexpected_keys}")

        ## =============================================================================================================
        ## load relative model
        ## =============================================================================================================
        # weight = torch.load("/mnt/bt/dengjunyuan/Programmes/Pi3/outputs/pi3_highres_relative_all_l1_5camloss_only_cam_point_version2/ckpts/best_model/pytorch_model.bin", map_location=device, weights_only=False)
        # missing_keys, unexpected_keys = model.load_state_dict(weight, strict=False)
        # print(f"Missing keys: {missing_keys}")
        # print(f"Unexpected keys: {unexpected_keys}")
    else:
        model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()
        # or download checkpoints from `https://huggingface.co/yyfz233/Pi3/resolve/main/model.safetensors`, and `--ckpt ckpts/model.safetensors`

    loop_config=load_config('configs/loop_config.yaml')
    loop_config['Loop']['SALAD']['similarity_threshold'] = args.loop_conf
    loop_config['Loop']['SALAD']['top_k'] = 20
    loop_detector = LoopDetector(
        image_dir=None,
        config=loop_config
    )

    loop_detector.load_model()
    # 2. Prepare input data
    # Load the images as VGGT (518 pixels max) and original size
    # the original size will be used for instantsfm refine
    imgs, image_path_list = (load_and_preprocess_images(args.data_path, interval=args.interval, load_range=[args.start, args.end],return_img_list=True))
    
    imgs = imgs.to(device)
    loop_detector.extract_descriptors_img(imgs)
    loop_detector.find_loop_closures_sfm()
    loop_results = get_special_sorted_adjacency(loop_detector.loop_closures)
    
    reorder = get_reordered_sequence_optimized(loop_detector.loop_closures, batch_size=len(imgs))[0]
    imgs = imgs[reorder]
    image_path_list = [image_path_list[i] for i in reorder]
    imgs_origin: Tensor = load_and_preprocess_images_origin_size(args.data_path, interval=args.interval, load_range=[args.start, args.end])
    imgs_origin = imgs_origin[reorder]
    N, _, h, w = imgs.shape
    h_origin, w_origin = imgs_origin.shape[-2:]
    # from torchvision.utils import save_image
    # for i in range(N):
    #     save_image(imgs[i], f"imgs/{i+1:06d}.jpg")
    # compute the scale between processing size and original size
    scale_w = w_origin/w
    scale_h = h_origin/h

    # set some tracking parameters
    tracking_conf_thres = args.tracking_conf
    keyframe_tracking_conf_thres = args.tracking_conf
    vis_thres: float = 0.05
    depth_conf_thres = args.depth_conf

    # we select `anchor_imgs_per_window` keyframe from a window with length `window_size`
    window_size = args.window_size
    anchor_imgs_per_window = args.anchor_imgs_per_window

    # selection of keyframes based on dinov2 class feature. Using FPS selection criterion
    # dino_v2_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    # dino_v2_model.eval()
    # dino_v2_model = dino_v2_model.to(device)
    # selected_idx = []
    # for i in range(np.ceil(N/window_size).astype(int)):
    #     selected_imgs = imgs[i*window_size:(i+1)*window_size]
    #     selected_idx_per_window = generate_rank_by_dino(
    #         selected_imgs,
    #         min(anchor_imgs_per_window, len(selected_imgs)),
    #         dino_v2_model=dino_v2_model
    #     )
    #     selected_idx_per_window.sort()
    #     # recover the idx into the original idx
    #     selected_idx_per_window = [i*window_size+j for j in selected_idx_per_window]
    #     selected_idx.extend(selected_idx_per_window)

    # loop_detector.extract_descriptors_img(imgs_origin[selected_idx])
    # loop_detector.find_loop_closures()
    # loop_results = get_special_sorted_adjacency(loop_detector.loop_closures)
    # selected_idx[-3] = 294
    
    # we input the model with number of image "processing_window" and for each window with "anchor_imgs_per_processing_window" keyframes
    # window_size != processing_window as we still want to evenly select keyframes
    processing_window = 2 * window_size
    anchor_imgs_per_processing_window = 2 * anchor_imgs_per_window


    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    matching_dict = {}
    local_points_list = []
    camera_relative_poses = []
    depth_conf_list = []
    intrinsic_normalized_list = []

    # 3. Run inference
    # we input "processing_window" images and "anchor_imgs_per_processing_window" keyframes
    # then we silde the window with "window_size" overlap
    keyframe_res = None
    keyframe_res_dict = {}
    ## first run for all keyframes
    running_keyframe = args.running_keyframe
    plot_matching = args.plot_matching
    # if running_keyframe:
    #     with torch.no_grad():
    #         with torch.amp.autocast('cuda', dtype=dtype):
    #             for loop_center, loop_list in tqdm(loop_results.items()):
    #                 keyframe_res_dict[loop_center] = (to_cpu(
    #                     modelX.inference(
    #                             imgs[selected_idx][loop_list][None],  # Add batch dimension
    #                             imgs[selected_idx][loop_list][None],  # Add batch dimension
    #                             tracking_idx=[0]
    #                         )
    #                 ))
        # import torch.nn.functional as F
        # from torchvision.utils import save_image
        # for loop_center, loop_list in (loop_results.items()):
        #     warped_coarse = F.grid_sample(
        #         imgs[selected_idx][loop_list],                      # [N,3,Hb,Wb]
        #         keyframe_res_dict[loop_center]['coarse_matching_AB']['warp_AB'][0].cuda(),                        # [N,Ha,Wa,2]  (normalized)
        #         mode="bilinear",
        #         padding_mode="zeros",        # 越界填0；也可以 "border"
        #         align_corners=False
        #     )
        #     warped_invalid_coarse = keyframe_res['coarse_matching_AB']['confidence_AB'][track_idx, ..., 0].sigmoid() < keyframe_tracking_conf_thres
        #     warped_coarse[warped_invalid_coarse.unsqueeze(1).repeat(1, 3, 1, 1)] = 0
        #     save_image(warped_coarse, f"keyframe_warp/warped_coarse_{track_idx}.png")
        #     warped = F.grid_sample(
        #         imgs[selected_idx][other_indices],                      # [N,3,Hb,Wb]
        #         keyframe_res['finer_matching_AB']['warp_AB'][track_idx][other_indices].cuda(),                      # [N,Ha,Wa,2]  (normalized)
        #         mode="bilinear",
        #         padding_mode="zeros",        # 越界填0；也可以 "border"
        #         align_corners=False
        #     )
        #     thres = 0.7
        #     warped_invalid = keyframe_res['finer_matching_AB']['confidence_AB'][track_idx, other_indices, ..., 0].sigmoid() < keyframe_tracking_conf_thres
        #     warped[warped_invalid.unsqueeze(1).repeat(1, 3, 1, 1)] = 0
        #     save_image(torch.cat([imgs[selected_idx][track_idx:track_idx+1], warped]), f"keyframe_warp/warped_{track_idx}.png")




    keyframe_dynamic = []
    for window_i in tqdm(range(np.ceil(N/window_size).astype(int)-1)):
        # the start and end images idx of the window
        # anchor_imgs_idx is the idx of the keyframes in the whole sequence
        # input_query_point is the keypoints of the keyframes
        # tracking_idx is the idx of the keyframes in the window
        imgs_idx_start, imgs_idx_end = window_i*window_size, min(window_i*window_size+processing_window, N)
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                torch.cuda.empty_cache()
                # res = to_cpu(
                #     model.inference(
                #             imgs[imgs_idx_start:imgs_idx_end][None],  # Add batch dimension
                #             imgs[imgs_idx_start:imgs_idx_end][None],  # Add batch dimension
                #             tracking_idx=tracking_idx
                #         )
                #     )
                
                resX = to_cpu(
                    modelX.inference(
                        imgs[imgs_idx_start:imgs_idx_end][None],
                        imgs[imgs_idx_start:imgs_idx_end][None],
                        tracking_idx=None,
                        prev_selected_idx=[i-window_size for i in resX['tracking_idx'] if i >= window_size] if window_i != 0 else [],
                        min_overlap=args.min_overlap,
                        window_size=args.window_size,
                        )
                    )
                keyframe_dynamic.append([i+imgs_idx_start for i in resX['tracking_idx']])
                local_points_list.append(resX["local_points"])
                camera_relative_poses.append(resX["camera_relative_poses"])
                depth_conf_list.append(resX["conf"])
                intrinsic_normalized_list.append(resX["intrinsic_normalized"])

                # we store the tracking result on a dict
                for img_num, center_image_idx in enumerate(keyframe_dynamic[-1]):
                    if center_image_idx not in matching_dict:
                        matching_dict[center_image_idx] = {
                            "warp": resX['finer_matching_AB']['warp_AB'][img_num:img_num+1],
                            "conf": resX['finer_matching_AB']['confidence_AB'][img_num:img_num+1, ..., 0].sigmoid(),
                            "window_index": window_i,
                        }
                    # if there is already a keyframe in the dict, we compare the confidence of the new keyframe with the existing one
                    # we processing the overlapping region and replace the existing one if the new one has higher confidence
                    else:
                        # we concatenate the new results (non-overlaping frames) with the existing ones
                        # for example, we set 40 as windows length, with 20 overlaping.
                        # when there are 2 windows processed, we compare the last 20 frames of the existing results with
                        # first 20 frames of the new results. and then we concatenate the last 20 frame of the new results
                        # forming 60 frames.
                        matching_dict[center_image_idx]['warp'] = torch.cat([
                            matching_dict[center_image_idx]['warp'], 
                            resX['finer_matching_AB']['warp_AB'][img_num:img_num+1][:, window_size:]
                        ], dim=1)
                        matching_dict[center_image_idx]['conf'] = torch.cat([
                            matching_dict[center_image_idx]['conf'], 
                            resX['finer_matching_AB']['confidence_AB'][img_num:img_num+1, window_size:, ..., 0].sigmoid()
                        ], dim=1)
                        

    # scale_between_window = []
    # for wind_idx in range(len(depth_conf_list)-1):
    #     depth_conf_overlap = torch.logical_and(
    #         depth_conf_list[wind_idx][0, window_size:window_size*2].expand(-1, -1, -1, 3).sigmoid()>(depth_conf_thres*2),
    #         depth_conf_list[wind_idx+1][0, :window_size].expand(-1, -1, -1, 3).sigmoid()>(depth_conf_thres*2)
    #         )
    #     scale_between_window.append(
    #         (local_points_list[wind_idx][0, window_size:window_size*2][depth_conf_overlap] / 
    #         (local_points_list[wind_idx+1][0, :window_size])[depth_conf_overlap]).median().item()
    #     )
    # cumulative_scales = np.cumprod(scale_between_window)
    # all_scales = np.concatenate(([1.0], cumulative_scales))

    # average camera intrinsic
    result_intrinsic = torch.zeros((N, 3, 3), dtype=intrinsic_normalized_list[0].dtype, device=intrinsic_normalized_list[0].device)
    count_intrinsic  = torch.zeros(N, dtype=torch.int32, device=intrinsic_normalized_list[0].device)
    for intrinsic_window_index, intrinsic_normalized in enumerate(intrinsic_normalized_list):
        result_intrinsic[intrinsic_window_index * window_size: intrinsic_window_index * window_size+processing_window] += intrinsic_normalized.squeeze()
        count_intrinsic[intrinsic_window_index * window_size: intrinsic_window_index * window_size+processing_window] += 1
    result_intrinsic /= count_intrinsic.unsqueeze(-1).unsqueeze(-1)

    single_intrinsic = True
    result_intrinsic = result_intrinsic.mean(dim=0).expand_as(result_intrinsic)

    # import pycolmap
    # from instantsfm.utils.database import COLMAPDatabase
    # db_path = "database.db"
    # if os.path.exists(db_path):
    #     os.remove(db_path)
    # db = COLMAPDatabase.connect(db_path)
    # db.create_tables()
    # colmap_camera_list = []
    # for cam_intrinsic in result_intrinsic:
    #     colmap_camera_list.append(db.add_camera(
    #         model=2,    # 模型名，pycolmap 会自动映射到正确的 model_id
    #         width=w,
    #         height=h,
    #         params=[(1.2 * w +1.2 * h)/2, w/2, h/2, 0],
    #         prior_focal_length=True   # 对应 prior_focal_length=1
    #     ))
    # colmap_image_list = []
    # for i in range(N):
    #     colmap_image_list.append(db.add_image(f"{int(i+1):06d}.jpg", colmap_camera_list[i]))

    matches_dict = {}
    colmap_keypoints_list = [[] for i in range(N)]
    # we will use G to find MaximumSpanningTree for initial guess of poses
    G = nx.Graph()
    # keyframes_connection_dict: we have two keyframes, i and j, we first connect them with an edge (trackings from i to j)
    # if after we find more tracks from j to i, we record this edge keyframes_connection_dict[(i, j)] = (j, i)
    # we will use this dict when we do initial guess for rotation averaging
    keyframes_connection_dict = {}
    # scale_per_center_image_dict record the scale of each image after similarity averaging.
    scale_per_center_image_dict = {}

    keyframe_scale_per_center_image_dict = {}

    # TODO: using multi-threading to process each keyframe and its related images
    # center_img: idx of each keyframe
    # keypoint_extractor='aliked+sp+sift'
    # keypoint_extractors = initialize_feature_extractors(
    #     num_track, extractor_method=keypoint_extractor, device=device
    # )
    # query_points = [
    #     extract_keypoints(
    #             imgs_origin[anchor_idx].to(device),
    #             keypoint_extractors, round_keypoints=False
    #         )/torch.tensor([scale_w, scale_h], device=device)[None, None]
    #         for anchor_idx in selected_idx
    #     ]
    selected_idx = []
    for i in keyframe_dynamic:
        selected_idx+=i 
    selected_idx = sorted(list(set(selected_idx)))
    print("length of selected idx: ", len(selected_idx))
    loop_detector.extract_descriptors_img(imgs_origin[selected_idx])
    loop_detector.find_loop_closures()
    loop_results = get_special_sorted_adjacency(loop_detector.loop_closures)
    if running_keyframe:
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                for loop_center, loop_list in tqdm(loop_results.items()):
                    keyframe_res_dict[loop_center] = (to_cpu(
                        modelX.inference(
                                imgs[selected_idx][loop_list][None],  # Add batch dimension
                                imgs[selected_idx][loop_list][None],  # Add batch dimension
                                tracking_idx=[0]
                            )
                    ))
    # for keyframe_list in (keyframe_dynamic):
    f = open(os.path.join(args.save_path, "pairs.txt"), "w", encoding="utf-8")
    for center_img in selected_idx:
        window_index = matching_dict[center_img]['window_index']
        idx_in_list = selected_idx.index(center_img)
        #window_index = max(0, (center_img-window_size)//window_size)
        center_img_window_index = center_img - window_index*window_size

        # find the query points of the center image
        depth_conf_center_img = torch.sigmoid(depth_conf_list[window_index][0, center_img_window_index, ..., 0]) > depth_conf_thres
        center_image_query = sample_coords_weighted(depth_conf_center_img, args.num_points)
        # center_image_query = query_points[idx_in_list][0].cpu()
        center_image_query_y = torch.clip(center_image_query.round()[:, 1], min=0, max=h-1).long()
        center_image_query_x = torch.clip(center_image_query.round()[:, 0], min=0, max=w-1).long()
        center_image_points = local_points_list[window_index][0, center_img_window_index,center_image_query_y, center_image_query_x]
        # plot keyframe matching
        if running_keyframe and plot_matching:
            if idx_in_list in loop_results:
                loop_corres_list = loop_results[idx_in_list]
                idx_in_loop_list = loop_corres_list.index(idx_in_list)
                assert idx_in_loop_list == 0
                keyframe_coords = (keyframe_res_dict[idx_in_list]['finer_matching_AB']['warp_AB'][idx_in_loop_list]+1)/2*torch.tensor([w-1, h-1])[None, None, None]
                keyframe_coords = keyframe_coords[:, center_image_query_y, center_image_query_x]
                keyframe_conf = keyframe_res_dict[idx_in_list]['finer_matching_AB']['confidence_AB'][idx_in_loop_list][:, center_image_query_y, center_image_query_x].sigmoid()
                import os
                os.makedirs(f"{args.save_path}/matches/matches_keyframe", exist_ok=True)
                for key_frame_idx in range(1, len(loop_corres_list)):

                    kp1 = []
                    kp2 = []
                    valid_point=0
                    for idx, (x, y) in enumerate(keyframe_coords[key_frame_idx]):
                        if x >=0 and y >= 0 and keyframe_conf[key_frame_idx, idx, 0]>keyframe_tracking_conf_thres:
                            # print(matching_dict[center_img]['vis'][0, frame_related][tracking_mask][sorted_indices][idx], conf[0, frame_related][tracking_mask][sorted_indices][idx])
                            kp1.append(cv2.KeyPoint(float(center_image_query[idx][0])*scale_w, float(center_image_query[idx][1] * scale_h), 0.5))
                            kp2.append(cv2.KeyPoint(float(x)*scale_w, float(y)* scale_h, 0.5))
                            valid_point+=1
                    if valid_point == 0:
                        # print(f"no refined match for  pair {idx_in_list} <-> {key_frame_idx}")
                        continue
                    matches = [cv2.DMatch(i, i, 0) for i in range(valid_point)]

                    output_img = cv2.drawMatches(
                        (imgs_origin[selected_idx][loop_corres_list[idx_in_loop_list]].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp1,
                        (imgs_origin[selected_idx][loop_corres_list[key_frame_idx]].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp2,
                        matches,
                        None,  # 输出图像（设为 None 自动创建）
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS  # 不画未匹配的点
                    )
                    cv2.imwrite(f"{args.save_path}/matches/matches_keyframe/{idx_in_list}_{loop_corres_list[key_frame_idx]}.jpg", output_img)
                    f.write(f"{image_path_list[selected_idx[loop_corres_list[idx_in_loop_list]]].split('/')[-1]} {image_path_list[selected_idx[loop_corres_list[key_frame_idx]]].split('/')[-1]}\n")

            # gather the tracking results from center_img to all related images
        coords = (matching_dict[center_img]['warp']+1)/2*torch.tensor([w-1, h-1])[None, None, None]
        coords = coords[:, :, center_image_query_y, center_image_query_x]
        conf = matching_dict[center_img]['conf'][:, :, center_image_query_y, center_image_query_x]
        # we will filter tracking results by depth confidence (avoid area like sky)
        depth_conf_center_img_mask = depth_conf_center_img[center_image_query_y,  center_image_query_x]
    
        ## colmap
        center_img_stored_points_number = 0
        for center_img_keypoint_list in colmap_keypoints_list[center_img]:
            center_img_stored_points_number += len(center_img_keypoint_list)
        colmap_keypoints_list[center_img].append(center_image_query)
        #db.add_keypoints(colmap_image_list[center_img], matching_dict[center_img]['coords'][0, center_img_window_index].numpy())
        # colmap    

        depth_scale = {}
        pose_scale = {}
        center_img_relative_pose = {}
        depth_related_dict = {}
        depth_conf_dict = {}
        tracking_dict = {}
        tracking_conf_dict = {}
        tracking_vis_dict = {}

        # averaging for specific anchor images
        for frame_related in range(coords.shape[1]):
            frame_related_world_idx = window_size*window_index+frame_related
            # encouter the center image, just store all the information
            if frame_related == center_img_window_index:
                depth_scale[frame_related_world_idx] = 1
                pose_scale[frame_related_world_idx] = 1
                center_img_relative_pose[frame_related_world_idx] = camera_relative_poses[window_index][0, center_img_window_index, frame_related]
                depth_related_dict[frame_related_world_idx] = local_points_list[window_index][0, frame_related]
                depth_conf_dict[frame_related_world_idx] = depth_conf_list[window_index][0, frame_related]
                tracking_dict[frame_related_world_idx] = center_image_query
                tracking_conf_dict[frame_related_world_idx] = conf[0, frame_related]
                tracking_vis_dict[frame_related_world_idx] = conf[0, frame_related]
                continue
            # if frame_related < processing_window meaning we can use current processing window to query the depth and pose
            if frame_related < processing_window:
                frame_related_depth = local_points_list[window_index][0, frame_related]#  * all_scales[window_index]
                depth_conf = depth_conf_list[window_index][0, frame_related]
                frame_related_pose = camera_relative_poses[window_index][0, center_img_window_index, frame_related].clone()
                # frame_related_pose[:3, 3] *= all_scales[window_index]
            # if frame_related >= processing_window meaning we need to query the depth and pose from next processing window
            else:
                frame_related_depth = local_points_list[window_index+1][0, frame_related-window_size]# * all_scales[window_index+1]
                depth_conf = depth_conf_list[window_index+1][0, frame_related-window_size]
                frame_related_pose = camera_relative_poses[window_index+1][0, center_img_window_index-window_size, frame_related-window_size].clone()
                # frame_related_pose[:3, 3] *= all_scales[window_index+1]
            
            # get the tracking results for this frame_related image
            tracks_y = torch.clip(coords[0, frame_related].round()[:, 1], min=0, max=h-1).long()
            tracks_x = torch.clip(coords[0, frame_related].round()[:, 0], min=0, max=w-1).long()

            # filter tracking results with low confidence
            tracking_mask = conf[0, frame_related] > tracking_conf_thres
            depth_mask = torch.sigmoid(depth_conf[tracks_y, tracks_x, 0]) > depth_conf_thres
            tracking_mask = tracking_mask & depth_mask & depth_conf_center_img_mask

            # if there is no enough tracking results, we will skip this frame_related image
            if sum(tracking_mask) < 3:
                depth_scale[frame_related_world_idx] = None
                pose_scale[frame_related_world_idx] = None
                center_img_relative_pose[frame_related_world_idx] = None
                depth_related_dict[frame_related_world_idx] = None
                depth_conf_dict[frame_related_world_idx] = depth_conf
                tracking_dict[frame_related_world_idx] = None
                tracking_conf_dict[frame_related_world_idx] = None
                tracking_vis_dict[frame_related_world_idx] = None
                continue

            
            # add edge to the graph if there is enough tracking results
            # there may has multiple edges between two nodes, especially between two keyframes
            # we will keep the edge with the largest vaild tracking results
            if G.has_edge(center_img, frame_related_world_idx):
                if G[center_img][frame_related_world_idx]['weight'] < sum(tracking_mask):
                    keyframes_connection_dict[(frame_related_world_idx, center_img)] = (center_img, frame_related_world_idx)
                    G.add_edge(center_img, frame_related_world_idx, weight=sum(tracking_mask))
            else:
                G.add_edge(center_img, frame_related_world_idx, weight=sum(tracking_mask))

            # we first use the most confident tracking result to compute the depth scale
            sorted_values, sorted_indices = torch.sort(conf[0, frame_related][tracking_mask], descending=True)
            center_image_valid = center_image_points[tracking_mask][sorted_indices]
            frame_related_depth_valid = frame_related_depth[tracks_y, tracks_x][tracking_mask][sorted_indices]

            # use lsq to solve the depth scale
            # R @ (s_p * points) + s_t * t = center_points
            # Rp = torch.einsum("ij, kj -> ki", frame_related_pose[:3, :3], frame_related_depth_valid)
            # A_list = []
            # b_list = []
            # for j in range(min(50, sum(tracking_mask))):
            #     for k in range(3):
            #         A_list.append(torch.tensor([Rp[j, k], frame_related_pose[:3, 3][k]] )  )
            #         b_list.append(center_image_valid[j, k] )
            # A = torch.stack(A_list)
            # b = torch.tensor(b_list, dtype=torch.float32).unsqueeze(-1)
            # solution = torch.linalg.lstsq(A, b)
            # x = solution.solution
            # if x[0] <=0 or x[1] <=0:
            #     x = torch.tensor([1.0, 1.0,])

            # record the results.
            depth_scale[frame_related_world_idx] = 1.0
            pose_scale[frame_related_world_idx] = 1.0
            center_img_relative_pose[frame_related_world_idx] = frame_related_pose
            depth_related_dict[frame_related_world_idx] = frame_related_depth
            depth_conf_dict[frame_related_world_idx] = depth_conf
            tracking_dict[frame_related_world_idx] = coords[0, frame_related]
            tracking_conf_dict[frame_related_world_idx] = conf[0, frame_related]
            tracking_vis_dict[frame_related_world_idx] = conf[0, frame_related]


            '''
            Visualize the matches (refined matches and coarse matches seperately)
            '''
            if plot_matching:
                import os
                os.makedirs(f"{args.save_path}/matches/matches_{center_img}", exist_ok=True)
                kp1 = []
                kp2 = []
                valid_point=0
                for idx, (x, y) in enumerate(coords[0][frame_related][tracking_mask][sorted_indices]):
                    if x >=0 and y >= 0 and conf[0, frame_related][tracking_mask][sorted_indices][idx]>tracking_conf_thres:
                        # print(matching_dict[center_img]['vis'][0, frame_related][tracking_mask][sorted_indices][idx], conf[0, frame_related][tracking_mask][sorted_indices][idx])
                        kp1.append(cv2.KeyPoint(float(center_image_query[tracking_mask][sorted_indices][idx][0])*scale_w, float(center_image_query[tracking_mask][sorted_indices][idx][1] * scale_h), 0.5))
                        kp2.append(cv2.KeyPoint(float(x)*scale_w, float(y)* scale_h, 0.5))
                        valid_point+=1
                if valid_point == 0:
                    print(f"no refined match for  pair {center_img} <-> {window_size*window_index+frame_related}")
                    continue
                matches = [cv2.DMatch(i, i, 0) for i in range(valid_point)]

                output_img = cv2.drawMatches(
                    (imgs_origin[center_img].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp1,
                    (imgs_origin[window_size*window_index+frame_related].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp2,
                    matches,
                    None,  # 输出图像（设为 None 自动创建）
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS  # 不画未匹配的点
                )
                cv2.imwrite(f"{args.save_path}/matches/matches_{center_img}/{center_img}_fine_matches_{window_size*window_index+frame_related}.jpg", output_img)
                f.write(f"{image_path_list[center_img].split('/')[-1]} {image_path_list[window_size*window_index+frame_related].split('/')[-1]}\n")
            # os.makedirs(f"matches_{center_img}_coarse", exist_ok=True)
            # kp1 = []
            # kp2 = []
            # valid_point=0
            # coords = matching_dict[center_img]['coords_coarse']
            # for idx, (x, y) in enumerate(coords[0][frame_related][tracking_mask][sorted_indices]):
            #     if x >=0 and y >= 0 and conf[0, frame_related][tracking_mask][sorted_indices][idx]>tracking_conf_thres:
            #         # print(matching_dict[center_img]['vis'][0, frame_related][tracking_mask][sorted_indices][idx], conf[0, frame_related][tracking_mask][sorted_indices][idx])
            #         kp1.append(cv2.KeyPoint(float(center_image_query[tracking_mask][sorted_indices][idx][0])*scale_w, float(center_image_query[tracking_mask][sorted_indices][idx][1])* scale_h, 0.5))
            #         kp2.append(cv2.KeyPoint(float(x)*scale_w, float(y)* scale_h, 0.5))
            #         valid_point+=1
            # if valid_point == 0:
            #     print(f"no coarse match for  pair {center_img} <-> {window_size*window_index+frame_related}")
            #     continue
            # matches = [cv2.DMatch(i, i, 0) for i in range(valid_point)]

            # output_img = cv2.drawMatches(
            #     (imgs_origin[center_img].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp1,
            #     (imgs_origin[window_size*window_index+frame_related].permute(1, 2, 0)*255).to(torch.uint8).cpu().numpy()[..., ::-1], kp2,
            #     matches,
            #     None,  # 输出图像（设为 None 自动创建）
            #     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS  # 不画未匹配的点
            # )
            # cv2.imwrite(f"matches_{center_img}_coarse/{center_img}_matches_{window_size*window_index+frame_related}.jpg", output_img)
            ### colmap
            # related_img_stored_points_number = 0
            # for related_img_keypoint_list in colmap_keypoints_list[frame_related_world_idx]:
            #     related_img_stored_points_number += len(related_img_keypoint_list)
            # colmap_keypoints_list[frame_related_world_idx].append(coords[0, frame_related])
            # valid_idx = torch.arange(coords[0, frame_related].shape[0])[tracking_mask]
            # matches = torch.stack([
            #     valid_idx+center_img_stored_points_number,
            #     valid_idx+related_img_stored_points_number
            # ], dim=1).numpy()
            # min_idx = min(colmap_image_list[center_img], colmap_image_list[frame_related_world_idx])
            # max_idx = max(colmap_image_list[center_img], colmap_image_list[frame_related_world_idx])
            # if colmap_image_list[center_img] > colmap_image_list[frame_related_world_idx]:
            #     matches = matches[:, ::-1]
            # if ((min_idx, max_idx)) not in matches_dict:
            #     matches_dict[(min_idx, max_idx)] = [matches]
            # else:
            #     matches_dict[(min_idx, max_idx)].append(matches)

            ### colmap
        scale_per_center_image_dict[center_img] = {
            "depth_scale": depth_scale,
            "pose_scale": pose_scale,
            "relative_pose": center_img_relative_pose,
            "depth_related": depth_related_dict,
            "depth_conf": depth_conf_dict,
            "tracking": tracking_dict,
            "tracking_conf": tracking_conf_dict,
            "tracking_vis": tracking_vis_dict,
            
        }

        '''
        save the pointcloud around the center image
        '''
        # debug_points_list = []
        # imgs_list = []
        # masks_list = []
        # for key, value in (depth_scale).items():
        #     if value is None:
        #         continue
        #     imgs_list.append(imgs[key])
        #     scale_points = depth_related_dict[key].clone()
        #     camera_poses_scaled = center_img_relative_pose[key].clone()

        #     scale_points *= depth_scale[key]
            
        #     camera_poses_scaled[:3, 3] *= pose_scale[key]
        #     debug_points_list.append(torch.einsum('ij, hwj -> hwi', camera_poses_scaled, homogenize_points(scale_points))[..., :3])
        #     masks_list.append(torch.sigmoid(depth_conf_dict[key][..., 0]) > depth_conf_thres)
        # masks = torch.stack(masks_list)
        # non_edge = ~depth_edge(torch.stack(debug_points_list)[..., 2], rtol=0.03)
        # masks = masks & non_edge
        # masks = masks[..., None].repeat(1, 1, 1, 3)
        # write_ply(torch.stack(debug_points_list).cpu()[masks], torch.stack(imgs_list).permute(0, 2, 3, 1)[masks], f"pts_{center_img}.ply", downsample_ratio=20/len(imgs))
    # for view_idx, keypoints_single_view in enumerate(colmap_keypoints_list):
    #     db.add_keypoints(colmap_image_list[view_idx], torch.cat(keypoints_single_view).numpy())
    # for match_idx, matches_single_pair in matches_dict.items():
    #     db.add_matches(match_idx[0], match_idx[1], np.concatenate(matches_single_pair))
    #     db.add_two_view_geometry(
    #         match_idx[0],
    #         match_idx[1],
    #         np.concatenate(matches_single_pair)
    #     )
    # db.commit()

    # perform global similarty averaging
    # A_list = []
    # b_list = []
    # for start_idx, center_img in enumerate(selected_idx):
    #     for corres_center_img in selected_idx[start_idx+1:]:
    #         if corres_center_img in scale_per_center_image_dict[center_img]['pose_scale'] and \
    #             scale_per_center_image_dict[center_img]['pose_scale'][corres_center_img] != None and \
    #             center_img in scale_per_center_image_dict[corres_center_img]['pose_scale'] and \
    #             scale_per_center_image_dict[corres_center_img]['pose_scale'][center_img] != None:
    #             # print(center_img, corres_center_img)
    #             S_ij = abs(scale_per_center_image_dict[corres_center_img]['pose_scale'][center_img] / scale_per_center_image_dict[center_img]['pose_scale'][corres_center_img])
    #             i_index = selected_idx.index(center_img)
    #             j_index = selected_idx.index(corres_center_img)
    #             a_ = torch.zeros(len(selected_idx), dtype=torch.float32)
    #             a_[i_index] = 1
    #             a_[j_index] = -1
    #             A_list.append(a_)
    #             b_list.append(np.log(S_ij))
    # A = torch.stack(A_list)
    # b = torch.tensor(b_list, dtype=torch.float32).unsqueeze(-1)
    # solution = torch.linalg.lstsq(A, b)
    # x = solution.solution
    f.close()
    exit()
    final_scale = {}

    # for i in range(len(x)):
    #     final_scale[selected_idx[i]] = torch.exp(x[i]).item()
    for i in range(len(selected_idx)):
        final_scale[selected_idx[i]] = 1.0

    # perform rotation averaging and global position and bundle adjustment
    del modelX, resX, loop_detector
    torch.cuda.empty_cache()
    os.makedirs(args.save_path, exist_ok=True)
    rotation_estimator = PostOptimization(scale_per_center_image_dict)

    rotation_estimator.EstimateRotations(
        G,
        N,
        selected_idx,
        local_points_list,
        depth_conf_list,
        final_scale,
        scale_per_center_image_dict,
        keyframes_connection_dict,
        loop_results,
        args.save_path,
    )
    ori_order = [reorder.index(i) for i in range(len(reorder))]
    pass
    from post_processing_utils.save_camera_traj import save_kitti_poses
    save_kitti_poses(rotation_estimator.w2c_pose[ori_order], os.path.join(args.save_path, "poses_init.txt"), w2c=True)
    del depth_conf_list, local_points_list, final_scale, scale_per_center_image_dict
    torch.cuda.empty_cache()
    if args.coarse_loop:
        rotation_estimator.coarse_loop(
            matching_dict,
            tracking_conf_thres, vis_thres, depth_conf_thres,
            keyframe_res_dict,
            loop_results,
            selected_idx,
            window_size
        )
        torch.cuda.empty_cache()

    rotation_estimator.global_positioning(
        matching_dict,
        scale_w, scale_h,
        tracking_conf_thres, vis_thres, depth_conf_thres,
        window_size,
        result_intrinsic,
        keyframe_res_dict,
        loop_results,
        selected_idx,
        imgs,
        args.save_path,
        skip_gp=False,
    )  
    ori_order = [reorder.index(i) for i in range(len(reorder))]
    pass
    from post_processing_utils.save_camera_traj import save_kitti_poses
    save_kitti_poses(rotation_estimator.extrinsic_estimated[ori_order], os.path.join(args.save_path, "poses_gp.txt"), w2c=True)
    del keyframe_res_dict
    torch.cuda.empty_cache()
    rotation_estimator.BA_iteration(
        args.save_path,
        save_dense=args.save_dense,
        imgs = imgs,
        shared_intrinsics=single_intrinsic

    )
    ori_order = [reorder.index(i) for i in range(len(reorder))]
    pass
    from post_processing_utils.save_camera_traj import save_kitti_poses
    save_kitti_poses(rotation_estimator.extrinsic_estimated[ori_order], os.path.join(args.save_path, "poses_final.txt"), w2c=True)
    np.savetxt(os.path.join(args.save_path, "intrinsics.txt"), rotation_estimator.intrinsics.reshape(-1, 9).numpy()[ori_order])
    np.savetxt(os.path.join(args.save_path, "distortions.txt"), rotation_estimator.distorction_coeffs.numpy()[ori_order])
    if args.save_tum_pose:
        timestamp = [float(os.path.splitext(os.path.basename(i))[0]) for i in image_path_list]
        save_tum_txt(
            rotation_estimator.extrinsic_estimated, 
            timestamp, 
            os.path.join(args.save_path, "poses_final_tum.txt"),
            invert_pose=True)
