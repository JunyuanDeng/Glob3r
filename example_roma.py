import argparse
import os
import random

import cv2
import networkx as nx
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from LoopModels.LoopModel import LoopDetector
from loop_utils.config_utils import load_config
from loop_utils.connected_component import get_special_sorted_adjacency
from pi3.models.layers.matcher import sample_coords_weighted
from pi3.models.pi3x_training import Pi3X
from pi3.utils.basic import load_and_preprocess_images, load_and_preprocess_images_origin_size
from pi3.utils.device import to_cpu
from pi3.utils.vggsfm_utils import generate_rank_by_dino
from post_processing_utils.post_optimization import PostOptimization
from post_processing_utils.save_camera_traj import save_tum_txt


def seed_all_random_engines(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Inputs:
        seed: int random seed.
    Outputs:
        None.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for fixed or dynamic keyframe reconstruction.

    Inputs:
        None.
    Outputs:
        argparse.ArgumentParser with model, data, matching, and output options.
    """
    parser = argparse.ArgumentParser(description="Run inference with the Pi3 model.")
    parser.add_argument("--keyframe_mode", choices=["fixed", "dynamic"], default="fixed")
    parser.add_argument("--data_path", type=str, default="/mnt/bt/dengjunyuan/datasets/tanks_and_temples/image_set/Barn")
    parser.add_argument("--save_path", type=str, default="/mnt/bt/dengjunyuan/experiments/pi3_roma/tnt/Barn")
    parser.add_argument("--interval", type=int, default=-1)
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--num_points", type=int, default=512)
    parser.add_argument("--anchor_imgs_per_window", type=int, default=2)
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/mnt/bt/dengjunyuan/Programmes/Pi3X/outputs/pi3x_matching_refine/ckpts/best_model/pytorch_model.bin",
    )
    parser.add_argument("--fine_matching_ckpt", type=str, default="ckpts/roma_model_refiners_part.pth")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--depth_conf", type=float, default=0.1)
    parser.add_argument("--tracking_conf", type=float, default=None)
    parser.add_argument("--pgo_noise", type=float, default=0.1)
    parser.add_argument("--min_overlap", type=float, default=0.25)
    parser.add_argument("--loop_conf", type=float, default=0.6)
    parser.add_argument("--loop_gp_weight", type=float, default=1.0)
    parser.add_argument("--loop_ba_weight", type=float, default=1.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=100000)
    parser.add_argument("--running_keyframe", action="store_true")
    parser.add_argument("--save_tum_pose", action="store_true")
    parser.add_argument("--save_dense", action="store_true")
    parser.add_argument("--coarse_loop", action="store_true")
    parser.add_argument("--plot_matching", action="store_true")
    return parser


def configure_runtime(args: argparse.Namespace) -> None:
    """Finalize runtime options and deterministic settings.

    Inputs:
        args: argparse.Namespace. Mutates args.interval when it is negative.
    Outputs:
        None.
    """
    if args.interval < 0:
        args.interval = 10 if args.data_path.endswith(".mp4") else 1
    if args.tracking_conf is None:
        args.tracking_conf = 0.7 if args.keyframe_mode == "fixed" else 0.6
    print(f"Sampling interval: {args.interval}")
    print(f"Keyframe mode: {args.keyframe_mode}")

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    seed_all_random_engines(0)


def load_model(args: argparse.Namespace, device: torch.device) -> Pi3X:
    """Load Pi3X and checkpoint weights.

    Inputs:
        args: argparse.Namespace with args.ckpt.
        device: torch.device, usually cuda.
    Outputs:
        Pi3X in eval mode on device.
    """
    print("Loading model...")
    model = Pi3X(
        use_multimodal=False,
        geo_prediction=True,
        coarse_matching=True,
        fine_matching=True,
    ).to(device).eval()
    missing_keys, unexpected_keys = model.load_state_dict(torch.load(args.ckpt), strict=False)
    print(f"Missing keys: {missing_keys}")
    print(f"Unexpected keys: {unexpected_keys}")
    return model


def load_loop_detector(loop_conf: float) -> LoopDetector:
    """Load the loop detector with the requested similarity threshold.

    Inputs:
        loop_conf: float threshold for loop candidate retrieval.
    Outputs:
        LoopDetector with descriptors model loaded.
    """
    loop_config = load_config("configs/loop_config.yaml")
    loop_config["Loop"]["SALAD"]["similarity_threshold"] = loop_conf
    loop_detector = LoopDetector(image_dir=None, config=loop_config)
    loop_detector.load_model()
    return loop_detector


def load_inputs(args: argparse.Namespace, device: torch.device):
    """Load resized network images and original-size images.

    Inputs:
        args: argparse.Namespace with data_path, interval, start, end.
        device: torch.device for network images.
    Outputs:
        imgs: Tensor[N, 3, H, W] on device, resized/preprocessed.
        imgs_origin: Tensor[N, 3, H0, W0] on CPU, original-size preprocessed.
        image_path_list: list[str] length N.
    """
    imgs, image_path_list = load_and_preprocess_images(
        args.data_path,
        interval=args.interval,
        load_range=[args.start, args.end],
        return_img_list=True,
    )
    imgs = imgs.to(device)
    imgs_origin: Tensor = load_and_preprocess_images_origin_size(
        args.data_path,
        interval=args.interval,
        load_range=[args.start, args.end],
    )
    return imgs, imgs_origin, image_path_list


def append_matching_result(matching_dict, result, center_image_indices, window_index: int, window_size: int) -> None:
    """Append a per-window matching result into the global keyframe cache."""
    for img_num, center_image_idx in enumerate(center_image_indices):
        if center_image_idx not in matching_dict:
            matching_dict[center_image_idx] = {
                "warp": result["finer_matching_AB"]["warp_AB"][img_num : img_num + 1],
                "conf": result["finer_matching_AB"]["confidence_AB"][img_num : img_num + 1, ..., 0].sigmoid(),
                "window_index": window_index,
            }
            continue

        matching_dict[center_image_idx]["warp"] = torch.cat(
            [
                matching_dict[center_image_idx]["warp"],
                result["finer_matching_AB"]["warp_AB"][img_num : img_num + 1][:, window_size:],
            ],
            dim=1,
        )
        matching_dict[center_image_idx]["conf"] = torch.cat(
            [
                matching_dict[center_image_idx]["conf"],
                result["finer_matching_AB"]["confidence_AB"][img_num : img_num + 1, window_size:, ..., 0].sigmoid(),
            ],
            dim=1,
        )


def select_keyframes_by_dino(imgs: Tensor, args: argparse.Namespace, device: torch.device):
    """Select fixed keyframes per window with DINOv2 FPS ranking."""
    dino_v2_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    dino_v2_model.eval()
    dino_v2_model = dino_v2_model.to(device)

    selected_idx = []
    for window_index in range(int(np.ceil(imgs.shape[0] / args.window_size))):
        selected_imgs = imgs[window_index * args.window_size : (window_index + 1) * args.window_size]
        selected_idx_per_window = generate_rank_by_dino(
            selected_imgs,
            min(args.anchor_imgs_per_window, len(selected_imgs)),
            dino_v2_model=dino_v2_model,
        )
        selected_idx_per_window.sort()
        selected_idx.extend([window_index * args.window_size + idx for idx in selected_idx_per_window])

    del dino_v2_model
    torch.cuda.empty_cache()
    return selected_idx


def run_fixed_window_inference(
    model: Pi3X,
    imgs: Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
):
    """Run Pi3X over overlapping windows using preselected fixed keyframes."""
    selected_idx = select_keyframes_by_dino(imgs, args, device)
    num_images = imgs.shape[0]
    window_size = args.window_size
    processing_window = 2 * window_size
    anchor_imgs_per_processing_window = 2 * args.anchor_imgs_per_window

    matching_dict = {}
    local_points_list = []
    camera_relative_poses = []
    depth_conf_list = []
    intrinsic_normalized_list = []

    for window_index in tqdm(range(int(np.ceil(num_images / window_size)) - 1)):
        start_idx = window_index * window_size
        end_idx = min(start_idx + processing_window, num_images)
        anchor_imgs_idx = selected_idx[
            window_index * args.anchor_imgs_per_window :
            window_index * args.anchor_imgs_per_window + anchor_imgs_per_processing_window
        ]
        tracking_idx = [idx - start_idx for idx in anchor_imgs_idx]

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=dtype):
                torch.cuda.empty_cache()
                result = to_cpu(
                    model.inference(
                        imgs[start_idx:end_idx][None],
                        imgs[start_idx:end_idx][None],
                        tracking_idx=tracking_idx,
                    )
                )

        local_points_list.append(result["local_points"])
        camera_relative_poses.append(result["camera_relative_poses"])
        depth_conf_list.append(result["conf"])
        intrinsic_normalized_list.append(result["intrinsic_normalized"])
        append_matching_result(matching_dict, result, anchor_imgs_idx, window_index, window_size)

    return (
        matching_dict,
        local_points_list,
        camera_relative_poses,
        depth_conf_list,
        intrinsic_normalized_list,
        selected_idx,
    )


def run_dynamic_window_inference(
    model: Pi3X,
    imgs: Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
):
    """Run Pi3X over overlapping temporal windows.

    Inputs:
        model: Pi3X in eval mode.
        imgs: Tensor[N, 3, H, W].
        args: argparse.Namespace with window_size and min_overlap.
        dtype: torch dtype for autocast.
    Outputs:
        matching_dict: dict keyed by global keyframe id. Each value has:
            warp: Tensor[1, T_total, H, W, 2] in normalized grid coords.
            conf: Tensor[1, T_total, H, W] in probability space.
            window_index: int source window.
        local_points_list: list[Tensor[1, T, H, W, 3]].
        camera_relative_poses: list[Tensor[1, T, T, 4, 4]].
        depth_conf_list: list[Tensor[1, T, H, W, 1]] logits.
        intrinsic_normalized_list: list[Tensor[1, T, 3, 3]].
        selected_idx: sorted list[int], selected global keyframes.
    """
    num_images = imgs.shape[0]
    window_size = args.window_size
    processing_window = 2 * window_size
    matching_dict = {}
    local_points_list = []
    camera_relative_poses = []
    depth_conf_list = []
    intrinsic_normalized_list = []
    keyframe_dynamic = []
    prev_tracking_idx = []

    for window_index in tqdm(range(int(np.ceil(num_images / window_size)) - 1)):
        start_idx = window_index * window_size
        end_idx = min(start_idx + processing_window, num_images)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=dtype):
                torch.cuda.empty_cache()
                result = to_cpu(
                    model.inference(
                        imgs[start_idx:end_idx][None],
                        imgs[start_idx:end_idx][None],
                        tracking_idx=None,
                        prev_selected_idx=prev_tracking_idx,
                        min_overlap=args.min_overlap,
                        window_size=window_size,
                    )
                )

        current_keyframes = [idx + start_idx for idx in result["tracking_idx"]]
        keyframe_dynamic.append(current_keyframes)
        prev_tracking_idx = [idx - window_size for idx in result["tracking_idx"] if idx >= window_size]

        local_points_list.append(result["local_points"])
        camera_relative_poses.append(result["camera_relative_poses"])
        depth_conf_list.append(result["conf"])
        intrinsic_normalized_list.append(result["intrinsic_normalized"])

        append_matching_result(matching_dict, result, current_keyframes, window_index, window_size)

    return (
        matching_dict,
        local_points_list,
        camera_relative_poses,
        depth_conf_list,
        intrinsic_normalized_list,
        sorted({idx for group in keyframe_dynamic for idx in group}),
    )


def run_window_inference(
    model: Pi3X,
    imgs: Tensor,
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
):
    """Route to fixed or dynamic keyframe inference."""
    if args.keyframe_mode == "fixed":
        return run_fixed_window_inference(model, imgs, args, dtype, device)
    if args.keyframe_mode == "dynamic":
        return run_dynamic_window_inference(model, imgs, args, dtype)
    raise ValueError(f"Unsupported keyframe mode: {args.keyframe_mode}")


def average_intrinsics(intrinsic_normalized_list, num_images: int, window_size: int) -> Tensor:
    """Average per-window normalized intrinsics into one shared sequence intrinsic.

    Inputs:
        intrinsic_normalized_list: list[Tensor[1, T, 3, 3]].
        num_images: int N.
        window_size: int stride between overlapping windows.
    Outputs:
        Tensor[N, 3, 3], currently repeated from the global mean intrinsic.
    """
    processing_window = 2 * window_size
    result_intrinsic = torch.zeros(
        (num_images, 3, 3),
        dtype=intrinsic_normalized_list[0].dtype,
        device=intrinsic_normalized_list[0].device,
    )
    count_intrinsic = torch.zeros(num_images, dtype=torch.int32, device=intrinsic_normalized_list[0].device)
    for intrinsic_window_index, intrinsic_normalized in enumerate(intrinsic_normalized_list):
        start = intrinsic_window_index * window_size
        end = start + processing_window
        result_intrinsic[start:end] += intrinsic_normalized.squeeze()
        count_intrinsic[start:end] += 1
    result_intrinsic /= count_intrinsic.unsqueeze(-1).unsqueeze(-1)
    return result_intrinsic.mean(dim=0).expand_as(result_intrinsic)


def run_keyframe_loop_inference(
    model: Pi3X,
    imgs: Tensor,
    selected_idx,
    loop_results,
    dtype: torch.dtype,
):
    """Run Pi3X matching for keyframe loop-candidate groups.

    Inputs:
        model: Pi3X in eval mode.
        imgs: Tensor[N, 3, H, W].
        selected_idx: list[int] of global keyframe ids.
        loop_results: dict[int, list[int]], indices into selected_idx.
        dtype: torch dtype for autocast.
    Outputs:
        keyframe_res_dict: dict keyed by loop center index in selected_idx.
            Values are Pi3X inference outputs for the loop candidate group.
    """
    keyframe_res_dict = {}
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            for loop_center, loop_list in tqdm(loop_results.items()):
                keyframe_res_dict[loop_center] = to_cpu(
                    model.inference(
                        imgs[selected_idx][loop_list][None],
                        imgs[selected_idx][loop_list][None],
                        tracking_idx=[0],
                    )
                )
    return keyframe_res_dict


def write_match_image(img_a, kp1, img_b, kp2, save_path: str) -> None:
    """Write a side-by-side OpenCV match visualization.

    Inputs:
        img_a: ndarray[H, W, 3] uint8 BGR.
        kp1: list[cv2.KeyPoint].
        img_b: ndarray[H, W, 3] uint8 BGR.
        kp2: list[cv2.KeyPoint], same length as kp1.
        save_path: output image path.
    Outputs:
        None. Writes save_path.
    """
    matches = [cv2.DMatch(i, i, 0) for i in range(len(kp1))]
    output_img = cv2.drawMatches(
        img_a,
        kp1,
        img_b,
        kp2,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(save_path, output_img)


def maybe_plot_keyframe_matches(
    args: argparse.Namespace,
    imgs_origin: Tensor,
    selected_idx,
    loop_results,
    keyframe_res_dict,
    idx_in_list: int,
    center_image_query: Tensor,
    center_image_query_y: Tensor,
    center_image_query_x: Tensor,
    scale_w: float,
    scale_h: float,
    keyframe_tracking_conf_thres: float,
    w: int,
    h: int,
) -> None:
    """Optionally save match visualizations for loop-candidate keyframes.

    Inputs:
        args: argparse.Namespace with save_path.
        imgs_origin: Tensor[N, 3, H0, W0].
        selected_idx: list[int] of global keyframe ids.
        loop_results: dict[int, list[int]], indices into selected_idx.
        keyframe_res_dict: Pi3X loop inference outputs.
        idx_in_list: int center index in selected_idx.
        center_image_query: Tensor[Q, 2] in network pixels.
        center_image_query_y/x: LongTensor[Q] rounded query pixels.
        scale_w/scale_h: float network-to-original pixel scale.
        keyframe_tracking_conf_thres: float confidence threshold.
        w/h: int network image width/height.
    Outputs:
        None. Writes images under save_path when matches exist.
    """
    if idx_in_list not in loop_results:
        return

    loop_corres_list = loop_results[idx_in_list]
    idx_in_loop_list = loop_corres_list.index(idx_in_list)
    keyframe_coords = (keyframe_res_dict[idx_in_list]["finer_matching_AB"]["warp_AB"][idx_in_loop_list] + 1) / 2
    keyframe_coords = keyframe_coords * torch.tensor([w - 1, h - 1])[None, None, None]
    keyframe_coords = keyframe_coords[:, center_image_query_y, center_image_query_x]
    keyframe_conf = keyframe_res_dict[idx_in_list]["finer_matching_AB"]["confidence_AB"][idx_in_loop_list][
        :, center_image_query_y, center_image_query_x
    ].sigmoid()

    os.makedirs(f"{args.save_path}/matches/matches_keyframe", exist_ok=True)
    source_img = (imgs_origin[selected_idx][loop_corres_list[idx_in_loop_list]].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
    for key_frame_idx in range(1, len(loop_corres_list)):
        kp1 = []
        kp2 = []
        for point_idx, (x, y) in enumerate(keyframe_coords[key_frame_idx]):
            if x < 0 or y < 0 or keyframe_conf[key_frame_idx, point_idx, 0] <= keyframe_tracking_conf_thres:
                continue
            kp1.append(
                cv2.KeyPoint(
                    float(center_image_query[point_idx][0]) * scale_w,
                    float(center_image_query[point_idx][1]) * scale_h,
                    0.5,
                )
            )
            kp2.append(cv2.KeyPoint(float(x) * scale_w, float(y) * scale_h, 0.5))
        if not kp1:
            continue
        target_img = (imgs_origin[selected_idx][loop_corres_list[key_frame_idx]].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
        write_match_image(
            source_img,
            kp1,
            target_img,
            kp2,
            f"{args.save_path}/matches/matches_keyframe/{idx_in_list}_{loop_corres_list[key_frame_idx]}.jpg",
        )


def maybe_plot_window_matches(
    args: argparse.Namespace,
    imgs: Tensor,
    center_img: int,
    frame_related_world_idx: int,
    coords: Tensor,
    conf: Tensor,
    tracking_mask: Tensor,
    sorted_indices: Tensor,
    center_image_query: Tensor,
    tracking_conf_thres: float,
) -> None:
    """Optionally save match visualizations within a sliding window.

    Inputs:
        args: argparse.Namespace with save_path.
        imgs: Tensor[N, 3, H, W].
        center_img: int global center image id.
        frame_related_world_idx: int global related image id.
        coords: Tensor[Q, 2] matched network pixels in related image.
        conf: Tensor[Q] confidence probabilities.
        tracking_mask: BoolTensor[Q] valid matches.
        sorted_indices: LongTensor[M] sorting valid matches by confidence.
        center_image_query: Tensor[Q, 2] center-image query pixels.
        tracking_conf_thres: float confidence threshold.
    Outputs:
        None. Writes one jpg when valid matches exist.
    """
    os.makedirs(f"{args.save_path}/matches/matches_{center_img}", exist_ok=True)
    kp1 = []
    kp2 = []
    for idx, (x, y) in enumerate(coords[tracking_mask][sorted_indices]):
        if x < 0 or y < 0 or conf[tracking_mask][sorted_indices][idx] <= tracking_conf_thres:
            continue
        kp1.append(
            cv2.KeyPoint(
                float(center_image_query[tracking_mask][sorted_indices][idx][0]),
                float(center_image_query[tracking_mask][sorted_indices][idx][1]),
                0.5,
            )
        )
        kp2.append(cv2.KeyPoint(float(x), float(y), 0.5))
    if not kp1:
        print(f"no refined match for pair {center_img} <-> {frame_related_world_idx}")
        return
    source_img = (imgs[center_img].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
    target_img = (imgs[frame_related_world_idx].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
    write_match_image(
        source_img,
        kp1,
        target_img,
        kp2,
        f"{args.save_path}/matches/matches_{center_img}/{center_img}_fine_matches_{frame_related_world_idx}.jpg",
    )


def build_pose_graph(
    args: argparse.Namespace,
    imgs: Tensor,
    imgs_origin: Tensor,
    matching_dict,
    local_points_list,
    camera_relative_poses,
    depth_conf_list,
    selected_idx,
    loop_results,
    keyframe_res_dict,
    scale_w: float,
    scale_h: float,
    h: int,
    w: int,
):
    """Build the weighted graph and per-center relative data cache.

    Inputs:
        args: argparse.Namespace with thresholds, window_size, num_points.
        imgs: Tensor[N, 3, H, W].
        imgs_origin: Tensor[N, 3, H0, W0].
        matching_dict: output of run_window_inference.
        local_points_list: list[Tensor[1, T, H, W, 3]].
        camera_relative_poses: list[Tensor[1, T, T, 4, 4]].
        depth_conf_list: list[Tensor[1, T, H, W, 1]].
        selected_idx: list[int] global keyframe ids.
        loop_results: dict[int, list[int]], indices into selected_idx.
        keyframe_res_dict: optional loop inference outputs.
        scale_w/scale_h: float network-to-original pixel scale.
        h/w: int network image height/width.
    Outputs:
        graph: networkx.Graph over global image ids, weighted by valid tracks.
        keyframes_connection_dict: dict used to resolve duplicate keyframe edges.
        scale_per_center_image_dict: dict keyed by center image. Each value stores
            depth_scale, pose_scale, relative_pose, depth_related, depth_conf,
            tracking, tracking_conf, tracking_vis dictionaries keyed by image id.
    """
    tracking_conf_thres = args.tracking_conf
    keyframe_tracking_conf_thres = args.tracking_conf
    depth_conf_thres = args.depth_conf
    processing_window = 2 * args.window_size

    graph = nx.Graph()
    keyframes_connection_dict = {}
    scale_per_center_image_dict = {}

    for center_img in selected_idx:
        window_index = matching_dict[center_img]["window_index"]
        idx_in_list = selected_idx.index(center_img)
        center_img_window_index = center_img - window_index * args.window_size

        depth_conf_center_img = torch.sigmoid(depth_conf_list[window_index][0, center_img_window_index, ..., 0]) > depth_conf_thres
        center_image_query = sample_coords_weighted(depth_conf_center_img, args.num_points)
        center_image_query_y = torch.clip(center_image_query.round()[:, 1], min=0, max=h - 1).long()
        center_image_query_x = torch.clip(center_image_query.round()[:, 0], min=0, max=w - 1).long()
        if args.running_keyframe and args.plot_matching:
            maybe_plot_keyframe_matches(
                args,
                imgs_origin,
                selected_idx,
                loop_results,
                keyframe_res_dict,
                idx_in_list,
                center_image_query,
                center_image_query_y,
                center_image_query_x,
                scale_w,
                scale_h,
                keyframe_tracking_conf_thres,
                w,
                h,
            )

        coords = (matching_dict[center_img]["warp"] + 1) / 2 * torch.tensor([w - 1, h - 1])[None, None, None]
        coords = coords[:, :, center_image_query_y, center_image_query_x]
        conf = matching_dict[center_img]["conf"][:, :, center_image_query_y, center_image_query_x]
        depth_conf_center_img_mask = depth_conf_center_img[center_image_query_y, center_image_query_x]

        depth_scale = {}
        pose_scale = {}
        center_img_relative_pose = {}
        depth_related_dict = {}
        depth_conf_dict = {}
        tracking_dict = {}
        tracking_conf_dict = {}
        tracking_vis_dict = {}

        for frame_related in range(coords.shape[1]):
            frame_related_world_idx = args.window_size * window_index + frame_related
            if frame_related == center_img_window_index:
                depth_scale[frame_related_world_idx] = 1.0
                pose_scale[frame_related_world_idx] = 1.0
                center_img_relative_pose[frame_related_world_idx] = camera_relative_poses[window_index][0, center_img_window_index, frame_related]
                depth_related_dict[frame_related_world_idx] = local_points_list[window_index][0, frame_related]
                depth_conf_dict[frame_related_world_idx] = depth_conf_list[window_index][0, frame_related]
                tracking_dict[frame_related_world_idx] = center_image_query
                tracking_conf_dict[frame_related_world_idx] = conf[0, frame_related]
                tracking_vis_dict[frame_related_world_idx] = conf[0, frame_related]
                continue

            if frame_related < processing_window:
                frame_related_depth = local_points_list[window_index][0, frame_related]
                depth_conf = depth_conf_list[window_index][0, frame_related]
                frame_related_pose = camera_relative_poses[window_index][0, center_img_window_index, frame_related].clone()
            else:
                frame_related_depth = local_points_list[window_index + 1][0, frame_related - args.window_size]
                depth_conf = depth_conf_list[window_index + 1][0, frame_related - args.window_size]
                frame_related_pose = camera_relative_poses[window_index + 1][0, center_img_window_index - args.window_size, frame_related - args.window_size].clone()

            tracks_y = torch.clip(coords[0, frame_related].round()[:, 1], min=0, max=h - 1).long()
            tracks_x = torch.clip(coords[0, frame_related].round()[:, 0], min=0, max=w - 1).long()

            tracking_mask = conf[0, frame_related] > tracking_conf_thres
            depth_mask = torch.sigmoid(depth_conf[tracks_y, tracks_x, 0]) > depth_conf_thres
            tracking_mask = tracking_mask & depth_mask & depth_conf_center_img_mask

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

            if graph.has_edge(center_img, frame_related_world_idx):
                if graph[center_img][frame_related_world_idx]["weight"] < sum(tracking_mask):
                    keyframes_connection_dict[(frame_related_world_idx, center_img)] = (center_img, frame_related_world_idx)
                    graph.add_edge(center_img, frame_related_world_idx, weight=sum(tracking_mask))
            else:
                graph.add_edge(center_img, frame_related_world_idx, weight=sum(tracking_mask))

            _, sorted_indices = torch.sort(conf[0, frame_related][tracking_mask], descending=True)
            depth_scale[frame_related_world_idx] = 1.0
            pose_scale[frame_related_world_idx] = 1.0
            center_img_relative_pose[frame_related_world_idx] = frame_related_pose
            depth_related_dict[frame_related_world_idx] = frame_related_depth
            depth_conf_dict[frame_related_world_idx] = depth_conf
            tracking_dict[frame_related_world_idx] = coords[0, frame_related]
            tracking_conf_dict[frame_related_world_idx] = conf[0, frame_related]
            tracking_vis_dict[frame_related_world_idx] = conf[0, frame_related]

            if args.plot_matching:
                maybe_plot_window_matches(
                    args,
                    imgs,
                    center_img,
                    frame_related_world_idx,
                    coords[0, frame_related],
                    conf[0, frame_related],
                    tracking_mask,
                    sorted_indices,
                    center_image_query,
                    tracking_conf_thres,
                )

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

    return graph, keyframes_connection_dict, scale_per_center_image_dict


def run_post_optimization(
    args: argparse.Namespace,
    imgs: Tensor,
    image_path_list,
    matching_dict,
    local_points_list,
    camera_relative_poses,
    depth_conf_list,
    result_intrinsic: Tensor,
    selected_idx,
    loop_results,
    keyframe_res_dict,
    graph,
    keyframes_connection_dict,
    scale_per_center_image_dict,
    scale_w: float,
    scale_h: float,
):
    """Run rotation averaging, global positioning, and bundle adjustment.

    Inputs:
        args: argparse.Namespace with output path and thresholds.
        imgs: Tensor[N, 3, H, W].
        image_path_list: list[str] length N.
        matching_dict: keyframe match cache.
        local_points_list: list[Tensor[1, T, H, W, 3]].
        camera_relative_poses: list[Tensor[1, T, T, 4, 4]], retained for API context.
        depth_conf_list: list[Tensor[1, T, H, W, 1]].
        result_intrinsic: Tensor[N, 3, 3] normalized intrinsics.
        selected_idx: list[int] global keyframe ids.
        loop_results: dict[int, list[int]], indices into selected_idx.
        keyframe_res_dict: optional loop inference outputs.
        graph: networkx.Graph from build_pose_graph.
        keyframes_connection_dict: duplicate edge orientation hints.
        scale_per_center_image_dict: per-center relative data cache.
        scale_w/scale_h: float network-to-original pixel scale.
    Outputs:
        None. Writes poses, intrinsics, distortion, and point clouds to save_path.
    """
    final_scale = {idx: 1.0 for idx in selected_idx}
    os.makedirs(args.save_path, exist_ok=True)

    rotation_estimator = PostOptimization(scale_per_center_image_dict)
    rotation_estimator.EstimateRotations(
        graph,
        imgs.shape[0],
        selected_idx,
        local_points_list,
        depth_conf_list,
        final_scale,
        scale_per_center_image_dict,
        keyframes_connection_dict,
        loop_results,
        args.save_path,
    )

    if args.coarse_loop:
        rotation_estimator.coarse_loop(
            matching_dict,
            args.tracking_conf,
            0.05,
            args.depth_conf,
            keyframe_res_dict,
            loop_results,
            selected_idx,
            args.window_size,
            pgo_noise=args.pgo_noise,
        )
        torch.cuda.empty_cache()

    rotation_estimator.global_positioning(
        matching_dict,
        scale_w,
        scale_h,
        args.tracking_conf,
        0.05,
        args.depth_conf,
        args.window_size,
        result_intrinsic,
        keyframe_res_dict,
        loop_results,
        selected_idx,
        imgs,
        args.save_path,
        skip_gp=False,
        loop_gp_weight=args.loop_gp_weight,
    )
    torch.cuda.empty_cache()
    rotation_estimator.BA_iteration(
        args.save_path,
        save_dense=args.save_dense,
        imgs=imgs,
        shared_intrinsics=True,
        loop_ba_weight=args.loop_ba_weight,
    )

    if args.save_tum_pose:
        timestamp = [float(os.path.splitext(os.path.basename(path))[0]) for path in image_path_list]
        save_tum_txt(
            rotation_estimator.extrinsic_estimated,
            timestamp,
            os.path.join(args.save_path, "poses_final_tum.txt"),
            invert_pose=True,
        )


def main() -> None:
    """Run the full dynamic-keyframe reconstruction pipeline.

    Inputs:
        CLI arguments from build_parser().
    Outputs:
        None. Saves reconstruction artifacts under args.save_path.
    """
    parser = build_parser()
    args = parser.parse_args()
    configure_runtime(args)

    device = torch.device(args.device)
    model = load_model(args, device)
    
    imgs, imgs_origin, image_path_list = load_inputs(args, device)
    num_images, _, h, w = imgs.shape
    h_origin, w_origin = imgs_origin.shape[-2:]
    scale_w = w_origin / w
    scale_h = h_origin / h
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    (
        matching_dict,
        local_points_list,
        camera_relative_poses,
        depth_conf_list,
        intrinsic_normalized_list,
        selected_idx,
    ) = run_window_inference(model, imgs, args, dtype, device)

    result_intrinsic = average_intrinsics(intrinsic_normalized_list, num_images, args.window_size)
    print("length of selected idx: ", len(selected_idx))
    loop_detector = load_loop_detector(args.loop_conf)
    loop_detector.extract_descriptors_img(imgs_origin[selected_idx])
    loop_detector.find_loop_closures()
    loop_results = get_special_sorted_adjacency(loop_detector.loop_closures)
    keyframe_res_dict = {}
    if args.running_keyframe:
        keyframe_res_dict = run_keyframe_loop_inference(model, imgs, selected_idx, loop_results, dtype)

    graph, keyframes_connection_dict, scale_per_center_image_dict = build_pose_graph(
        args,
        imgs,
        imgs_origin,
        matching_dict,
        local_points_list,
        camera_relative_poses,
        depth_conf_list,
        selected_idx,
        loop_results,
        keyframe_res_dict,
        scale_w,
        scale_h,
        h,
        w,
    )

    del loop_detector
    torch.cuda.empty_cache()

    run_post_optimization(
        args,
        imgs,
        image_path_list,
        matching_dict,
        local_points_list,
        camera_relative_poses,
        depth_conf_list,
        result_intrinsic,
        selected_idx,
        loop_results,
        keyframe_res_dict,
        graph,
        keyframes_connection_dict,
        scale_per_center_image_dict,
        scale_w,
        scale_h,
    )


if __name__ == "__main__":
    main()
