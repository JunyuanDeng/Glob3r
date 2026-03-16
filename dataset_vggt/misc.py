import numpy as np
import torch
import torch.distributed as dist
from torch import inf

def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True
def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()

def merge_dicts(dicts):
    if not dicts:
        return {}
    result = {}
    for key in dicts[0].keys():
        values = [d[key] for d in dicts]
        if isinstance(values[0], np.ndarray):
            result[key] = np.concatenate(values, axis=0)
        elif isinstance(values[0], torch.Tensor):
            result[key] = torch.cat(values, dim=0)
        elif isinstance(values[0], list):
            merged_list = []
            for sublist in values:
                merged_list.extend(sublist)
            result[key] = merged_list
        else:
            result[key] = values[0]
    return result
    
def threshold_depth_map(
    depth_map: np.ndarray,
    max_percentile: float = 99,
    min_percentile: float = 1,
    max_depth: float = -1,
) -> np.ndarray:
    """
    Thresholds a depth map using percentile-based limits and optional maximum depth clamping.

    Steps:
      1. If `max_depth > 0`, clamp all values above `max_depth` to zero.
      2. Compute `max_percentile` and `min_percentile` thresholds using nanpercentile.
      3. Zero out values above/below these thresholds, if thresholds are > 0.

    Args:
        depth_map (np.ndarray):
            Input depth map (H, W).
        max_percentile (float):
            Upper percentile (0-100). Values above this will be set to zero.
        min_percentile (float):
            Lower percentile (0-100). Values below this will be set to zero.
        max_depth (float):
            Absolute maximum depth. If > 0, any depth above this is set to zero.
            If <= 0, no maximum-depth clamp is applied.

    Returns:
        np.ndarray:
            Depth map (H, W) after thresholding. Some or all values may be zero.
            Returns None if depth_map is None.
    """
    if depth_map is None:
        return None

    # depth_map = depth_map.astype(float, copy=True)

    # Optional clamp by max_depth
    if max_depth > 0:
        depth_map[depth_map > max_depth] = 0.0

    # Percentile-based thresholds
    depth_max_thres = (
        np.nanpercentile(depth_map, max_percentile) if max_percentile > 0 else None
    )
    depth_min_thres = (
        np.nanpercentile(depth_map, min_percentile) if min_percentile > 0 else None
    )

    # Apply the thresholds if they are > 0
    if depth_max_thres is not None and depth_max_thres > 0:
        depth_map[depth_map > depth_max_thres] = 0.0
    if depth_min_thres is not None and depth_min_thres > 0:
        depth_map[depth_map < depth_min_thres] = 0.0

    return depth_map


def select_first_batch(inputs, weight_dtype=None):
    """
    移除 inputs 字典中所有张量的 batch 维度，并根据需要修改张量的数据类型。
    
    参数：
        inputs (dict): 包含多个带 batch 维度的张量的字典。
        keys (list, optional): 需要处理的键。如果为 None，则默认处理字典中的所有张量。
        weight_dtype (torch.dtype, optional): 若指定，则将所有张量转换为该数据类型。
    
    返回：
        dict: 移除 batch 维度并转换数据类型后的新字典。
    """
    new_dicts = {}
    keys = ["pose_enc", "depth", "world_points", "images", "extrinsic", "intrinsic", "world_points_from_depth", 'depth_conf', 'world_points_conf']
    for key, value in inputs.items():
        # 只处理 Tensor 类型且符合 keys 中条件的元素
        if isinstance(value, torch.Tensor) and (keys is None or key in keys):
            # 移除 batch 维度
            try:
                value = value[:1, ...].detach()
            except:
                value = value[:1, ...]
            
            # 如果指定了 weight_dtype，则转换数据类型
            if weight_dtype:
                value = value.to(weight_dtype)
        elif isinstance(value, list) and key == "pose_enc":
            # 如果是 list，则取第一个元素
            value = value[-1]
            value = value[:1, ...].detach()
        
        new_dicts[key] = value
    
    return new_dicts