import numpy as np
from typing import List, Tuple

def compute_overlap(
    idx1: int, idx2: int,
    extrinsics: np.ndarray, intrinsics: np.ndarray,
    depths: List[np.ndarray], depths_conf: List[np.ndarray],
    img_shape: Tuple[int, int],
    grid_size: int = 20, max_depth: float = 10.0,
    depth_tol: float = 0.05
) -> float:
    """
    计算两张图像之间的视角重叠率（基于深度投影）
    :return: 重叠比例 [0, 1]
    """
    H, W = img_shape
    K1, K2 = intrinsics[idx1], intrinsics[idx2]
    C2W1, C2W2 = extrinsics[idx1], extrinsics[idx2]
    
    # 采样网格点（避免随机抖动，保证可复现）
    u_grid = np.linspace(0, W - 1, grid_size)
    v_grid = np.linspace(0, H - 1, grid_size)
    U, V = np.meshgrid(u_grid, v_grid)
    U, V = U.ravel(), V.ravel()
    
    d = depths[idx1][V.astype(int), U.astype(int)]
    d_conf = depths_conf[idx1][V.astype(int), U.astype(int)].squeeze()
    valid = (d > 0) & (d_conf > 0.1)
    U, V, D = U[valid], V[valid], d[valid]
    
    if len(D) == 0:
        return 0.0
    
    # 反投影到相机1坐标系
    fx1, fy1, cx1, cy1 = K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]
    X = (U - cx1) * D / fx1
    Y = (V - cy1) * D / fy1
    Z = D
    pts_cam1 = np.stack([X, Y, Z], axis=1)
    pts_cam1_h = np.column_stack([pts_cam1, np.ones(len(pts_cam1))])
    
    # 转换到世界坐标系，再投影到相机2
    pts_world = (C2W1 @ pts_cam1_h.T).T[:, :3]
    pts_world_h = np.column_stack([pts_world, np.ones(len(pts_world))])
    pts_cam2 = (np.linalg.inv(C2W2) @ pts_world_h.T).T
    X2, Y2, Z2 = pts_cam2[:, 0], pts_cam2[:, 1], pts_cam2[:, 2]
    
    # 投影到相机2图像平面
    fx2, fy2, cx2, cy2 = K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2]
    u2 = X2 / Z2 * fx2 + cx2
    v2 = Y2 / Z2 * fy2 + cy2
    
    # 统计有效投影点（在图像范围内且深度为正）
    in_bounds = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H) & (Z2 > 0)

    # 6. 【新增】遮挡检查
    # 取整并裁剪到图像范围内，防止索引越界
    u2_idx = np.clip(np.round(u2).astype(int), 0, W - 1)
    v2_idx = np.clip(np.round(v2).astype(int), 0, H - 1)
    d2 = depths[idx2][v2_idx, u2_idx]
    
    # 可见条件：在视场内 + 目标图有有效深度 + 投影深度未超过实测深度+容差
    visible = in_bounds & (d2 > 0) & (Z2 <= d2 * (1+depth_tol))
    
    # 返回：在图像1有效点中，能无遮挡投影到图像2的比例
    return float(np.mean(visible))


# def compute_overlap(
#     idx1: int, idx2: int,
#     extrinsics: np.ndarray, intrinsics: np.ndarray,
#     depths: List[np.ndarray], img_shape: Tuple[int, int],
#     grid_size: int = 20, max_depth: float = 10.0, depth_tol: float = 0.05
# ) -> float:
#     """
#     计算两张图像之间的视角重叠率（基于深度投影 + 遮挡剔除）
#     :param depth_tol: 深度容差（米），用于补偿深度噪声和标定误差，通常 0.03~0.1
#     :return: 重叠比例 [0, 1]
#     """
#     H, W = img_shape
#     K1, K2 = intrinsics[idx1], intrinsics[idx2]
#     C2W1, C2W2 = extrinsics[idx1], extrinsics[idx2]
    
#     # 1. 采样网格点
#     u_grid = np.linspace(0, W - 1, grid_size)
#     v_grid = np.linspace(0, H - 1, grid_size)
#     U, V = np.meshgrid(u_grid, v_grid)
#     U, V = U.ravel(), V.ravel()
    
#     d1 = depths[idx1][V.astype(int), U.astype(int)]
#     valid = (d1 > 0) & (d1 < max_depth)
#     U, V, D = U[valid], V[valid], d1[valid]
    
#     if len(D) == 0:
#         return 0.0
    
#     # 2. 反投影到相机1坐标系
#     fx1, fy1, cx1, cy1 = K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]
#     X = (U - cx1) * D / fx1
#     Y = (V - cy1) * D / fy1
#     Z = D
#     pts_cam1 = np.stack([X, Y, Z], axis=1)
#     pts_cam1_h = np.column_stack([pts_cam1, np.ones(len(pts_cam1))])
    
#     # 3. 转换到世界坐标系 -> 相机2坐标系
#     pts_world = (C2W1 @ pts_cam1_h.T).T[:, :3]
#     pts_world_h = np.column_stack([pts_world, np.ones(len(pts_world))])
#     pts_cam2 = (np.linalg.inv(C2W2) @ pts_world_h.T).T
#     X2, Y2, Z2 = pts_cam2[:, 0], pts_cam2[:, 1], pts_cam2[:, 2]
    
#     # 4. 投影到相机2图像平面
#     fx2, fy2, cx2, cy2 = K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2]
#     u2 = X2 / Z2 * fx2 + cx2
#     v2 = Y2 / Z2 * fy2 + cy2
    
#     # 5. 边界检查
#     in_bounds = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H) & (Z2 > 0)
    
#     # 6. 【新增】遮挡检查
#     # 取整并裁剪到图像范围内，防止索引越界
#     u2_idx = np.clip(np.round(u2).astype(int), 0, W - 1)
#     v2_idx = np.clip(np.round(v2).astype(int), 0, H - 1)
#     d2 = depths[idx2][v2_idx, u2_idx]
    
#     # 可见条件：在视场内 + 目标图有有效深度 + 投影深度未超过实测深度+容差
#     visible = in_bounds & (d2 > 0) & (Z2 <= d2 + depth_tol)
    
#     # 返回：在图像1有效点中，能无遮挡投影到图像2的比例
#     return float(np.mean(visible))


def select_keyframes(
    N: int,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    depths: List[np.ndarray],
    n_target: int,
    min_overlap: float = 0.5,
    img_shape: Tuple[int, int] = (480, 640),
    max_depth: float = 10.0
) -> List[int]:
    """
    贪心选择关键帧，确保相邻选中帧重叠率 >= min_overlap
    :return: 选中的图像索引列表
    """
    if n_target <= 0:
        return []
    if N <= 1:
        return [0] if n_target > 0 else []
        
    selected = [0]
    current_idx = 0
    
    while len(selected) < n_target and current_idx < N - 1:
        next_idx = current_idx + 1
        # 跳过重叠率过高的帧，直到重叠率降到阈值以下
        while next_idx < N:
            overlap = compute_overlap(current_idx, next_idx, extrinsics, intrinsics, 
                                      depths, img_shape, max_depth=max_depth)
            if overlap < min_overlap:
                break
            next_idx += 1
            
        if next_idx < N:
            selected.append(next_idx)
            current_idx = next_idx
        else:
            break  # 剩余帧重叠都太高，无法继续选
            
    if len(selected) < n_target:
        print(f"⚠️ 提示: 在重叠率≥{min_overlap:.0%}约束下，仅能选出 {len(selected)} 帧。"
              "可尝试降低 min_overlap 或改用二分搜索精确控制帧数。")
              
    return selected


def select_keyframes_append(
    N: int,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    depths: List[np.ndarray],
    depths_conf: List[np.ndarray],
    selected_list: List[int],     # 你已经选好的 n 个 frame
    n_target: int,               # 最终想要的总数
    min_overlap: float = 0.5,
    img_shape: Tuple[int, int] = (480, 640),
    max_depth: float = 10.0
) -> List[int]:
    """
    在已有 selected_list 的基础上继续补充关键帧，直到达到 n_target。
    约束：与“上一帧（最后一个 selected）”的重叠率 overlap >= min_overlap。
    """
    if n_target <= 0:
        return []
    if N <= 0:
        return []

    # 去重并过滤合法范围
    selected = sorted(set([i for i in selected_list if 0 <= i < N]))

    # 已经够多就直接返回前 n_target 个
    if len(selected) >= n_target:
        return selected[:n_target]

    if len(selected) == 0:
        # 没给任何初始帧，就直接沿用你的策略从 0 开始（可选）
        selected = [0]

    # 从最后一个已选帧的后面开始补
    current_idx = selected[-1]

    # 为了保证时间顺序补充，从 (current_idx+1) 扫到 N-1
    for cand_idx in range(current_idx + 1, N):
        if len(selected) >= n_target:
            break

        # 如果候选已存在于 selected，跳过
        if cand_idx in selected:
            continue

        overlap = compute_overlap(
            current_idx, cand_idx,
            extrinsics, intrinsics,
            depths, depths_conf,
            img_shape,
            grid_size=40,           # 如果你想暴露这个参数，也可以加到函数参数里
            max_depth=max_depth
        )
        overlap = min(overlap, compute_overlap(
            current_idx, cand_idx,
            extrinsics, intrinsics,
            depths, depths_conf,
            img_shape,
            grid_size=40,           # 如果你想暴露这个参数，也可以加到函数参数里
            max_depth=max_depth
        ))

        if overlap < min_overlap:
            append = True
            for prev in selected[:-1]:
                overlap_prev = compute_overlap(
                    prev, cand_idx,
                    extrinsics, intrinsics,
                    depths, depths_conf,
                    img_shape,
                    grid_size=40,           # 如果你想暴露这个参数，也可以加到函数参数里
                    max_depth=max_depth
                )
                if overlap_prev >= min_overlap:
                    append = False
                    break
            if append:
                selected.append(cand_idx)
                current_idx = cand_idx

    if len(selected) < n_target:
        print(f"⚠️ 提示: 仅在相邻重叠率≥{min_overlap:.0%}约束下，最多能补到 {len(selected)} 帧。"
              f"当前已选 {len(selected_list)}，目标 {n_target}。")
    return selected
