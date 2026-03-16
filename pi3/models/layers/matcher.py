from types import NoneType
import torch
import cv2
import os
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Literal
from einops import einsum
from .dpt import DPTHead


def normalize(x: torch.Tensor, dim: int):
    return x / x.norm(dim=dim, keepdim=True)


def cosine_similarity(f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
    f_A = normalize(f_A, dim=-1)
    f_B = normalize(f_B, dim=-1)
    res = einsum(f_A, f_B, "B H_A W_A D, B H_B W_B D -> B H_A W_A H_B W_B")
    return res

def _compute_match_embeddings(
    *,
    f_A: torch.Tensor,
    f_B: torch.Tensor,
    pos_emb_grid: torch.Tensor,
    temp: float,
    B: int,
    H_A: int,
    W_A: int,
    H_B: int,
    W_B: int,
) -> torch.Tensor:
    attn_AB_logits = (1 / temp * cosine_similarity(f_A, f_B)).reshape(
        B, H_A * W_A, H_B * W_B
    )
    attn_AB = torch.softmax(attn_AB_logits, dim=2)
    attn_AB = attn_AB.reshape(B, H_A, W_A, H_B, W_B)

    match_emb = einsum(
        attn_AB, pos_emb_grid, "B H_A W_A H_B W_B, B H_B W_B D -> B H_A W_A D"
    )
    attn_AB_logits = attn_AB_logits.reshape(B, H_A, W_A, H_B, W_B)
    return attn_AB_logits, attn_AB, match_emb


def cosine_similarity_multiview(f_A: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
    """
    f_A: (B, H_A, W_A, D)
    f_B: (B, N, H_B, W_B, D)
    ->  (B, N, H_A, W_A, H_B, W_B)
    """
    f_A = normalize(f_A, dim=-1)
    f_B = normalize(f_B, dim=-1)

    return einsum(
        f_A, f_B,
        "b hA wA d, b n hB wB d -> b n hA wA hB wB"
    )

def _compute_match_embeddings_multiview(
    *,
    f_A: torch.Tensor,          # (B, H_A, W_A, D)
    f_B: torch.Tensor,          # (B, N, H_B, W_B, D)
    pos_emb_grid: torch.Tensor, # (B, H_B, W_B, D) 或 (B, N, H_B, W_B, D)
    temp: float,
    B: int,
    H_A: int,
    W_A: int,
    H_B: int,
    W_B: int,
    infer: bool = False,
) -> torch.Tensor:
    # attn logits: (B, N, H_A, W_A, H_B, W_B) -> reshape to (B, N, H_A*W_A, H_B*W_B)
    attn_AB_logits = (1 / temp * cosine_similarity_multiview(f_A, f_B)).reshape(
        B, -1, H_A * W_A, H_B * W_B
    )

    attn_AB = torch.softmax(attn_AB_logits, dim=3)
    attn_AB = attn_AB.reshape(B, -1, H_A, W_A, H_B, W_B)  # (B, N, H_A, W_A, H_B, W_B)

    # 支持 pos_emb_grid 为 (B,H_B,W_B,D) 或 (B,N,H_B,W_B,D)
    if pos_emb_grid.dim() == 4:
        # (B, N, H_A, W_A, H_B, W_B) x (B, H_B, W_B, D) -> (B, N, H_A, W_A, D)
        match_emb = einsum(
            attn_AB,
            pos_emb_grid,
            "B N H_A W_A H_B W_B, B H_B W_B D -> B N H_A W_A D",
        )
    elif pos_emb_grid.dim() == 5:
        # (B, N, H_A, W_A, H_B, W_B) x (B, N, H_B, W_B, D) -> (B, N, H_A, W_A, D)
        match_emb = einsum(
            attn_AB,
            pos_emb_grid,
            "B N H_A W_A H_B W_B, B N H_B W_B D -> B N H_A W_A D",
        )
    else:
        raise ValueError(f"pos_emb_grid must be 4D or 5D, got {pos_emb_grid.dim()}D")

    if infer:
        return match_emb

    attn_AB_logits = attn_AB_logits.reshape(B, -1, H_A, W_A, H_B, W_B)

    return attn_AB_logits, attn_AB, match_emb

def get_normalized_grid(
    B: int,
    H: int,
    W: int,
    device: torch.device | None = torch.device("cuda"),
) -> torch.Tensor:
    x1_n = torch.meshgrid(
        *[
            torch.linspace(-1 + 1 / n, 1 - 1 / n, n, device=device)
            for n in (B, H, W)
        ],
        indexing="ij",
    )
    x1_n = torch.stack((x1_n[2], x1_n[1]), dim=-1).reshape(B, H, W, 2)
    return x1_n

def get_pos_emb_grid(B, H, W, scale, omega):
    x = get_normalized_grid(B, H, W)
    x_emb = nn.functional.linear(
        x.reshape(B, H * W, 2), scale * omega
    ).reshape(B, H, W, -1)
    pos_emb_grid = torch.cat((x_emb.sin(), x_emb.cos()), dim=-1)
    return pos_emb_grid


def _compute_head_preds(
    *,
    encoder_feat_A: torch.Tensor,
    match_emb_AB: torch.Tensor,
    f_mv_A: torch.Tensor,
    img_A: torch.Tensor|NoneType = None,
    img_B: torch.Tensor|NoneType = None,
    head: DPTHead,
) -> torch.Tensor:
    B, match_N, h, w, c = match_emb_AB.shape
    head_input = []
    head_input.append(encoder_feat_A.reshape(B*match_N, h, w, c))
    head_input.append((f_mv_A + match_emb_AB).reshape(B*match_N, h, w, c))
    if B*match_N > 24:
        warp_and_confidence_list = []
        for idx in range(int(np.ceil(B*match_N/24))):
            warp_and_confidence_list.append(
                head([head_input[0][idx*24:idx*24+24], head_input[1][idx*24:idx*24+24]], img_A=img_A, img_B=img_B)
                )
        warp_and_confidence = torch.cat(warp_and_confidence_list)
    else:
        warp_and_confidence = head(head_input, img_A=img_A, img_B=img_B)
    # _, H_out, W_out, D_warp_and_confidence = warp_and_confidence.shape
    warp = warp_and_confidence[:, :, :, :2]
    confidence = warp_and_confidence[:, :, :, 2:]
    return warp, confidence


def kde(x: torch.Tensor, std: float = 0.1, half: bool = True) -> torch.Tensor:
    # use a gaussian kernel to estimate density
    if half:
        x = x.half()
    scores = (-(torch.cdist(x, x) ** 2) / (2 * std**2)).exp()
    density = scores.sum(dim=-1)
    return density

def save_refined_matches(x1, x2, kpts1, kpts2, save_path, top_k=100):
    """
    x1, x2: torch.Tensor [3, H, W] (0-1 float)
    kpts1, kpts2: array-like [N, 2] (像素坐标)
    save_path: 结果保存路径
    top_k: 绘制前多少个点（5000个全画会太乱）
    """
    # 1. 准备图像：CHW -> HWC, RGB -> BGR, 归一化 -> 255 uint8
    img1_cv = (x1.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
    img2_cv = (x2.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()[..., ::-1]
    
    # 获取图像尺寸，用于坐标检查
    h, w = img1_cv.shape[:2]

    kp1 = []
    kp2 = []
    
    # 2. 转换为 cv2.KeyPoint 格式
    # 如果点太多，只取前 top_k 个进行可视化
    num_points = min(len(kpts1), top_k)
    
    for i in range(num_points):
        # 确保坐标是 float
        pt1_x, pt1_y = float(kpts1[i][0]), float(kpts1[i][1])
        pt2_x, pt2_y = float(kpts2[i][0]), float(kpts2[i][1])
        
        # 模仿你的写法：创建 KeyPoint
        # size=0.5 是点的大小
        kp1.append(cv2.KeyPoint(pt1_x, pt1_y, 0.5))
        kp2.append(cv2.KeyPoint(pt2_x, pt2_y, 0.5))

    if len(kp1) == 0:
        print("No points to draw.")
        return

    # 3. 创建匹配对索引 (i 对应 i)
    matches = [cv2.DMatch(i, i, 0) for i in range(len(kp1))]

    # 4. 使用 cv2.drawMatches 绘图
    output_img = cv2.drawMatches(
        img1_cv, kp1,
        img2_cv, kp2,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # 5. 自动创建目录并保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, output_img)
    print(f"Match image saved to: {save_path}")


def sample(warp, confidence_AB, num_corresp: int):
    warp = warp[0]
    confidence_AB = confidence_AB[0].reshape(-1)


    H_A, W_A, two = warp.shape
    grid = get_normalized_grid(1, H_A, W_A)[0]
    matches_AB = torch.cat((grid, warp), dim=-1).reshape(-1, 4)

    matches = matches_AB
    confidence = confidence_AB.reshape(-1)

    expansion_factor = 4
    confidence = confidence * matches.abs().amax(dim=-1).le(1 - 1 / H_A).float()
    corresp_inds = torch.multinomial(
        confidence, expansion_factor * num_corresp, replacement=False
    )
    sampled_matches = matches[corresp_inds]
    sampled_confidence = confidence[corresp_inds]

    # return sampled_matches, sampled_confidence
    density = kde(sampled_matches)

    p = 1 / (density + 1)
    p[density < 10] = (
        1e-7  # Basically should have at least 10 perfect neighbours, or around 100 ok ones
    )
    balanced_samples = torch.multinomial(
        p, num_samples=min(num_corresp, len(sampled_confidence)), replacement=False
    )
    return (
        sampled_matches[balanced_samples],
        sampled_confidence[balanced_samples],
    )



def sample_multiview(warp, confidence_AB, num_corresp: int, device=None):
    """
    warp: (B, N, H_A, W_A, 2)
    confidence_AB: (B, N, H_A, W_A)
    num_corresp: 每对图像采样的点数
    -> 返回 matches: (B, N, num_corresp, 4), confidence: (B, N, num_corresp)
    """
    B, N, H_A, W_A, _ = warp.shape
    if device is None:
        device = warp.device
    
    # 1. 准备 Grid 并对齐维度
    # grid: (H_A, W_A, 2) -> (B, N, H_A, W_A, 2)
    grid = get_normalized_grid(1, H_A, W_A, device=device)[0]
    grid = grid.view(1, 1, H_A, W_A, 2).expand(B, N, H_A, W_A, 2)

    # 2. 合并坐标，并展平空间维度 (H, W) 到一个维度
    # matches: (B*N, H_A*W_A, 4)
    # conf: (B*N, H_A*W_A)
    matches = torch.cat((grid, warp), dim=-1).reshape(B * N, -1, 4)
    conf = confidence_AB.reshape(B * N, -1)

    # 3. 边界过滤
    mask_in_bound = matches.abs().amax(dim=-1).le(1 - 1 / H_A).float()
    conf = conf * mask_in_bound
    
    # 增加一个极小的 epsilon 防止某些图完全没有匹配点时 multinomial 报错
    conf = conf + 1e-10 

    # 4. 第一轮采样：每对图像选出 expansion_factor * num_corresp 个候选点
    expansion_factor = 4
    num_stage1 = expansion_factor * num_corresp
    
    # corresp_inds: (B*N, num_stage1)
    corresp_inds = torch.multinomial(conf, num_stage1, replacement=False)
    
    # 根据索引提取对应的 matches 和 confidence
    # 使用 batch 索引对齐
    batch_idx = torch.arange(B * N, device=device).view(-1, 1)
    sampled_matches = matches[batch_idx, corresp_inds]  # (B*N, num_stage1, 4)
    sampled_conf = conf[batch_idx, corresp_inds]      # (B*N, num_stage1)

    # 5. 计算 KDE (向量化处理 B*N 维度)
    # kde 现在需要处理 3D 输入 (Batch, M, 4)
    density = kde_vectorized(sampled_matches) # (B*N, num_stage1)

    # 6. 第二轮采样：重平衡
    p = 1 / (density + 1)
    p[density < 10] = 1e-7 # 过滤孤立点
    
    # final_inds: (B*N, num_corresp)
    final_inds = torch.multinomial(p, num_corresp, replacement=False)
    
    final_matches = sampled_matches[batch_idx, final_inds] # (B*N, num_corresp, 4)
    final_conf = sampled_conf[batch_idx, final_inds]      # (B*N, num_corresp)

    # 7. 还原维度到 (B, N, ...)
    return (
        final_matches.reshape(B, N, num_corresp, 4),
        final_conf.reshape(B, N, num_corresp)
    )

def kde_vectorized(x: torch.Tensor, std: float = 0.1, half: bool = True) -> torch.Tensor:
    """
    支持 Batch 的 KDE 计算
    x: (BatchSize, M, 4)
    -> density: (BatchSize, M)
    """
    if half:
        x = x.half()
    
    # torch.cdist 支持 3D 展开，计算每个 Batch 内部的距离矩阵
    # dists: (BatchSize, M, M)
    dists = torch.cdist(x, x)
    scores = (-(dists ** 2) / (2 * std**2)).exp()
    
    # density: (BatchSize, M)
    density = scores.sum(dim=-1)
    return density

def to_pixel(x: torch.Tensor, *, H: int, W: int) -> torch.Tensor:
    return torch.stack(((x[..., 0] + 1) / 2 * W, (x[..., 1] + 1) / 2 * H), dim=-1)

def to_pixel_coordinates(
    warp: torch.Tensor, H_A: int, W_A: int, H_B: int, W_B: int
):
    return to_pixel(warp[..., :2], H=H_A, W=W_A), to_pixel(
        warp[..., 2:], H=H_B, W=W_B
    )



def sample_coords_weighted(conf_map, n):
    """
    基于置信度值作为概率进行采样
    """
    H, W = conf_map.shape[-2:]
    conf_flat = conf_map.view(-1).float() # 展平为一维

    # 防止全为 0 导致报错
    if conf_flat.sum() <= 0:
        return torch.zeros((0, 2), device=conf_map.device)

    # 按照权重采样索引
    # replacement=False 表示不重复采样
    actual_n = min(n, (conf_flat > 0).sum().item())
    indices = torch.multinomial(conf_flat, actual_n, replacement=False)

    # 将一维索引转回二维坐标
    y = torch.div(indices, W, rounding_mode='floor')
    x = indices % W

    return torch.stack([x, y], dim=-1) # 返回 (n, 2) -> [x, y]
