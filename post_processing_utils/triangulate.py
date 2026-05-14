import numpy as np
import cv2
import torch
import math

def w2c_to_Rt(w2c):
    R = w2c[:3, :3].astype(np.float64)
    t = w2c[:3, 3:4].astype(np.float64)
    return R, t

def w2c_to_c2w(w2c):
    # 不一定用到，这里留着
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w

def build_distCoeffs_from_k1(k1):
    if np.isscalar(k1):
        return np.array([float(k1), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    k1 = np.array(k1, dtype=np.float64).reshape(-1)
    if k1.size == 1:
        return np.array([float(k1[0]), 0, 0, 0, 0], dtype=np.float64)
    if k1.size == 5:
        return k1
    raise ValueError("k1 must be scalar or 5-element OpenCV distCoeffs")

def undistort_to_normalized_rays(pix, K, distCoeffs):
    """
    pix: (N,2) pixel coords
    return: unit rays in camera coords: (N,3) where ray = [x_norm, y_norm, 1]
    OpenCV undistortPoints -> normalized coords (x,y) (no K).
    """
    pts = pix.reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, distCoeffs, P=None).reshape(-1, 2)  # (N,2)
    rays = np.concatenate([und, np.ones((und.shape[0], 1), dtype=np.float64)], axis=1)  # (N,3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12
    return rays

def angle_between_rays_world(d1w, d2w):
    cosang = np.sum(d1w * d2w, axis=1)
    cosang = np.clip(np.abs(cosang), -1.0, 1.0)
    return np.arccos(cosang)  # radians

def triangulate_two_views_opencv(pix1, pix2, K_ref, distCoeffs, w2c_ref, w2c_tgt):
    """
    Triangulate using normalized coordinates:
    - undistortPoints(pix)-> (x_norm,y_norm)
    - P=[R|t] in camera coords (K becomes identity because points are normalized)
    """
    und1 = cv2.undistortPoints(pix1.reshape(-1,1,2), K_ref, distCoeffs, P=None).reshape(-1,2)
    und2 = cv2.undistortPoints(pix2.reshape(-1,1,2), K_ref, distCoeffs, P=None).reshape(-1,2)

    R1, t1 = w2c_to_Rt(w2c_ref)
    R2, t2 = w2c_to_Rt(w2c_tgt)

    P1 = np.hstack([R1, t1])  # (3,4)
    P2 = np.hstack([R2, t2])  # (3,4)

    x1 = und1.T  # (2,N)
    x2 = und2.T

    X_h = cv2.triangulatePoints(P1, P2, x1, x2)  # (4,N)
    X = (X_h[:3, :] / (X_h[3:4, :] + 1e-12)).T  # (N,3)
    return X

def project_points_opencv(X_world, K, distCoeffs, w2c):
    """
    X_world: (N,3)
    return:
      proj_pix: (N,2)
      z_cam: (N,)
    """
    R, t = w2c_to_Rt(w2c)
    rvec, _ = cv2.Rodrigues(R)

    imgpts, _ = cv2.projectPoints(
        X_world.reshape(-1, 1, 3).astype(np.float64),
        rvec, t, K.astype(np.float64), distCoeffs
    )
    proj_pix = imgpts.reshape(-1, 2)

    Xc = (R @ X_world.T + t).T
    z = Xc[:, 2]
    return proj_pix, z

def triangulate_per_candidate(
    matching_res,      # (Ncand,H,W,2)
    matching_conf,     # (Ncand,H,W)
    w2c_ref,           # (4,4)
    w2c_list,         # (Ncand,4,4)
    K_ref,             # (3,3)
    K_list,           # (Ncand,3,3)
    k1,                # scalar radial k1
    conf_th=0.5,
    angle_th_deg=2.0,
    reproj_th=2.0,
    min_points=8,
    max_points=90000,
    cheirality=True
):
    # to numpy
    if isinstance(matching_res, torch.Tensor): matching_res = matching_res.detach().cpu().numpy()
    if isinstance(matching_conf, torch.Tensor): matching_conf = matching_conf.detach().cpu().numpy()
    if isinstance(w2c_ref, torch.Tensor): w2c_ref = w2c_ref.detach().cpu().numpy()
    if isinstance(w2c_list, torch.Tensor): w2c_list = w2c_list.detach().cpu().numpy()
    if isinstance(K_ref, torch.Tensor): K_ref = K_ref.detach().cpu().numpy()
    if isinstance(K_list, torch.Tensor): K_list = K_list.detach().cpu().numpy()

    Ncand, H, W, _ = matching_res.shape
    distCoeffs = build_distCoeffs_from_k1(k1)

    # reference pixel grid
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    pix_ref_grid = np.stack([xs, ys], axis=-1).astype(np.float64)  # (H,W,2)

    out = []
    angle_th = np.deg2rad(angle_th_deg)

    for j in range(Ncand):
        conf_map = matching_conf[j]
        pix2_map = matching_res[j]

        mask = conf_map > conf_th
        if mask.sum() < min_points:
            continue

        idx = np.argwhere(mask)  # (M,2) [y,x]
        M = idx.shape[0]

        # keep top-conf points if too many
        if M > max_points:
            conf_vals = conf_map[mask]
            top_ids = np.argsort(-conf_vals)[:max_points]
            idx = idx[top_ids]

        y = idx[:, 0]
        x = idx[:, 1]
        pix1 = pix_ref_grid[y, x]           # (M,2)
        pix2 = pix2_map[y, x, :]           # (M,2)

        # --- angle filter ---
        r1_cam = undistort_to_normalized_rays(pix1, K_ref, distCoeffs)          # (M,3)
        r2_cam = undistort_to_normalized_rays(pix2, K_list[j], distCoeffs)    # (M,3)

        R1, _ = w2c_to_Rt(w2c_ref)
        R2, _ = w2c_to_Rt(w2c_list[j])

        # d_world = R^T * d_cam (since cam = R*world + t => world_dir = R^T * cam_dir)
        d1w = (R1.T @ r1_cam.T).T
        d2w = (R2.T @ r2_cam.T).T
        d1w /= np.linalg.norm(d1w, axis=1, keepdims=True) + 1e-12
        d2w /= np.linalg.norm(d2w, axis=1, keepdims=True) + 1e-12

        ang = angle_between_rays_world(d1w, d2w)
        keep = ang > angle_th
        if keep.sum() < min_points:
            continue

        pix1k = pix1[keep]
        pix2k = pix2[keep]
        idxk = idx[keep]  # (Mk,2)

        # --- triangulate ---
        X = triangulate_two_views_opencv(pix1k, pix2k, K_ref, distCoeffs, w2c_ref, w2c_list[j])  # (Mk,3)

        # cheirality + reprojection
        if cheirality:
            _, z1 = project_points_opencv(X, K_ref, distCoeffs, w2c_ref)
            _, z2 = project_points_opencv(X, K_list[j], distCoeffs, w2c_list[j])
            front = (z1 > 0) & (z2 > 0)
            if front.sum() < min_points:
                continue
            X = X[front]
            pix1k = pix1k[front]
            pix2k = pix2k[front]
            idxk = idxk[front]

        proj1, _ = project_points_opencv(X, K_ref, distCoeffs, w2c_ref)
        proj2, _ = project_points_opencv(X, K_list[j], distCoeffs, w2c_list[j])

        err1 = np.linalg.norm(proj1 - pix1k, axis=1)
        err2 = np.linalg.norm(proj2 - pix2k, axis=1)
        err = 0.5 * (err1 + err2)

        keep_r = err < reproj_th
        if keep_r.sum() < min_points:
            continue

        X_final = X[keep_r]
        err_final = err[keep_r]
        idx_final = idxk[keep_r]  # 每个3D点对应 ref 图上的 (y,x)

        out.append({
            "cand": j,
            "points_X_world": X_final,                 # (Mfinal,3)
            "ref_pixel_xy": np.stack([idx_final[:,1], idx_final[:,0]], axis=1),  # (Mfinal,2) as (x,y)
            "num_points": int(X_final.shape[0]),
            "reproj_mean": float(err_final.mean()),
            "reproj_median": float(np.median(err_final)),
            "reproj_err": err_final
        })

    return out
