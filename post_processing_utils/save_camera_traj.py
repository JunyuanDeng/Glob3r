import torch
import numpy as np

def save_cameras_with_axes_to_ply_torch(c2w_poses: torch.Tensor,
                                        ply_path: str,
                                        axis_len: float = 0.1,
                                        c2w=True):
    """
    c2w_poses: torch.Tensor, shape (N, 4, 4), 每个是 cam2world 变换 T_c2w
    ply_path: 输出 .ply 文件路径
    axis_len: 每个相机坐标轴线段的长度（世界坐标单位）
    """
    if not c2w:
        c2w_poses = torch.inverse(c2w_poses)
    # 确保在 CPU、numpy 格式
    if isinstance(c2w_poses, torch.Tensor):
        c2w = c2w_poses.detach().cpu().numpy()
    else:
        raise TypeError("c2w_poses must be a torch.Tensor of shape (N,4,4)")

    assert c2w.ndim == 3 and c2w.shape[1:] == (4, 4), "c2w_poses must be (N,4,4)"

    vertices = []  # [x, y, z, r, g, b]
    edges = []     # [v1_idx, v2_idx]

    for i in range(c2w.shape[0]):
        T = c2w[i]
        R = T[:3, :3]   # cam -> world rotation
        t = T[:3, 3]    # camera center in world

        # ---- 相机中心点 ----
        center_idx = len(vertices)
        vertices.append([t[0], t[1], t[2], 200, 200, 200])  # 灰色

        # ---- 相机坐标轴方向（世界系）----
        x_axis = R @ np.array([1.0, 0.0, 0.0]) * axis_len
        y_axis = R @ np.array([0.0, 1.0, 0.0]) * axis_len
        z_axis = R @ np.array([0.0, 0.0, 1.0]) * axis_len

        # X 轴终点（红色）
        x_end = t + x_axis
        x_end_idx = len(vertices)
        vertices.append([x_end[0], x_end[1], x_end[2], 255, 0, 0])
        edges.append([center_idx, x_end_idx])

        # Y 轴终点（绿色）
        y_end = t + y_axis
        y_end_idx = len(vertices)
        vertices.append([y_end[0], y_end[1], y_end[2], 0, 255, 0])
        edges.append([center_idx, y_end_idx])

        # Z 轴终点（蓝色）
        z_end = t + z_axis
        z_end_idx = len(vertices)
        vertices.append([z_end[0], z_end[1], z_end[2], 0, 0, 255])
        edges.append([center_idx, z_end_idx])

    vertices = np.asarray(vertices, dtype=np.float32)
    edges = np.asarray(edges, dtype=np.int32)

    num_vertices = vertices.shape[0]
    num_edges = edges.shape[0]

    with open(ply_path, 'w') as f:
        # ---- Header ----
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write('element vertex {}\n'.format(num_vertices))
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        f.write('property uchar red\n')
        f.write('property uchar green\n')
        f.write('property uchar blue\n')
        f.write('element edge {}\n'.format(num_edges))
        f.write('property int vertex1\n')
        f.write('property int vertex2\n')
        f.write('end_header\n')

        # ---- Vertices ----
        for v in vertices:
            x, y, z, r, g, b = v
            f.write(f'{x} {y} {z} {int(r)} {int(g)} {int(b)}\n')

        # ---- Edges ----
        for e in edges:
            v1, v2 = e
            f.write(f'{int(v1)} {int(v2)}\n')

    print(f"Saved {c2w.shape[0]} cameras (centers + axes) to {ply_path}")


def save_kitti_poses(poses_4x4: torch.Tensor, path: str, w2c=True):
    """
    poses_4x4: [N, 4, 4] torch tensor
    w2c: 如果 True，表示传进来的矩阵是 world->cam (T_w_c)，
         会先取逆变成 cam->world (T_c_w) 再存成 KITTI 格式。
    """
    poses = poses_4x4.detach().cpu().numpy()  # [N, 4, 4]

    if w2c:
        # 转成 camera->world（KITTI 通常这么用）
        poses = np.linalg.inv(poses)          # [N, 4, 4]

    # 取前 3x4，按行展开成 12 个数
    poses_3x4 = poses[:, :3, :]              # [N, 3, 4]
    poses_flat = poses_3x4.reshape(poses_3x4.shape[0], -1)  # [N, 12]

    # 写入 txt，一行一帧
    with open(path, 'w') as f:
        for i in range(poses_flat.shape[0]):
            line = ' '.join(f'{v:.12e}' for v in poses_flat[i])
            f.write(line + '\n')




from scipy.spatial.transform import Rotation as R

def save_tum_txt(extrinsic_estimated, timestamps, out_txt, invert_pose=False):
    """
    extrinsic_estimated: torch.Tensor/np.ndarray, shape (N,4,4)
    timestamps: list/np.ndarray/torch.Tensor, length N
    out_txt: output .txt/.tum path
    invert_pose: 如果你的pose是 T_c_w 而你要写成 T_w_c，则设 True
    """
    if isinstance(extrinsic_estimated, torch.Tensor):
        poses = extrinsic_estimated.detach().cpu().numpy()
    else:
        poses = np.asarray(extrinsic_estimated)

    if isinstance(timestamps, torch.Tensor):
        ts = timestamps.detach().cpu().numpy()
    else:
        ts = np.asarray(timestamps)

    assert poses.ndim == 3 and poses.shape[1:] == (4, 4)
    assert len(ts) == poses.shape[0]

    with open(out_txt, "w", encoding="utf-8") as f:
        for i in range(poses.shape[0]):
            pose = poses[i].astype(np.float64)

            if invert_pose:
                pose = np.linalg.inv(pose)

            t = pose[:3, 3]
            R_wc = pose[:3, :3]

            qx, qy, qz, qw = R.from_matrix(R_wc).as_quat()  # (x,y,z,w)

            # 时间戳写成 float；格式化可按需调整
            timestamp = float(ts[i])
            line = f"{timestamp:.6f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n"
            f.write(line)