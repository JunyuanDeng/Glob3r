import torch

def project_to_SO3_torch(R: torch.Tensor) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(R)
    V = Vh.transpose(-2, -1)
    R_proj = U @ V.transpose(-2, -1)

    det = torch.linalg.det(R_proj)
    mask = det < 0
    if mask.any():
        U[mask, :, -1] *= -1
        R_proj = U @ V.transpose(-2, -1)

    return R_proj
