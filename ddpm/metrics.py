"""Evaluation metrics for DDPM"""

import numpy as np
from ddpm.utils import denorm

try:
    from skimage.metrics import structural_similarity as ssim_func
except ImportError:
    ssim_func = None


def compute_psnr(img1, img2, max_val=1.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR)
    
    Args:
        img1: First image (numpy array) [H, W, C] in [0, 1]
        img2: Second image (numpy array) [H, W, C] in [0, 1]
        max_val: Maximum pixel value
    
    Returns:
        PSNR score in dB
    """
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    mse_val = np.mean((img1 - img2) ** 2)
    
    if mse_val == 0:
        return 100.0
    
    return 20 * np.log10(max_val / np.sqrt(mse_val))


def compute_ssim(img1, img2):
    """
    Compute Structural Similarity Index (SSIM)
    
    Args:
        img1: First image (numpy array) [H, W, C] in [0, 1]
        img2: Second image (numpy array) [H, W, C] in [0, 1]
    
    Returns:
        SSIM score in [0, 1]
    """
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    if ssim_func is not None:
        # Use scikit-image's SSIM
        return ssim_func(img1, img2, channel_axis=2, data_range=1.0)
    else:
        # Fallback: simple SSIM approximation
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        mu1, mu2 = img1.mean(), img2.mean()
        var1, var2 = img1.var(), img2.var()
        cov12 = ((img1 - mu1) * (img2 - mu2)).mean()
        
        numerator = (2 * mu1 * mu2 + c1) * (2 * cov12 + c2)
        denominator = (mu1**2 + mu2**2 + c1) * (var1 + var2 + c2)
        
        return numerator / (denominator + 1e-8)


def compute_metrics(img1, img2):
    """
    Compute both PSNR and SSIM
    
    Args:
        img1: Tensor [B, C, H, W] or [C, H, W]
        img2: Tensor [B, C, H, W] or [C, H, W]
    
    Returns:
        Dictionary with 'psnr' and 'ssim' keys
    """
    # Convert to numpy
    img1_np = denorm(img1[0] if img1.dim() == 4 else img1).permute(1, 2, 0).numpy()
    img2_np = denorm(img2[0] if img2.dim() == 4 else img2).permute(1, 2, 0).numpy()
    
    psnr = compute_psnr(img1_np, img2_np)
    ssim = compute_ssim(img1_np, img2_np)
    
    return {'psnr': psnr, 'ssim': ssim}
