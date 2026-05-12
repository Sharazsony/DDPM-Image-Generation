"""Diffusion process for DDPM"""

import torch
import torch.nn as nn


class DiffusionSchedule:
    """Diffusion schedule for forward and reverse process"""
    
    def __init__(self, timesteps, beta_start=1e-4, beta_end=0.02, device='cpu'):
        """
        Args:
            timesteps: Number of diffusion steps
            beta_start: Initial noise variance
            beta_end: Final noise variance
            device: Device to store tensors on
        """
        self.timesteps = timesteps
        self.device = device
        
        # Linear schedule for beta
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_hat = torch.cumprod(self.alphas, dim=0)
        
        # Precompute square roots for efficiency
        self.sqrt_alpha_hat = torch.sqrt(self.alpha_hat)
        self.sqrt_one_minus_alpha_hat = torch.sqrt(1.0 - self.alpha_hat)
        
        # Posterior variance for reverse process
        alpha_hat_prev = torch.cat([torch.tensor([1.0], device=device), self.alpha_hat[:-1]], dim=0)
        self.posterior_variance = self.betas * (1.0 - alpha_hat_prev) / (1.0 - self.alpha_hat)
    
    def extract(self, arr, t, x_shape):
        """Extract values from array at timestep t and reshape for broadcasting"""
        out = arr.gather(0, t)
        return out.view(-1, 1, 1, 1).expand(x_shape)
    
    def q_sample(self, x0, t, noise=None):
        """
        Forward diffusion process: add noise to x0
        
        x_t = sqrt(alpha_hat_t) * x0 + sqrt(1 - alpha_hat_t) * noise
        
        Args:
            x0: Original image
            t: Timestep tensor
            noise: Optional noise (if None, sampled from standard normal)
        
        Returns:
            x_t: Noisy image
            noise: The noise used
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alpha_hat_t = self.extract(self.sqrt_alpha_hat, t, x0.shape)
        sqrt_one_minus_alpha_hat_t = self.extract(self.sqrt_one_minus_alpha_hat, t, x0.shape)
        
        x_t = sqrt_alpha_hat_t * x0 + sqrt_one_minus_alpha_hat_t * noise
        return x_t, noise
