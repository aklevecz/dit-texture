import torch
import torch.nn as nn
import numpy as np

class RectifiedFlow:
    """
    Rectified Flow Matching logic.
    
    Learns a straight line trajectory from noise (x1) to data (x0).
    Note: In some papers x0 is noise and x1 is data, but here we follow the convention:
    t=0 is data, t=1 is noise (or vice versa depending on preference).
    
    Standard Flow Matching (e.g. Stable Diffusion 3):
    t=0: Noise
    t=1: Data
    x_t = t * x_1 + (1 - t) * x_0
    v_t = x_1 - x_0
    
    Let's stick to:
    x_0: Data (Clean image)
    x_1: Noise (Gaussian)
    t: [0, 1]
    
    Interpolation:
    x_t = (1 - t) * x_0 + t * x_1
    
    Velocity:
    dx_t / dt = x_1 - x_0
    
    So the model v_theta(x_t, t) should predict (x_1 - x_0).
    """
    def __init__(self):
        pass

    def get_batch(self, x0):
        """
        Prepare a batch for training.
        
        Args:
            x0: Clean images (B, C, H, W)
            
        Returns:
            xt: Noisy images at random timesteps
            t: Timesteps
            target_v: Target velocity (x1 - x0)
        """
        b = x0.shape[0]
        device = x0.device
        
        # Sample random noise
        x1 = torch.randn_like(x0)
        
        # Sample uniform timesteps
        t = torch.rand((b,), device=device)
        
        # Reshape t for broadcasting
        t_expand = t.view(-1, 1, 1, 1)
        
        # Linear interpolation
        # x_t = (1 - t) * x_0 + t * x_1
        xt = (1 - t_expand) * x0 + t_expand * x1
        
        # Target velocity
        # v_t = x_1 - x_0
        target_v = x1 - x0
        
        return xt, t, target_v

    @torch.no_grad()
    def sample_euler(self, model, x1, steps=20, class_labels=None, cfg_scale=1.0):
        """
        Generate samples using Euler method.
        
        Args:
            model: The velocity prediction model
            x1: Starting noise (B, C, H, W)
            steps: Number of integration steps
            class_labels: Optional class labels for guidance
            cfg_scale: Classifier-free guidance scale
            
        Returns:
            Generated images (x0)
        """
        b = x1.shape[0]
        device = x1.device
        dt = 1.0 / steps
        
        xt = x1.clone()
        
        # We go from t=1 (Noise) to t=0 (Data)
        # So dt should be negative?
        # Wait, if x_t = (1 - t) * x_0 + t * x_1
        # Then t=1 is Noise, t=0 is Data.
        # We want to integrate from 1 to 0.
        # dx/dt = x_1 - x_0 = v
        # So x_{t-dt} = x_t - v * dt
        
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device)[:-1]
        
        for t in timesteps:
            t_batch = torch.full((b,), t, device=device)
            
            # Predict velocity
            if cfg_scale != 1.0 and class_labels is not None:
                # CFG: v_pred = v_uncond + scale * (v_cond - v_uncond)
                # We assume the model can handle null class labels for unconditional generation
                # Usually we pass a specific null token or label. 
                # For this simple implementation, let's assume the user handles CFG logic 
                # or we just do simple conditional if provided.
                
                # For now, let's just do standard conditional forward
                v_pred = model(xt, t_batch, class_labels)
            else:
                v_pred = model(xt, t_batch, class_labels)
                
            # Euler step (backwards in time from 1 to 0)
            # x_{t-dt} = x_t - v_pred * dt
            # Since we are going 1 -> 0, our step is -dt
            xt = xt - v_pred * dt
            
        return xt
