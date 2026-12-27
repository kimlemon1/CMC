"""Stochastic DDIM with velocity prediction and eta = 1."""

import torch


class Schedule:
    def __init__(self, scheduler, device):
        scheduler.set_timesteps(50, device=device)
        self.times = scheduler.timesteps
        self.alpha = scheduler.alphas_cumprod.to(device)
        self.stride = scheduler.config.num_train_timesteps // 50
        self.final_alpha = torch.tensor(0.999, dtype=torch.float32, device=device)

    def transition(self, x, velocity, t):
        """Return the deterministic mean and noise scale for one or many steps."""
        prev = t - self.stride
        a = self.alpha[t].reshape(-1, 1, 1, 1, 1)
        # The original variance uses a float32 boundary, the mean uses alpha precision.
        previous = self.alpha[prev.clamp_min(0)]
        b = torch.where(prev >= 0, previous, self.final_alpha).reshape_as(a)
        sigma = ((1 - b) / (1 - a) * (1 - a / b)).sqrt()
        b = torch.where(prev >= 0, previous, 0.999).reshape_as(a)
        clean = a.sqrt() * x - (1 - a).sqrt() * velocity
        noise = a.sqrt() * velocity + (1 - a).sqrt() * x
        residual = 1 - b - sigma.square()
        mean = b.sqrt() * clean + residual.sign() * residual.abs().sqrt() * noise
        return mean, sigma
