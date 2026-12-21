import torch


def sample_z(size, generator, device, dtype, rademacher):
    """Probe direction: +-1 (int8) if rademacher, else N(0, 1) in `dtype`."""
    if rademacher:
        z = torch.randint(0, 2, size, generator=generator, device=device, dtype=torch.int8)
        return z.mul_(2).sub_(1)
    return torch.randn(size, generator=generator, device=device, dtype=dtype)


def sample_scalar_z(generator, device, rademacher):
    """One scalar draw, used for the per-layer γ scales."""
    if rademacher:
        return torch.randint(0, 2, (1,), generator=generator, device=device).mul_(2).sub_(1).item()
    return torch.randn(1, generator=generator, device=device).item()
