"""Local patch correspondences in a CogVideoX transformer block."""

import torch
import torch.nn.functional as F


def flow(tokens, height, width, *, hard):
    """Return [frame pairs, patches, 2] displacements in (x, y) order."""
    features = F.normalize(tokens.float(), dim=-1)
    frames = features.reshape(-1, height, width, tokens.shape[-1]).movedim(-1, 1)
    axis = torch.arange(-4, 5, device=tokens.device, dtype=torch.float32)
    offsets = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(81, 2)
    padded = F.pad(frames, (4, 4, 4, 4))
    windows = padded.unfold(2, 9, 1).unfold(3, 9, 1)
    result = []
    for source in frames:
        for target in windows:
            scores = (source[..., None, None] * target).sum(0).reshape(-1, 81)
            if hard:
                result.append(offsets[scores.argmax(-1)])
            else:
                weights = (4 * scores).softmax(-1)
                result.append((weights[..., None] * offsets).sum(-2))
    return torch.stack(result)


def motion_cost(current, reference):
    moving = reference.ne(0).any(-1)
    if moving.any():
        return F.mse_loss(current[moving], reference[moving])
    return F.mse_loss(current, reference)
