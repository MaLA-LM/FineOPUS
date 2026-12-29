from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


def global_token_mean_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Marian `ce-mean-words` equivalent under DDP.

    DDP averages gradients across ranks. Scaling each local token-summed loss by
    world_size/global_target_tokens therefore produces the gradient of the loss
    summed over all target tokens and divided by the global token count.
    """
    local_sum = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
        label_smoothing=label_smoothing,
    )
    local_tokens = labels.ne(-100).sum(dtype=torch.int64)
    global_tokens = local_tokens.detach().clone()
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
    if global_tokens.item() <= 0:
        raise ValueError("Batch has no target tokens")
    denominator = global_tokens.to(dtype=local_sum.dtype)
    backward_loss = local_sum * world_size / denominator

    global_sum = local_sum.detach().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
    logged_mean = global_sum / denominator
    return backward_loss, logged_mean, global_tokens
