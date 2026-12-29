"""Experimental TRAIN-only loss balancing for sparse same-pitch attacks.

The repeated mask comes from training annotations, never inference. Balancing
redistributes the existing positive mass; it does not raise every onset weight
or change background penalties, targets, pitch prediction, or decoding.
"""

import torch
from torch.nn import functional as F


def repeated_balanced_onset_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    repeated_mask: torch.Tensor,
    *,
    pos_weight: float = 10.0,
) -> torch.Tensor:
    """Give repeated and other positive frames equal mass when both exist.

    Targets must be binary single-frame onsets. If either positive group is
    absent, use ordinary weighted BCE. Empty recordings are invalid inputs.
    """
    if logits.ndim != 1 or not logits.numel() or targets.shape != logits.shape or repeated_mask.shape != logits.shape:
        raise ValueError("logits, targets and repeated_mask must be equal nonempty vectors")
    if repeated_mask.dtype != torch.bool:
        raise ValueError("repeated_mask must be boolean")
    if not bool(((targets == 0) | (targets == 1)).all()):
        raise ValueError("repeated balancing requires binary single-frame onset targets")
    positive = targets == 1
    if bool((repeated_mask & ~positive).any()):
        raise ValueError("repeated attacks must be positive onset targets")
    if not 0 < pos_weight < float("inf"):
        raise ValueError("pos_weight must be finite and positive")
    repeated = int(repeated_mask.sum())
    other = int(positive.sum()) - repeated
    weights = torch.full_like(logits, pos_weight)
    if repeated and other:
        count = repeated + other
        weights[repeated_mask] *= count / (2 * repeated)
        weights[positive & ~repeated_mask] *= count / (2 * other)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights)
