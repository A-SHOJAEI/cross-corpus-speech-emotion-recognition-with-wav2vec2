"""Loss functions and model components."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance.

    Focal Loss reduces the loss for well-classified examples and focuses
    training on hard, misclassified examples.
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: [B, C] raw logits
            targets: [B] class indices
        """
        num_classes = logits.shape[1]

        # Apply label smoothing
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            smooth_targets = F.one_hot(targets, num_classes).float()

        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - probs) ** self.gamma

        # Class weights
        if self.weight is not None:
            class_weight = self.weight[targets].unsqueeze(1)
            focal_weight = focal_weight * class_weight

        loss = -focal_weight * smooth_targets * log_probs
        return loss.sum(dim=1).mean()
