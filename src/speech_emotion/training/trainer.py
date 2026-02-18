"""Training loop for speech emotion recognition."""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from speech_emotion.models.model import Wav2Vec2EmotionClassifier
from speech_emotion.models.components import FocalLoss


class Trainer:
    """Training manager for speech emotion classification."""

    def __init__(self, config, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.scaler = GradScaler(enabled=config.training.amp)

    def build_model(self) -> Wav2Vec2EmotionClassifier:
        """Initialize model."""
        model = Wav2Vec2EmotionClassifier(
            backbone_name=self.config.model.backbone,
            num_classes=self.config.data.num_classes,
            hidden_dim=self.config.model.hidden_dim,
            classifier_hidden=self.config.model.classifier_hidden,
            dropout=self.config.model.dropout,
            freeze_cnn=self.config.model.freeze_cnn,
        )
        return model.to(self.device)

    def build_optimizer(self, model: Wav2Vec2EmotionClassifier) -> AdamW:
        """Create optimizer with differential learning rates."""
        param_groups = [
            {"params": model.get_backbone_params(), "lr": self.config.training.backbone_lr},
            {"params": model.get_head_params(), "lr": self.config.training.head_lr},
        ]
        return AdamW(param_groups, weight_decay=self.config.training.weight_decay)

    def build_scheduler(self, optimizer: AdamW, num_training_steps: int):
        """Create learning rate scheduler with warmup."""
        warmup_steps = int(num_training_steps * self.config.training.warmup_ratio)
        warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(optimizer, T_max=num_training_steps - warmup_steps)
        return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])

    def train(
        self,
        model: Wav2Vec2EmotionClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        class_weights: Optional[torch.Tensor] = None,
        experiment_name: str = "default",
    ) -> Dict:
        """Full training loop.

        Returns:
            Dict with training history and best metrics.
        """
        optimizer = self.build_optimizer(model)
        total_steps = len(train_loader) * self.config.training.epochs
        scheduler = self.build_scheduler(optimizer, total_steps)

        criterion = FocalLoss(
            gamma=self.config.training.focal_loss_gamma,
            label_smoothing=self.config.training.label_smoothing,
            weight=class_weights.to(self.device) if class_weights is not None else None,
        )

        # Freeze transformer initially
        model.freeze_transformer()

        best_val_f1 = 0.0
        best_state = None
        history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": []}

        for epoch in range(self.config.training.epochs):
            # Unfreeze transformer after warmup epochs
            if epoch == self.config.model.freeze_transformer_epochs:
                model.unfreeze_transformer()
                print(f"  [Epoch {epoch}] Unfreezing transformer encoder")

            # Train
            train_loss = self._train_epoch(model, train_loader, criterion, optimizer, scheduler)

            # Validate
            val_metrics = self._validate(model, val_loader, criterion)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["val_f1"].append(val_metrics["weighted_f1"])
            history["val_acc"].append(val_metrics["accuracy"])

            print(
                f"  Epoch {epoch+1}/{self.config.training.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val F1: {val_metrics['weighted_f1']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f}"
            )

            if val_metrics["weighted_f1"] > best_val_f1:
                best_val_f1 = val_metrics["weighted_f1"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Restore best model
        if best_state is not None:
            model.load_state_dict(best_state)

        return {
            "history": history,
            "best_val_f1": best_val_f1,
        }

    def _train_epoch(self, model, loader, criterion, optimizer, scheduler) -> float:
        """Single training epoch."""
        model.train()
        total_loss = 0.0
        n_batches = 0

        for waveforms, labels in loader:
            waveforms = waveforms.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()

            with autocast("cuda", enabled=self.config.training.amp):
                logits = model(waveforms)
                loss = criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), self.config.training.gradient_clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(self, model, loader, criterion) -> Dict:
        """Validation pass."""
        model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        n_batches = 0

        for waveforms, labels in loader:
            waveforms = waveforms.to(self.device)
            labels = labels.to(self.device)

            with autocast("cuda", enabled=self.config.training.amp):
                logits = model(waveforms)
                loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss += loss.item()
            n_batches += 1

        from sklearn.metrics import f1_score, accuracy_score

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        return {
            "loss": total_loss / max(n_batches, 1),
            "weighted_f1": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
            "accuracy": accuracy_score(all_labels, all_preds),
            "predictions": all_preds,
            "labels": all_labels,
        }
