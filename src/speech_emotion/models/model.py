"""Wav2Vec2 emotion classification model."""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Config


class Wav2Vec2EmotionClassifier(nn.Module):
    """Wav2Vec2 backbone with classification head for emotion recognition."""

    def __init__(
        self,
        backbone_name: str = "facebook/wav2vec2-base",
        num_classes: int = 6,
        hidden_dim: int = 768,
        classifier_hidden: int = 256,
        dropout: float = 0.1,
        freeze_cnn: bool = True,
    ):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(backbone_name)
        self.hidden_dim = hidden_dim

        # Freeze CNN feature encoder
        if freeze_cnn:
            for param in self.wav2vec2.feature_extractor.parameters():
                param.requires_grad = False

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes),
        )

        # Weighted pooling
        self.pool_weights = nn.Parameter(torch.ones(1, 1, 1))

    def freeze_transformer(self):
        """Freeze transformer encoder layers."""
        for param in self.wav2vec2.encoder.parameters():
            param.requires_grad = False

    def unfreeze_transformer(self):
        """Unfreeze transformer encoder layers."""
        for param in self.wav2vec2.encoder.parameters():
            param.requires_grad = True

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor = None):
        """Forward pass.

        Args:
            input_values: Raw waveform tensor [B, T]
            attention_mask: Optional mask [B, T]

        Returns:
            logits: Class logits [B, num_classes]
        """
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )

        hidden_states = outputs.last_hidden_state  # [B, T', H]

        # Attention-weighted mean pooling
        weights = torch.softmax(self.pool_weights.expand_as(hidden_states[:, :, :1]), dim=1)
        pooled = (hidden_states * weights).sum(dim=1)  # [B, H]

        logits = self.classifier(pooled)
        return logits

    def get_backbone_params(self):
        """Get backbone parameters for differential learning rate."""
        return list(self.wav2vec2.parameters())

    def get_head_params(self):
        """Get classification head parameters."""
        return list(self.classifier.parameters()) + [self.pool_weights]
