"""Basic tests for the speech emotion recognition model."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from speech_emotion.models.model import Wav2Vec2EmotionClassifier
from speech_emotion.models.components import FocalLoss


def test_model_forward():
    """Test model forward pass with dummy input."""
    model = Wav2Vec2EmotionClassifier(
        backbone_name="facebook/wav2vec2-base",
        num_classes=6,
    )
    model.eval()

    batch_size = 2
    seq_len = 16000 * 3  # 3 seconds at 16kHz
    x = torch.randn(batch_size, seq_len)

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (batch_size, 6)


def test_focal_loss():
    """Test focal loss computation."""
    criterion = FocalLoss(gamma=2.0, label_smoothing=0.05)
    logits = torch.randn(8, 6)
    targets = torch.randint(0, 6, (8,))
    loss = criterion(logits, targets)
    assert loss.shape == ()
    assert loss.item() > 0


def test_model_freeze_unfreeze():
    """Test freezing/unfreezing transformer layers."""
    model = Wav2Vec2EmotionClassifier(
        backbone_name="facebook/wav2vec2-base",
        num_classes=6,
    )

    model.freeze_transformer()
    for p in model.wav2vec2.encoder.parameters():
        assert not p.requires_grad

    model.unfreeze_transformer()
    for p in model.wav2vec2.encoder.parameters():
        assert p.requires_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
