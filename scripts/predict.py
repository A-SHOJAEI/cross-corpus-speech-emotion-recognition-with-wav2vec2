"""Run inference on a single audio file."""

import argparse
import sys
from pathlib import Path

import torch
import torchaudio

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from speech_emotion.utils.config import load_config
from speech_emotion.models.model import Wav2Vec2EmotionClassifier
from speech_emotion.data.preprocessing import UNIFIED_EMOTIONS


def predict(audio_path: str, checkpoint_path: str, config_path: str = None):
    """Predict emotion from an audio file."""
    config = load_config(config_path or str(project_root / "configs" / "default.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = Wav2Vec2EmotionClassifier(
        backbone_name=config.model.backbone,
        num_classes=config.data.num_classes,
        hidden_dim=config.model.hidden_dim,
        classifier_hidden=config.model.classifier_hidden,
        dropout=config.model.dropout,
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != config.data.sample_rate:
        resampler = torchaudio.transforms.Resample(sr, config.data.sample_rate)
        waveform = resampler(waveform)
    waveform = waveform.squeeze(0)

    # Pad/truncate
    max_len = int(config.data.max_duration * config.data.sample_rate)
    if waveform.shape[0] > max_len:
        waveform = waveform[:max_len]
    elif waveform.shape[0] < max_len:
        waveform = torch.nn.functional.pad(waveform, (0, max_len - waveform.shape[0]))

    # Predict
    with torch.no_grad():
        logits = model(waveform.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1).squeeze().cpu()

    # Results
    pred_idx = probs.argmax().item()
    print(f"\nPredicted emotion: {UNIFIED_EMOTIONS[pred_idx]} ({probs[pred_idx]:.3f})")
    print("\nAll probabilities:")
    for i, emotion in enumerate(UNIFIED_EMOTIONS):
        bar = "#" * int(probs[i] * 40)
        print(f"  {emotion:<10} {probs[i]:.3f} {bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict emotion from audio")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--config", default=None, help="Config YAML path")
    args = parser.parse_args()
    predict(args.audio_path, args.checkpoint, args.config)
