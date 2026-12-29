import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.hum_training import digest, read_recordings
from app.models import PitchFrame


def test_reprocessed_copies_of_one_hum_cannot_cross_training_splits(tmp_path: Path):
    recording = tmp_path / "original"
    recording.mkdir()
    audio = np.sin(2*np.pi*261.63*np.arange(4800)/16000)*.1
    sf.write(recording / "normalized.wav", audio, 16000)
    frames = [PitchFrame(time_seconds=i*.01, frequency_hz=261.63, midi=60.,
                         voiced=True, voiced_probability=.95, rms=.1).model_dump()
              for i in range(30)]
    (recording / "pitch-frames.json").write_text(json.dumps(frames))
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([{"pitch":60, "start":0., "end":.3}]))
    entries = [
        {"id":identifier, "split":split, "recording":"original", "labels":"labels.json",
         "audio_sha256":digest(recording / "normalized.wav"), "labels_sha256":digest(labels)}
        for identifier, split in [("first-upload","train"), ("reprocessed-upload","dev")]
    ]
    with pytest.raises(ValueError, match="Duplicate audio"):
        read_recordings({"records":entries}, tmp_path)


def test_stretch_augmentation_moves_attack_targets_with_audio():
    from types import SimpleNamespace
    import torch
    from app.hum_training import augmented_views

    audio = np.zeros(16000, dtype=np.float32)
    audio[7900:8100] = np.sin(2*np.pi*220*np.arange(200)/16000)*.2
    record = SimpleNamespace(audio=audio, sample_rate=16000,
                             features=torch.zeros(1, 2, 48, 101),
                             onset_targets=torch.zeros(1, 101),
                             reference=[{"start": .5, "end": .7}])
    views = augmented_views(record)
    for (features, targets), rate in zip(views[1:3], (.85, 1.15)):
        assert features.shape[-1] == targets.shape[-1]
        assert abs(float(targets.argmax())*.01 - .5/rate) <= .01


def test_external_evaluation_rejects_modified_audio(tmp_path):
    from app.hum_training import read_external
    (tmp_path / "audio.wav").write_bytes(b"modified")
    manifest = {"external_evaluation": [{"id": "public", "audio": "audio.wav", "audio_sha256": "original"}]}
    with pytest.raises(ValueError, match="External audio changed"):
        read_external(manifest, tmp_path)
