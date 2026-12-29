"""Frozen, offline-only POC 1.42 Rule B gap-bridge diagnostic."""
import argparse
import json
from pathlib import Path
from statistics import median

import librosa
import numpy as np
import soundfile as sf

from app.config import MelodyConfig
from app.melody import track_pitch

DATA = Path("/app/data/local-tests/web")
MAX_GAP_SECONDS = 0.250
MAX_PITCH_DELTA = 1


def render(notes, duration, path, sr):
    samples = np.zeros(round(duration * sr), dtype=np.float32)
    for note in notes:
        start, end = round(note["start"] * sr), round(note["end"] * sr)
        time = np.arange(max(0, end - start)) / sr
        samples[start:end] += .15 * np.sin(2 * np.pi * librosa.midi_to_hz(note["pitch"]) * time)
    sf.write(path, samples, sr, subtype="PCM_16")


def accepted(frames, start, end, config):
    return [f for f in frames if start <= f.time_seconds <= end and f.midi is not None and f.voiced_probability >= config.voiced_probability_threshold]


def bridge(request_id):
    root = DATA / request_id
    timeline = json.loads((root / "timeline.json").read_text())
    notes = timeline["notes"]
    config = MelodyConfig.from_environment()
    audio, sr = librosa.load(root / "normalized.wav", sr=config.sample_rate, mono=True)
    frames = track_pitch(audio, config)
    output, bridges = [], []
    for note in notes:
        if not output:
            output.append(dict(note))
            continue
        prior = output[-1]
        gap_start, gap_end = prior["end"], note["start"]
        gap = gap_end - gap_start
        gap_frames = accepted(frames, gap_start, gap_end, config)
        all_gap_frames = [f for f in frames if gap_start <= f.time_seconds <= gap_end]
        rms = [f.rms for f in all_gap_frames]
        qualifies = (gap > 0 and gap <= MAX_GAP_SECONDS and abs(prior["pitch"] - note["pitch"]) <= MAX_PITCH_DELTA and bool(gap_frames) and bool(rms) and min(rms) > 0)
        if not qualifies:
            output.append(dict(note))
            continue
        pitch_before, pitch_after = prior["pitch"], note["pitch"]
        span = accepted(frames, prior["start"], note["end"], config)
        prior["end"] = note["end"]
        prior["pitch"] = float(round(median(f.midi for f in span))) if span else prior["pitch"]
        before = max((f for f in frames if f.time_seconds < gap_start), key=lambda f: f.time_seconds)
        after = min((f for f in frames if f.time_seconds > gap_end), key=lambda f: f.time_seconds)
        bridges.append({"rule": "B", "gap_start": gap_start, "gap_end": gap_end, "gap_seconds": gap, "pitch_before": pitch_before, "pitch_after": pitch_after, "accepted_voiced_frames_inside_gap": len(gap_frames), "gap_rms_min": min(rms), "gap_rms_median": float(median(rms)), "rms_before": before.rms, "rms_after": after.rms})
    out = root / "rule-b-gap-bridge-diagnostic"
    out.mkdir(exist_ok=True)
    current = {**timeline, "notes": notes}
    result = {**timeline, "notes": output}
    (out / "current-timeline.json").write_text(json.dumps(current, indent=2))
    (out / "rule-b-timeline.json").write_text(json.dumps(result, indent=2))
    render(notes, timeline["duration_seconds"], out / "current.wav", config.sample_rate)
    render(output, timeline["duration_seconds"], out / "rule-b.wav", config.sample_rate)
    diagnostic = {"request_id": request_id, "current_event_count": len(notes), "rule_b_event_count": len(output), "current_sequence": [n["pitch"] for n in notes], "rule_b_sequence": [n["pitch"] for n in output], "bridged_gaps": bridges}
    (out / "rule-b-diagnostic.json").write_text(json.dumps(diagnostic, indent=2))
    return diagnostic


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request_ids", nargs="+")
    for request_id in parser.parse_args().request_ids:
        print(json.dumps(bridge(request_id), indent=2))
