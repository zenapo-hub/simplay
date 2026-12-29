"""Offline POC 1.41 diagnostic; does not participate in transcription."""

import json
import os
from pathlib import Path
from statistics import median

import librosa
import numpy as np

from app.config import MelodyConfig
from app.melody import track_pitch


CASES = {
    "FALSE": {
        "cd545f3a-bdee-4d82-ab79-38713a69d5fa": (1.347, 3.715, 3.808, 3.924),
        "6d2300fe-88b3-4eb5-87eb-259ed7246c3c": (2.055, 4.005),
    },
    "TRUE": {"0385e385-1f50-4775-af49-a3a6b013e9a9": (1.416, 2.577, 3.553, 4.505, 6.153, 6.351)},
}
DATA = Path(os.getenv("LOCAL_TEST_DATA", "/app/data/local-tests/web"))
NEAR = 0.25  # Context interpretation aid only; not a proposed production threshold.


def accepted(frames, start, end):
    return [f for f in frames if start <= f.time_seconds < end and f.midi is not None and f.voiced_probability >= 0.6]


def pitch_median(frames):
    return round(float(median(f.midi for f in frames)), 3) if frames else None


def report_case(label, request, boundary, frames, notes):
    index = next(i for i, note in enumerate(notes) if abs(note["start"] - boundary) < 0.002)
    before, after = notes[index - 1], notes[index]
    previous = notes[index - 2] if index >= 2 else None
    following = notes[index + 1] if index + 1 < len(notes) else None
    short_before = accepted(frames, boundary - 0.2, boundary)
    short_after = accepted(frames, boundary, boundary + 0.2)
    long_before = accepted(frames, boundary - 0.5, boundary)
    long_after = accepted(frames, boundary, boundary + 0.5)
    old, new = pitch_median(short_before), pitch_median(short_after)
    long_old, long_new = pitch_median(long_before), pitch_median(long_after)
    returns = bool(old is not None and any(abs(f.midi - old) <= NEAR for f in accepted(frames, boundary + 0.1, boundary + 0.5)))
    persistence = round(sum(abs(f.midi - new) <= NEAR for f in long_after) * 256 / 22050, 3) if new is not None else 0
    direction = None if previous is None or following is None else (after["pitch"] - before["pitch"], following["pitch"] - after["pitch"])
    if returns:
        shape = "transient excursion"
    elif direction and direction[0] and direction[1] and (direction[0] > 0) == (direction[1] > 0):
        shape = "continuing melodic movement"
    elif persistence >= 0.25:
        shape = "stable step"
    else:
        shape = "unclear"
    # Conservative, interpretable evidence only: return favors a false split;
    # a persistent non-returning step with directional continuation favors true.
    if returns and abs((long_new or 0) - (long_old or 0)) <= 0.75:
        predicted = "FALSE_SPLIT"
    elif not returns and persistence >= 0.25 and shape in {"stable step", "continuing melodic movement"}:
        predicted = "TRUE_TRANSITION"
    else:
        predicted = "AMBIGUOUS"
    return {
        "LABEL": label, "REQUEST": request, "BOUNDARY": boundary,
        "LOCAL MIDI BEFORE/AFTER": f'{before["pitch"]}->{after["pitch"]}',
        "LONG-CONTEXT PITCH BEFORE/AFTER": f"{long_old}->{long_new}",
        "PREVIOUS EVENT MIDI": previous["pitch"] if previous else None,
        "NEXT EVENT MIDI": following["pitch"] if following else None,
        "POST-PITCH PERSISTENCE": persistence,
        "RETURNS TO OLD PITCH": returns,
        "TRAJECTORY SHAPE": shape,
        "SEQUENCE EVIDENCE": f"local={old}->{new}; direction={direction}",
        "PREDICTED": predicted,
    }


def main():
    config = MelodyConfig.from_environment()
    rows = []
    for label, requests in CASES.items():
        for request, boundaries in requests.items():
            audio, _ = librosa.load(DATA / request / "normalized.wav", sr=config.sample_rate, mono=True)
            frames = track_pitch(audio, config)
            notes = json.loads((DATA / request / "timeline.json").read_text())["notes"]
            rows.extend(report_case(label, request, boundary, frames, notes) for boundary in boundaries)
    print(json.dumps(rows, indent=2))
    for label in CASES:
        group = [row for row in rows if row["LABEL"] == label]
        expected = "FALSE_SPLIT" if label == "FALSE" else "TRUE_TRANSITION"
        print(label, {"correctly_identified": sum(r["PREDICTED"] == expected for r in group), "incorrectly_identified": sum(r["PREDICTED"] not in {expected, "AMBIGUOUS"} for r in group), "ambiguous": sum(r["PREDICTED"] == "AMBIGUOUS" for r in group)})


if __name__ == "__main__":
    main()
