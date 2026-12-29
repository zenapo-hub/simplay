"""Reproducible personal-hum training with audio-level splits and promotion gates."""
import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import shutil

import pretty_midi
import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import find_peaks
from torch import nn

from app import hum_melody, hum_neural
from app.humtrans_metrics import NoteEvent, _one_to_one_matches


@dataclass
class Recording:
    identifier: str
    split: str
    audio: np.ndarray
    sample_rate: int
    frames: list
    notes: list
    features: torch.Tensor
    onset_targets: torch.Tensor
    pitch_inputs: torch.Tensor
    pitch_targets: torch.Tensor
    pitch_mask: torch.Tensor
    reference: list


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_recordings(manifest, data_root):
    records = []
    hashes = set()
    for entry in manifest["records"]:
        folder = data_root / entry["recording"]
        labels_path = data_root / entry["labels"]
        audio_path = folder / "normalized.wav"
        audio_hash = digest(audio_path)
        frame_path = folder / "pitch-frames.json"
        if entry.get("frames_sha256") and digest(frame_path) != entry["frames_sha256"]:
            raise ValueError(f"Pitch frames changed for {entry['id']}")
        if audio_hash != entry["audio_sha256"] or digest(labels_path) != entry["labels_sha256"]:
            raise ValueError(f"Input hash changed for {entry['id']}")
        if audio_hash in hashes:
            raise ValueError("Duplicate audio would leak across recording-level splits")
        hashes.add(audio_hash)
        audio, sample_rate = sf.read(audio_path)
        if sample_rate != 16000 or audio.ndim != 1:
            raise ValueError("Training recordings must be mono 16 kHz")
        labels = json.loads(labels_path.read_text())
        frames = [hum_melody.PitchFrame(**f) for f in json.loads((folder / "pitch-frames.json").read_text())]
        times = np.array([f.time_seconds for f in frames])
        pitches = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .75
                            else np.nan for f in frames])
        intervals = [(n["start"], n["end"]) for n in labels]
        if not intervals or any(end <= start for start, end in intervals):
            raise ValueError("Labels must have positive durations")
        if any(right[0] < left[1]-.0001 for left, right in zip(intervals, intervals[1:])):
            raise ValueError("Training labels must be monophonic and chronological")
        centers = hum_neural.note_centers(intervals, times, pitches)
        if centers is None:
            raise ValueError(f"Insufficient pitch evidence for {entry['id']}")
        features = hum_neural.audio_features(audio, sample_rate)
        inputs, _ = hum_neural.phase_features(centers, intervals, times, pitches)
        written = np.array([n["pitch"] for n in labels])
        sung_register = written + 12*np.rint((centers-written)/12).astype(int)
        correction = sung_register-np.rint(centers)
        trusted = np.array([n.get("training_valid", True) for n in labels])
        pitch_mask = trusted & (abs(correction) <= 1) & (abs(sung_register-centers) <= 1.5)
        reference = [n for n, keep in zip(labels, trusted) if keep]
        clock = np.arange(features.shape[-1])*.01
        onset_targets = np.max(np.exp(-.5*((clock[:, None]-[n["start"] for n in reference])/.025)**2), axis=1)
        records.append(Recording(
            entry["id"], entry["split"], audio, sample_rate, frames, labels,
            torch.from_numpy(features)[None], torch.tensor(onset_targets, dtype=torch.float32)[None],
            torch.from_numpy(inputs), torch.tensor(np.clip(correction, -1, 1).astype(int)+1),
            torch.from_numpy(pitch_mask), reference))
    splits = {r.split for r in records}
    if splits != {"train", "dev", "regression"}:
        raise ValueError("Manifest needs train, dev, and regression recordings")
    return records


def read_external(manifest, data_root):
    """Licensed comparison material is loaded only for final regression evaluation."""
    records = []
    for entry in manifest.get("external_evaluation", []):
        for field in ("audio", "frames", "midi"):
            if digest(data_root / entry[field]) != entry[field+"_sha256"]:
                raise ValueError(f"External {field} changed for {entry['id']}")
        audio, sr = librosa.load(data_root / entry["audio"], sr=16000)
        frames = [hum_melody.PitchFrame(**f) for f in json.loads((data_root / entry["frames"]).read_text())]
        midi = pretty_midi.PrettyMIDI(str(data_root / entry["midi"]))
        reference = sorted([{"pitch": n.pitch, "start": n.start, "end": n.end}
                            for inst in midi.instruments for n in inst.notes], key=lambda n: n["start"])
        records.append(Recording(entry["id"], "external-regression", audio, sr, frames,
                                 reference, None, None, None, None, None, reference))
    return records


def onset_metrics(reference, predicted):
    expected = [NoteEvent(60, n["start"], n["end"]) for n in reference]
    actual = [NoteEvent(60, float(t), float(t)+.1) for t in predicted]
    matches = _one_to_one_matches(expected, actual, lambda a, b: abs(a.start-b.start) <= .08)
    return {"matched": len(matches), "reference": len(expected), "predicted": len(actual),
            "f1": 2*len(matches)/max(1, len(expected)+len(actual))}


def component_scores(onset, pitch, records, threshold):
    onset.eval()
    pitch.eval()
    result = []
    with torch.inference_mode():
        for r in records:
            probabilities = torch.sigmoid(onset(r.features))[0].numpy()
            attacks = find_peaks(probabilities, height=threshold, distance=14, prominence=.15)[0]*.01
            logits = pitch(r.pitch_inputs)
            valid = r.pitch_mask
            result.append({
                "id": r.identifier, "split": r.split,
                "onsets": onset_metrics(r.reference, attacks),
                "pitch_accuracy": float((logits.argmax(-1)[valid] == r.pitch_targets[valid]).float().mean()),
                "pitch_eligible": int(valid.sum()), "pitch_labels": len(valid),
                "pitch_loss": float(nn.functional.cross_entropy(logits[valid], r.pitch_targets[valid])),
            })
    return result


def augmented_views(record):
    """Deterministic audio views, with attack times scaled alongside duration."""
    views = [(record.features, record.onset_targets)]
    for rate in (.85, 1.15):
        audio = librosa.effects.time_stretch(record.audio, rate=rate)
        features = hum_neural.audio_features(audio, record.sample_rate)
        clock = np.arange(features.shape[-1])*.01
        starts = np.array([n["start"] for n in record.reference])/rate
        targets = np.max(np.exp(-.5*((clock[:, None]-starts)/.025)**2), axis=1)
        views.append((torch.from_numpy(features)[None], torch.tensor(targets, dtype=torch.float32)[None]))
    rng = np.random.default_rng(4401)
    noise = rng.normal(size=len(record.audio))
    scale = np.sqrt(np.mean(record.audio**2))/max(1e-9, np.sqrt(np.mean(noise**2)))
    noisy = record.audio + noise*scale*.1  # 20 dB SNR
    views.append((torch.from_numpy(hum_neural.audio_features(noisy, record.sample_rate))[None],
                  record.onset_targets))
    return views


def train_candidate(records, directory, seed, onset_epochs, pitch_epochs, profile="fresh", views=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = [r for r in records if r.split == "train"]
    dev = [r for r in records if r.split == "dev"]
    onset = (hum_neural.AttackModel() if profile == "fresh" else
             copy.deepcopy(hum_neural.load_adaptive_onset()[0]))
    pitch = copy.deepcopy(hum_neural.load_phase_pitch())
    onset_optimizer = torch.optim.AdamW(onset.parameters(), lr=.002 if profile == "fresh" else .0002)
    pitch_optimizer = torch.optim.AdamW(pitch.parameters(), lr=.0003, weight_decay=.03)
    if profile == "pitch-only":
        onset_epochs = 0
    best_onset_score = -float("inf")
    best_pitch_loss = float("inf")
    history = []
    for epoch in range(max(onset_epochs, pitch_epochs)):
        if epoch < onset_epochs:
            onset.train()
            for r in train:
                options = views[r.identifier] if views else [(r.features, r.onset_targets)]
                augmented, targets = options[int(rng.integers(len(options)))]
                augmented = augmented + torch.randn_like(augmented)*.02
                onset_optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    onset(augmented), targets, pos_weight=torch.tensor(6.))
                loss.backward()
                nn.utils.clip_grad_norm_(onset.parameters(), 1.)
                onset_optimizer.step()
        if epoch < pitch_epochs:
            pitch.train()
            for r in train:
                # Inputs encode relative pitches and phase differences.
                # Small feature noise augments the measured vocal variation.
                x = r.pitch_inputs + torch.randn_like(r.pitch_inputs)*.015
                pitch_optimizer.zero_grad()
                loss = nn.functional.cross_entropy(pitch(x)[r.pitch_mask], r.pitch_targets[r.pitch_mask])
                loss.backward()
                nn.utils.clip_grad_norm_(pitch.parameters(), 1.)
                pitch_optimizer.step()
        if epoch % 10 != 0 and epoch != max(onset_epochs, pitch_epochs)-1:
            continue
        options = []
        for threshold in ((hum_neural.load_adaptive_onset()[1],) if profile == "pitch-only" else (.3, .4, .5, .6, .7)):
            scores = component_scores(onset, pitch, dev, threshold)
            options.append((float(np.mean([s["onsets"]["f1"] for s in scores])), threshold, scores))
        onset_score, threshold, scores = max(options, key=lambda value: (value[0], value[1]))
        pitch_loss = float(np.mean([s["pitch_loss"] for s in scores]))
        if onset_score > best_onset_score:
            best_onset_score = onset_score
            torch.save({"state_dict": onset.state_dict(), "threshold": threshold,
                        "training_keys": [r.identifier for r in train], "seed": seed, "epoch": epoch},
                       directory / "hum-onset-v2.pt")
        if pitch_loss < best_pitch_loss:
            best_pitch_loss = pitch_loss
            torch.save({"state_dict": pitch.state_dict(), "feature_version": "attack-sustain-release/1",
                        "training_ids": [r.identifier for r in train], "seed": seed, "epoch": epoch},
                       directory / "hum-pitch-v3.pt")
        history.append({"epoch": epoch, "dev_onset_f1": onset_score, "dev_pitch_loss": pitch_loss})
        if epoch % 40 == 0:
            print(f"{profile}, seed {seed}, epoch {epoch}, dev onset F1 {onset_score:.3f}, dev pitch loss {pitch_loss:.3f}", flush=True)
    onset.load_state_dict(torch.load(directory / "hum-onset-v2.pt", weights_only=True)["state_dict"])
    pitch.load_state_dict(torch.load(directory / "hum-pitch-v3.pt", weights_only=True)["state_dict"])
    threshold = torch.load(directory / "hum-onset-v2.pt", weights_only=True)["threshold"]
    return component_scores(onset, pitch, records, threshold), history


def edit_distance(expected, actual):
    previous = list(range(len(actual)+1))
    for i, key in enumerate(expected, 1):
        current = [i]
        for j, candidate in enumerate(actual, 1):
            current.append(min(previous[j]+1, current[j-1]+1, previous[j-1]+(key % 12 != candidate % 12)))
        previous = current
    return previous[-1]


def use_assets(directory):
    hum_neural.ASSETS = directory
    for loader in (hum_neural.voice_profile, hum_neural.load_models, hum_neural.load_adaptive_pitch,
                   hum_neural.load_adaptive_onset, hum_neural.load_phase_pitch):
        loader.cache_clear()


def pipeline_scores(records, assets):
    use_assets(assets)
    scores = []
    for r in records:
        strong, possible = hum_melody._articulation_cues(r.audio, r.sample_rate)
        detected = hum_melody.decode_frames(
            r.frames, hum_melody.attack_times(r.audio, r.sample_rate),
            len(r.audio)/r.sample_rate, strong, possible)
        candidate = hum_neural.automatic_notes(r.audio, r.sample_rate, r.frames, detected)
        if candidate is None:
            candidate, arrangement = hum_melody.automatic_piano(detected, r.frames)
            if arrangement is None:
                calibrated = hum_melody.calibrate_piano_tuning(detected, r.frames)
                if calibrated is not None:
                    candidate = calibrated
        expected = [n["pitch"] for n in r.reference]
        scores.append({"id": r.identifier, "split": r.split, "predicted_count": len(candidate),
                       "reference_count": len(expected),
                       "onsets": onset_metrics(r.reference, [n.start_seconds for n in candidate]),
                       "note_name_edit_errors": edit_distance(expected, [n.pitch for n in candidate])})
    return scores


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    manifest = json.loads(args.manifest.read_text())
    records = read_recordings(manifest, args.data_root)
    baseline_assets = hum_neural.ASSETS
    external = read_external(manifest, args.data_root)
    baseline = pipeline_scores(records + external, baseline_assets)
    views = {r.identifier: augmented_views(r) for r in records if r.split == "train"}
    runs = []
    for profile, seed in [(p, seed) for p in args.profiles for seed in args.seeds]:
        directory = output / f"{profile}-seed-{seed}"
        directory.mkdir()
        for source in baseline_assets.glob("hum-*"):
            shutil.copy2(source, directory / source.name)
        use_assets(baseline_assets)
        components, history = train_candidate(records, directory, seed, args.onset_epochs, args.pitch_epochs, profile, views)
        dev = [s for s in components if s["split"] == "dev"]
        selection = (float(np.mean([s["onsets"]["f1"] for s in dev])),
                     -float(np.mean([s["pitch_loss"] for s in dev])))
        runs.append({"profile": profile, "seed": seed, "assets": str(directory), "selection": selection,
                     "components": components, "history": history})
    selected = max(runs, key=lambda r: r["selection"])
    candidate = pipeline_scores(records + external, Path(selected["assets"]))
    regressions = [after["id"] for before, after in zip(baseline, candidate)
                   if after["note_name_edit_errors"] > before["note_name_edit_errors"]]
    timing_regressions = [a["id"] for b, a in zip(baseline, candidate)
                          if a["onsets"]["f1"] + 1e-9 < b["onsets"]["f1"]]
    before_errors = sum(s["note_name_edit_errors"] for s in baseline)
    after_errors = sum(s["note_name_edit_errors"] for s in candidate)
    report = {
        "schema_version": "hum-automated-training/2", "status": "complete",
        "manifest": manifest, "seeds": args.seeds, "runs": runs,
        "selected_profile_by_dev_only": selected["profile"],
        "training_recordings": len(views), "audio_views_per_training_recording": 4,
        "profiles": args.profiles, "external_evaluation_recordings": len(external),
        "selected_seed_by_dev_only": selected["seed"], "selected_assets": selected["assets"],
        "baseline": baseline, "candidate": candidate,
        "gates": {"no_recording_regressed": not regressions,
                  "total_edit_errors_improved": after_errors < before_errors,
                  "regressions": regressions, "onset_f1_no_regression": not timing_regressions,
                  "timing_regressions": timing_regressions},
        "promotion_eligible": not regressions and not timing_regressions and after_errors < before_errors,
        "baseline_assets_sha256": {p.name: digest(p) for p in baseline_assets.glob("hum-*")},
        "training_source_sha256": digest(Path(__file__)),
        "limitations": manifest.get("limitations", []),
    }
    shutil.copy2(Path(__file__), output / "trainer-source.py")
    (output / "run-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    use_assets(baseline_assets)
    print(json.dumps({"status": "complete", "baseline_errors": before_errors,
                      "candidate_errors": after_errors, "promotion_eligible": report["promotion_eligible"],
                      "report": str(output / "report.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1701, 1901])
    parser.add_argument("--profiles", nargs="+", choices=["fresh", "warm", "pitch-only"], default=["fresh", "warm", "pitch-only"])
    parser.add_argument("--onset-epochs", type=int, default=120)
    parser.add_argument("--pitch-epochs", type=int, default=200)
    args = parser.parse_args()
    if args.onset_epochs < 1 or args.pitch_epochs < 1 or not args.seeds:
        parser.error("Epoch counts and the seed list must be positive")
    run(args)


if __name__ == "__main__":
    main()
