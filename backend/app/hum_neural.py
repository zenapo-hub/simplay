"""Learned attack detection and pitch correction for automatic solo-hum playback."""
import json
import hashlib
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import find_peaks
from torch import nn

from app.hum_pulse import dominant_pitch_region
from app.models import DetectedNote
from app.hum_score import automatic_piano, calibrate_piano_tuning, _fit_major

ASSETS = Path(__file__).parent / "assets"


class AttackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv2d(2, 12, (5, 5), padding=2), nn.GELU(),
            nn.Conv2d(12, 12, (3, 5), padding=(1, 2)), nn.GELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(12, 24, 9, padding=4), nn.GELU(),
            nn.Conv1d(24, 1, 5, padding=2))

    def forward(self, features):
        return self.temporal(self.spectral(features).mean(dim=2)).squeeze(1)


def audio_features(audio, sample_rate):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_fft=512, hop_length=160,
        n_mels=48, fmin=65, fmax=4000)
    log_mel = np.log(np.maximum(mel, 1e-8))
    log_mel = (log_mel-log_mel.mean())/(log_mel.std()+1e-6)
    difference = np.diff(log_mel, axis=1, prepend=log_mel[:, :1])
    return np.stack([log_mel, difference]).astype(np.float32)


def pitch_features(centers):
    phase = np.mean(np.exp(2j*np.pi*centers[np.isfinite(centers)]))
    features = np.stack([
        centers-np.rint(centers),
        np.full(len(centers), phase.real), np.full(len(centers), phase.imag),
        np.clip(centers-np.r_[centers[0], centers[:-1]], -5, 5)/5,
        np.clip(centers-np.r_[centers[1:], centers[-1]], -5, 5)/5,
        np.sin(2*np.pi*centers/12), np.cos(2*np.pi*centers/12),
    ], axis=1)
    return np.nan_to_num(features).astype(np.float32)


@lru_cache(maxsize=1)
def voice_profile():
    return json.loads((ASSETS / "hum-profile-v1.json").read_text())


def supports_voice(features, audio):
    energy = librosa.feature.rms(y=audio, frame_length=512, hop_length=160)[0]
    active = energy >= np.quantile(energy, .80)*.20
    embedding = features[0][:, active[:features.shape[-1]]].mean(axis=1)
    embedding -= embedding.mean()
    norm = np.linalg.norm(embedding)
    if norm < 1e-6:
        return False
    profile = voice_profile()
    return 1-float(embedding/norm @ np.asarray(profile["center"])) <= profile["radius"]


@lru_cache(maxsize=1)
def load_models():
    onset_payload = torch.load(ASSETS / "hum-onset-v1.pt", map_location="cpu", weights_only=True)
    onset = AttackModel()
    onset.load_state_dict(onset_payload["state_dict"])
    pitch_payload = torch.load(ASSETS / "hum-pitch-v1.pt", map_location="cpu", weights_only=True)
    pitch = nn.Sequential(nn.Linear(7, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))
    pitch.load_state_dict(pitch_payload["state_dict"])
    return onset.eval(), pitch.eval(), onset_payload["threshold"]


@lru_cache(maxsize=1)
def load_adaptive_pitch():
    payload = torch.load(ASSETS / "hum-pitch-v2.pt", map_location="cpu", weights_only=True)
    model = nn.Sequential(nn.Linear(7, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))
    model.load_state_dict(payload["state_dict"])
    return model.eval()


@lru_cache(maxsize=1)
def load_adaptive_onset():
    """Load the attack network with its saved development calibration."""
    payload = torch.load(ASSETS / "hum-onset-v2.pt", map_location="cpu", weights_only=True)
    model = AttackModel()
    model.load_state_dict(payload["state_dict"])
    return model.eval(), payload["threshold"]


@lru_cache(maxsize=1)
def load_phase_pitch():
    payload = torch.load(ASSETS / "hum-pitch-v3.pt", map_location="cpu", weights_only=True)
    model = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def phase_features(centers, intervals, times, pitches):
    early, late = [], []
    for center, (start, end) in zip(centers, intervals):
        width = end-start
        for destination, left, right in [
                (early, start, start+min(.06, .3*width)),
                (late, end-min(.08, .35*width), end-.01)]:
            window = pitches[(times >= left) & (times <= right)]
            voiced = window[np.isfinite(window)]
            destination.append(float(np.median(voiced)) if len(voiced) >= 3 else center)
    early, late = np.asarray(early), np.asarray(late)
    inputs = np.column_stack([pitch_features(centers),
                              np.clip(early-centers, -3, 3)/3,
                              np.clip(late-centers, -3, 3)/3]).astype(np.float32)
    moving = np.maximum(abs(early-centers), abs(late-centers)) >= .5
    return inputs, moving


def contextual_pitches(centers, probabilities):
    """Combine neural pitch evidence with one consistent diatonic tuning fit."""
    nearest = np.rint(centers).astype(int)
    original = nearest + probabilities.argmax(-1)-1
    candidates = {}
    for tonic in range(12):
        keys, error = _fit_major(centers, tonic)
        delta = keys-nearest
        if np.any(abs(delta) > 1) or np.sqrt(np.mean(error**2)) > .30 or np.max(error) > .75:
            continue
        support = probabilities[np.arange(len(keys)), delta+1]
        if np.mean(support) < .60:
            continue
        score = np.mean(error**2)-.1*np.mean(np.log(np.maximum(support,1e-6)))
        signature = tuple(keys)
        if signature not in candidates or score < candidates[signature][0]:
            candidates[signature] = (score, keys.copy())
    if not candidates:
        return original
    ranked = sorted(candidates.values(), key=lambda c:c[0])
    if len(ranked) > 1 and ranked[1][0]-ranked[0][0] < .02:
        return original
    keys = ranked[0][1]
    # Three independently attacked, closely clustered pitches give stronger
    # repeat evidence than an isolated borderline rounding decision.
    for i in range(len(keys)-2):
        group = keys[i:i+3]
        if np.ptp(centers[i:i+3]) <= .45 and np.max(np.bincount(group, minlength=128)) >= 2:
            common = int(np.median(group))
            for j in range(i, i+3):
                correction = keys[j]-nearest[j]
                protected = probabilities[j, correction+1] > .9
                if keys[j] == common or not protected:
                    keys[j] = common
    return keys


def note_centers(intervals, times, pitches):
    """Measure the same stable core for training and automatic inference."""
    centers = []
    for start, end in intervals:
        window = pitches[(times >= start+.25*(end-start)) & (times <= start+.70*(end-start))]
        voiced = window[np.isfinite(window)]
        if len(voiced) < max(4, .6*len(window)):
            return None
        centers.append(float(np.median(dominant_pitch_region(voiced))))
    return np.asarray(centers)


def supported_pitch_corrections(centers, probabilities):
    """Use a strong learned correction only for acoustically borderline centers."""
    nearest = np.rint(centers).astype(int)
    supported = (abs(centers - nearest) >= .35) & (probabilities.max(axis=1) > .9)
    return nearest + np.where(supported, probabilities.argmax(axis=1)-1, 0)


def recover_interval_centers(intervals, times, pitches):
    """Recover supported measurements locally, never borrowing a neighbor's pitch."""
    retained, centers, recovered, omitted = [], [], [], []
    for index, (start, end) in enumerate(intervals):
        center = note_centers([(start, end)], times, pitches)
        if center is None:
            window = pitches[(times >= start) & (times < end)]
            voiced = window[np.isfinite(window)]
            if len(voiced) < max(4, .35 * len(window)):
                omitted.append(index)
                continue
            region = dominant_pitch_region(voiced)
            if len(region) < 4 or np.median(abs(region - np.median(region))) > .35:
                omitted.append(index)
                continue
            center = np.array([np.median(region)])
            recovered.append(index)
        retained.append((start, end))
        centers.append(float(center[0]))
    return retained, np.asarray(centers), recovered, omitted


def recover_initial_hold(notes, frames):
    """Keep a short held pitch before a separately settled whole-tone descent."""
    recovered = []
    times = np.array([f.time_seconds for f in frames])
    for note in notes:
        first = int(np.searchsorted(times, note.start_seconds-1e-6))
        last = int(np.searchsorted(times, note.end_seconds))
        region = frames[first:last]
        prefix = region[:6]
        if (len(region) < 26 or len(prefix) < 6
                or any(f.midi is None or not f.voiced or f.voiced_probability < .9 for f in prefix)):
            recovered.append(note)
            continue
        values = np.array([f.midi for f in prefix])
        key = int(np.rint(np.median(values)))
        if (key-note.pitch != 2 or np.ptp(values) > .45
                or abs(np.median(values)-key) > .25):
            recovered.append(note)
            continue
        cut = None
        for i in range(8, min(21, len(region)-12)):
            core = region[i:i+6]
            if any(f.midi is None or not f.voiced or f.voiced_probability < .9 for f in core):
                continue
            sustained = np.array([f.midi for f in core])
            if np.ptp(sustained) > .45 or abs(np.median(sustained)-note.pitch) > .30:
                continue
            crossing = next((f.time_seconds for f in region[6:i+1]
                             if f.midi is not None and f.midi < (key+note.pitch)/2), None)
            if crossing is not None and crossing-note.start_seconds >= .08-1e-6:
                cut = round(float(crossing),4)
                break
        if cut is None:
            recovered.append(note)
            continue
        recovered.append(note.model_copy(update={
            "pitch":key, "name":librosa.midi_to_note(key, unicode=False),
            "end_seconds":cut, "duration_seconds":round(cut-note.start_seconds,4),
        }))
        recovered.append(note.model_copy(update={
            "start_seconds":cut, "duration_seconds":round(note.end_seconds-cut,4),
            "boundary_reason":"pitch",
        }))
    return recovered


def automatic_notes(audio, sample_rate, frames, detected, *, adaptive=False, diagnostics=None):
    attempt = {"adaptive": adaptive, "detected_count": len(detected)}
    if diagnostics is not None:
        diagnostics.setdefault("attempts", []).append(attempt)
    if len(detected) < 8 or sample_rate != 16000:
        attempt["result"] = "unsupported_input"
        return None
    # Keep recordings already supported by an acoustic pulse train or a
    # confident whole-recording tuning fit on the established decoder.
    _, arrangement = automatic_piano(detected, frames)
    if (all(n.boundary_reason == "onset" for n in detected)
            or arrangement is not None or calibrate_piano_tuning(detected, frames) is not None):
        attempt["result"] = "preserved_existing_decoder"
        return None
    features = audio_features(audio, sample_rate)
    if not supports_voice(features, audio):
        attempt["result"] = "outside_voice_profile"
        return None
    onset_model, pitch_model, threshold = load_models()
    if adaptive:
        onset_model, threshold = load_adaptive_onset()
        pitch_model = load_adaptive_pitch()
    with torch.inference_mode():
        probabilities = torch.sigmoid(onset_model(torch.from_numpy(features)[None]))[0].numpy()
    attempt["onset_probabilities_sha256"] = hashlib.sha256(probabilities.astype(np.float32).tobytes()).hexdigest()
    attempt["features_sha256"] = hashlib.sha256(features.tobytes()).hexdigest()
    attacks = find_peaks(probabilities, height=threshold, distance=14, prominence=.15)[0]*.01
    attempt["onset_count"] = len(attacks)
    phrases = []
    for note in detected:
        if not phrases or note.start_seconds-phrases[-1][-1].end_seconds > .11:
            phrases.append([])
        phrases[-1].append(note)
    intervals = []
    for phrase in phrases:
        start, end = phrase[0].start_seconds, phrase[-1].end_seconds
        cuts = [start, *attacks[(attacks >= start+.20) & (attacks <= end-.10)]]
        intervals.extend(zip(cuts, [*cuts[1:], end]))
    # A large change in count is evidence that the small personal model
    # is outside its supported examples.
    attempt["interval_count"] = len(intervals)
    if not .7*len(detected) <= len(intervals) <= 1.4*len(detected):
        attempt["result"] = "unsupported_count_change"
        return None
    times = np.array([f.time_seconds for f in frames])
    pitches = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .75 else np.nan
                        for f in frames])
    centers = note_centers(intervals, times, pitches)
    partial_core_recovery = False
    if centers is None:
        if adaptive:
            attempt["result"] = "missing_stable_pitch_core"
            return None
        retained, measured, recovered, omitted = recover_interval_centers(intervals, times, pitches)
        attempt.update(recovered_core_indices=recovered, omitted_core_indices=omitted)
        if omitted or len(recovered) > .05 * len(intervals):
            attempt["result"] = "insufficient_local_pitch_coverage"
            return None
        other_model, other_threshold = load_adaptive_onset()
        with torch.inference_mode():
            other_probabilities = other_model(torch.from_numpy(features)[None]).sigmoid()[0].numpy()
        other_attacks = find_peaks(other_probabilities, height=other_threshold,
                                  distance=14, prominence=.15)[0] * .01
        agreed = [t for t in attacks if len(other_attacks) and min(abs(other_attacks-t)) <= .06]
        agreement = len(agreed) / max(1, len(attacks), len(other_attacks))
        attempt["onset_model_agreement"] = agreement
        if agreement < .95:
            attempt["result"] = "inconsistent_onset_recovery"
            return None
        intervals, centers = retained, measured
        partial_core_recovery = True
    with torch.inference_mode():
        probabilities = pitch_model(torch.from_numpy(pitch_features(centers))).softmax(-1).numpy()
    if adaptive:
        inputs, moving = phase_features(centers, intervals, times, pitches)
        with torch.inference_mode():
            phase_probabilities = load_phase_pitch()(torch.from_numpy(inputs)).softmax(-1).numpy()
        probabilities[moving] = phase_probabilities[moving]
    original = np.rint(centers).astype(int)+probabilities.argmax(-1)-1
    keys = original if adaptive else contextual_pitches(centers, probabilities)
    unresolved_fallback = False
    if not adaptive and np.array_equal(keys, original):
        # Revisit unresolved chromatic passages using models trained on the
        # additional examples, while preserving decisive earlier tuning fits.
        candidate = automatic_notes(audio, sample_rate, frames, detected, adaptive=True, diagnostics=diagnostics)
        if candidate is not None:
            attempt["result"] = "delegated_to_adaptive"
            return candidate
        # An abstaining adaptive path is not evidence for the older model's
        # unconstrained semitone shifts. Keep the measured core instead.
        keys = (supported_pitch_corrections(centers, probabilities) if partial_core_recovery
                else np.rint(centers).astype(int))
        unresolved_fallback = True
    keys = np.clip(keys, 0, 127).astype(int)
    result = [DetectedNote(name=librosa.midi_to_note(int(key), unicode=False), pitch=int(key),
                         start_seconds=round(float(start),4), end_seconds=round(float(end),4),
                         duration_seconds=round(float(end-start),4), velocity=100, boundary_reason="onset")
            for key, (start, end) in zip(keys, intervals)]
    if adaptive:
        from app.hum_attack_support import verify_adaptive_attacks
        result = verify_adaptive_attacks(recover_initial_hold(result, frames), audio, sample_rate, ASSETS, frames=frames)
        attempt.update(result="adaptive", output_count=len(result))
        return result
    if unresolved_fallback:
        from app.hum_fallback import clean_unresolved_notes, tune_cleaned_fallback, refine_recovered_pitches
        from app.hum_melody import attack_times, _articulation_cues
        strong, possible = _articulation_cues(audio, sample_rate)
        cues = np.concatenate([attack_times(audio, sample_rate), strong, possible])
        if partial_core_recovery:
            # Preserve attacks corroborated by both learned onset models when
            # a sparse pitch-core failure was the reason for entering fallback.
            cues = np.concatenate([cues, agreed])
            attempt["corroborated_learned_attacks"] = len(agreed)
        result = clean_unresolved_notes(result, frames, cues)
        if partial_core_recovery:
            refined = refine_recovered_pitches(result, frames, [intervals[i][0] for i in recovered])
            attempt["local_pitch_refinements"] = sum(a.pitch != b.pitch for a,b in zip(result,refined))
            result = refined
        tuned = tune_cleaned_fallback(result, frames)
        attempt["tuning_changed_notes"] = sum(a.pitch != b.pitch for a, b in zip(result, tuned))
        result = tuned
    attempt.update(result="acoustic_fallback" if unresolved_fallback else "contextual", output_count=len(result))
    return result
