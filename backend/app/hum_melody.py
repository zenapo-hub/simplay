"""Monophonic hum transcription with independent pitch tracking and phrase decoding."""
from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
from pathlib import Path
from threading import Lock
import hashlib
import shutil

import librosa
import numpy as np
import pretty_midi

from app.models import DetectedNote, MidiTranscription, PitchFrame
from app.pitch_extractors import TorchCrepePitchExtractor
from app.hum_cache import ExtractionCache
from app.hum_score import apply_written_notes, align_written_attacks, automatic_piano, calibrate_piano_tuning, tune_to_major_key
from app.hum_pulse import recover_pulsed_phrases
from app.hum_neural import automatic_notes
from app.pyin_stable_candidate import _write_json, _write_render

MODEL_VERSION = 'hum-melody-crepe/27'
POLICY = {'adaptive_decay_split_guard': 'merge contiguous equal-pitch notes only for weak verifier output, no independent attack, stationary voiced cores, and a smoothly declining envelope','held_pitch_transition': 'adjacent semitone; two stationary 120ms cores; confidence >=0.85; within30cents; span<=25cents; endpoint drift<=10cents; transition<=150ms; no held return',
          'relabel_boundaries': 'merge contiguous equal pitches except onset-supported boundaries within 20ms',
          'pitch_quantization': 'deterministic CREPE Viterbi bin centers; no output dither',
          'periodicity': .55, 'minimum_note_seconds': .08, 'switch_cost': 12.,
          'activity_floor': '3x low-periodicity noise RMS, capped at 10% of peak; minimum 0.0001',
          'repeat_evidence': '3x trough-to-attack power hysteresis or 12dB harmonic brightening during a stable pitch; 160ms cue spacing',
          'articulated_step': 'adjacent held pitch centers with harmonic attack and spectral flux; corroborated repeats on the new key',
          'rhythmic_phrases': 'recover observed spectral pulses and half-beat subdivisions at an independently supported tempo',
          'maximum_audio_seconds': 60,
          'pitch_selection': 'stable-frame support; adjacent semitone only, 1.5x support, 6 frames within 45 cents',
          'confidence_gap': 'up to 30ms; consistent pitch, periodicity >=0.2, sustained energy, no nearby attack'}
_INFERENCE_LOCK = Lock()
_EXTRACTION_CACHE = ExtractionCache()


def attack_times(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Require a deep energy excursion, not just a pitch or spectral fluctuation."""
    width = max(1, round(.005 * sample_rate))
    power = np.convolve(np.asarray(audio, dtype=float)**2, np.ones(width)/width, mode='same')
    if not len(power):
        return np.array([])
    floor, ceiling = np.quantile(power, [.1, .9])
    if ceiling-floor <= 1e-10:
        return np.array([])
    low, high = floor+.03*(ceiling-floor), floor+.20*(ceiling-floor)
    armed = False
    last_low = 0
    trough = np.inf
    attacks = []
    for i, value in enumerate(power):
        if value <= low:
            trough = min(trough, value)
            armed, last_low = True, i
        elif armed and value >= max(high, 3 * trough):
            time = max(0., last_low/sample_rate-.005)
            if not attacks or time-attacks[-1] >= .16:
                attacks.append(time)
            armed = False
            trough = np.inf
    return np.asarray(attacks)


def _articulation_cues(audio, sample_rate):
    """Find a rearticulation that brightens the voice without a full pause."""
    hop = max(1, round(.01 * sample_rate))
    size = 4 * hop
    padded = np.pad(audio, (size // 2, size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    bands = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    hz = np.fft.rfftfreq(size, 1 / sample_rate)
    def level(low, high):
        return 10 * np.log10(np.maximum(bands[:, (hz >= low) & (hz < high)].sum(axis=1), 1e-12))
    low = level(65, 500)
    upper = level(500, 1500)
    color = upper - low
    strong, possible = [], []
    for i in range(8, len(color) - 4):
        before, after = slice(i-8, i-3), slice(i+1, i+4)
        bright = np.min(color[after])
        rise = bright - np.median(color[before])
        gain = np.min(upper[after]) - np.median(upper[before])
        t = i * hop / sample_rate
        if bright > -27 and rise > 12 and gain > 10 and (not strong or t - strong[-1] >= .16):
            strong.append(t)
        if rise > 9 and gain > 8 and (not possible or t - possible[-1] >= .16):
            possible.append(t)
    return np.asarray(strong), np.asarray(possible)


def articulation_times(audio, sample_rate):
    return _articulation_cues(audio, sample_rate)[0]


def _segments(values: list[float], weights: list[float]) -> list[tuple[int, int, int]]:
    """Bounded dynamic programming, with no more than 4s per internal segment.

    Adjacent equal-pitch segments are merged afterward; the computational bound
    therefore cannot create repeated attacks in a long sustained note.
    """
    pitches = np.arange(36, 85)
    costs = np.minimum((np.asarray(values)[:, None]-pitches[None, :])**2, 9) * np.asarray(weights)[:, None]
    prefix = np.vstack([np.zeros(len(pitches)), np.cumsum(costs, axis=0)])
    best = np.full(len(values)+1, np.inf)
    best[0] = 0
    back = {}
    for end in range(8, len(values)+1):
        starts = np.arange(max(0, end-400), end-7)
        errors = prefix[end]-prefix[starts]
        labels = errors.argmin(axis=1)
        scores = best[starts] + errors[np.arange(len(starts)), labels] + np.where(starts > 0, 12., 0.)
        i = int(scores.argmin())
        if np.isfinite(scores[i]):
            best[end] = scores[i]
            back[end] = (int(starts[i]), int(pitches[labels[i]]))
    result = []
    end = len(values)
    while end in back:
        start, pitch = back[end]
        result.append((start, end, pitch))
        end = start
    merged = []
    for start, end, pitch in reversed(result):
        if merged and merged[-1][2] == pitch:
            merged[-1] = (merged[-1][0], end, pitch)
        else:
            merged.append((start, end, pitch))
    return merged


def _held_pitch_segments(values: list[float], weights: list[float], pitch: int) -> list[tuple[int, int, int]]:
    """Recover a held semitone transition hidden by the phrase switch penalty.

    Two stationary, confident 120ms cores must bracket a short transition.
    Returning to the original held pitch is treated as an excursion, not rescued.
    """
    contour = np.asarray(values)
    confidence = np.asarray(weights)
    cores = []
    for start in range(len(values)-11):
        window = contour[start:start+12]
        label = int(np.floor(np.median(window)+.5))
        if (np.min(confidence[start:start+12]) >= .85
                and np.max(abs(window-label)) <= .30
                and np.ptp(window) <= .25
                and abs(window[-1]-window[0]) <= .10):
            cores.append((start, start+12, label))
    for i, (start, end, label) in enumerate(cores):
        if i == 0:
            continue
        previous = cores[i-1]
        earlier = previous[2]
        if abs(earlier-label) != 1 or pitch not in (earlier, label) or not 0 <= start-previous[1] <= 15:
            continue
        if any(core[2] == label for core in cores[:i-1]) or any(later[2] == earlier for later in cores[i+1:]):
            continue
        midpoint = (earlier+label)/2
        direction = np.sign(label-earlier)
        crossings = np.flatnonzero(direction*(contour[previous[1]:start+1]-midpoint) >= 0)
        if not len(crossings):
            continue
        cut = previous[1]+int(crossings[0])
        if cut >= 8 and len(values)-cut >= 8:
            return [(0, cut, earlier), (cut, len(values), label)]
    return _held_turn(values, weights, pitch)


def _held_turn(values, weights, pitch):
    """Resolve a held turning point with a substantial approach and departure."""
    contour = np.asarray(values)
    for direction in (1, -1):
        target = pitch + direction
        if not 36 <= target <= 84:
            continue
        height = direction * (contour - target)
        # A short, stationary core near an integer, bracketed by lower
        # (or higher) shoulders well beyond a one-semitone vibrato excursion.
        core = (abs(height) <= .14) & (np.asarray(weights) >= .9)
        edges = np.flatnonzero(np.diff(np.r_[False, core, False]))
        for start, end in edges.reshape(-1, 2):
            if end-start < 8 or not any(np.ptp(contour[i:i+8]) <= .15
                                        for i in range(start, end-7)):
                continue
            left = start
            while left and height[left-1] >= -.5:
                left -= 1
            right = end
            while right < len(height) and height[right] >= -.5:
                right += 1
            if min(left, len(height)-right) < 8:
                continue
            if any(np.count_nonzero(side <= -1.4) < 6 for side in (height[:left], height[right:])):
                continue
            before, after = (int(np.clip(np.rint(np.median(part)), 36, 84))
                             for part in (contour[:left], contour[right:]))
            return [(0, left, before), (left, right, target), (right, len(values), after)]
    return [(0, len(values), pitch)]


def _absorb_passing_glides(segments, run, attacks):
    """Attach a short continuous approach to its destination pitch."""
    result = []
    for start, end, pitch in segments:
        if len(result) >= 2:
            left, right, passing = result[-1]
            contour = np.array([f.midi for f in run[left:right]])
            direction = np.sign(pitch - passing)
            if (right == start and 8 <= len(contour) <= 10 and end-start >= 12
                    and direction * (passing-result[-2][2]) > 0
                    and direction * (contour[-1]-contour[0]) >= 2
                    and np.all(direction*np.diff(contour) >= -.01)
                    and abs(contour[-1]-pitch) < .75
                    and not np.any((attacks >= run[left].time_seconds-.02)
                                   & (attacks <= run[start].time_seconds+.02))):
                result.pop()
                start = left
        result.append((start, end, pitch))
    return result


def _supported_pitch(values: list[float], weights: list[float], pitch: int) -> int:
    """Prefer a sustained pitch over an average of a slide's passing pitches."""
    if len(values) < 8:
        return pitch
    contour = np.asarray(values)
    stability = 1 / (1 + (np.gradient(contour) / .12)**2)
    candidates = np.arange(max(36, pitch-1), min(84, pitch+1)+1)
    support = np.exp(-.5*((contour[:, None]-candidates[None, :])/.35)**2)
    scores = (support * (np.asarray(weights)*stability)[:, None]).sum(axis=0)
    best = int(candidates[int(scores.argmax())])
    original = float(scores[int(np.flatnonzero(candidates == pitch)[0])])
    if best != pitch and scores.max() >= 1.5*original and np.count_nonzero(abs(contour-best) <= .45) >= 6:
        return best
    return pitch


def _recover_articulated_steps(notes, frames, strong, possible):
    """Separate two stable adjacent pitches when a harmonic attack marks the step."""
    strong = np.asarray(strong)
    if not len(strong):
        return notes
    possible = np.asarray(possible)
    times = np.array([f.time_seconds for f in frames])
    pitch = np.array([f.midi if f.voiced and f.voiced_probability >= .8 else np.nan for f in frames])
    flux = np.array([f.onset_strength for f in frames])

    def center(start, end):
        # Ignore approach and release frames when checking the two plateaus.
        trim = min(.12, .16 * (end-start))
        window = pitch[np.searchsorted(times, start+trim):np.searchsorted(times, end-trim)]
        voiced = window[np.isfinite(window)]
        if len(voiced) < max(10, .75 * len(window)):
            return np.nan
        low, median, high = np.percentile(voiced, [10, 50, 90])
        return median if high-low <= .6 else np.nan

    def has_flux(cue):
        window = flux[np.searchsorted(times, cue):np.searchsorted(times, cue+.065)]
        return len(window) > 0 and np.max(window) >= .50

    recovered = []
    for note in notes:
        start, end = note.start_seconds, note.end_seconds
        cues = strong[(strong >= start+.24) & (strong <= end-.24)]
        # The repeat detector may already have placed a strike on this cue,
        # assigning the same key to both sides of the step.
        previous = recovered[-1] if recovered else None
        existing = (len(cues) == 0 and previous is not None and previous.pitch == note.pitch
                    and abs(previous.end_seconds-start) < .001 and previous.duration_seconds >= .24
                    and end-start >= .24 and note.boundary_reason == 'onset'
                    and np.any(abs(strong-start) < .001))
        if existing:
            cue, start = start, previous.start_seconds
        elif len(cues) == 1:
            cue = cues[0]
        else:
            recovered.append(note)
            continue
        if not has_flux(cue):
            recovered.append(note)
            continue
        left, right = center(start, cue), center(cue, end)
        if not .8 <= abs(right-left) <= 1.2:
            recovered.append(note)
            continue
        before, after = int(np.rint(left)), int(np.rint(right))
        if (abs(before-after) != 1 or note.pitch not in (before, after)
                or min(before, after) < 36 or max(before, after) > 84
                or (existing and before != previous.pitch)):
            recovered.append(note)
            continue
        bounds = [cue] if existing else [start, cue]
        # Inside the new plateau, a weaker brightening only counts as another
        # strike if spectral flux and stable pitch independently support it.
        for repeat in possible[(possible >= cue+.16) & (possible <= end-.16)]:
            if (has_flux(repeat) and abs(center(max(bounds[-1], repeat-.18), repeat)-right) <= .35
                    and abs(center(repeat, min(end, repeat+.18))-right) <= .35):
                bounds.append(repeat)
        bounds.append(end)
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            key = after if existing or i else before
            recovered.append(note.model_copy(update={
                'pitch': key, 'name': librosa.midi_to_note(key, unicode=False),
                'start_seconds': round(float(a), 4), 'end_seconds': round(float(b), 4),
                'duration_seconds': round(float(b-a), 4),
                'boundary_reason': 'onset' if i else note.boundary_reason,
            }))
    return recovered


def _recover_articulated_repeats(notes, frames, cues):
    """Keep a fresh harmonic attack between stable cores near the decoded pitch."""
    time = np.array([f.time_seconds for f in frames])
    pitch = np.array([f.midi if f.voiced and f.voiced_probability >= .8 else np.nan for f in frames])
    flux = np.array([f.onset_strength for f in frames])
    recovered = []
    for note in notes:
        cuts = [note.start_seconds]
        for cue in cues:
            if note.duration_seconds < .65:
                break
            if cue-cuts[-1] < .18 or note.end_seconds-cue < .18:
                continue
            strength = flux[(time >= cue) & (time <= cue+.08)]
            before = pitch[(time >= cue-.08) & (time <= cue-.02)]
            after = pitch[(time >= cue+.02) & (time <= cue+.08)]
            if (not len(strength) or np.max(strength) < .35
                    or len(before) < 5 or len(after) < 5
                    or not np.isfinite(np.r_[before, after]).all()):
                continue
            if (max(np.ptp(before), np.ptp(after)) <= .65
                    and abs(np.median(before)-np.median(after)) <= 1.5
                    and max(abs(np.median(before)-note.pitch), abs(np.median(after)-note.pitch)) <= 1.2):
                cuts.append(float(cue))
        for i, (a, b) in enumerate(zip(cuts, [*cuts[1:], note.end_seconds])):
            recovered.append(note.model_copy(update={
                'start_seconds': round(a,4), 'end_seconds': round(b,4),
                'duration_seconds': round(b-a,4),
                'boundary_reason': 'onset' if i else note.boundary_reason,
            }))
    return recovered


def decode_frames(frames: list[PitchFrame], attacks: np.ndarray, duration: float,
                  articulations: tuple | np.ndarray = (), possible_articulations=()) -> list[DetectedNote]:
    if not frames:
        return []
    rms = np.asarray([f.rms for f in frames])
    noise = [f.rms for f in frames if f.voiced_probability < .1]
    floor = max(.0001, min(3*float(np.quantile(noise, .25)), .1*float(rms.max()))) if noise else .0001
    runs = []
    active = []
    accepted = [f.voiced and f.midi is not None and f.voiced_probability >= .55 and f.rms >= floor for f in frames]
    # Bridge only short confidence dips with continuing pitch and energy.
    anchors = [i for i, keep in enumerate(accepted) if keep]
    for left, right in zip(anchors, anchors[1:]):
        if not 1 <= right-left-1 <= 3:
            continue
        a, b = frames[left], frames[right]
        if b.time_seconds-a.time_seconds > .040001 or abs(a.midi-b.midi) > .5:
            continue
        if any(a.time_seconds-.02 <= onset <= b.time_seconds+.02 for onset in attacks):
            continue
        middle = frames[left+1:right]
        pitch = (a.midi+b.midi)/2
        if all(f.voiced and f.midi is not None and abs(f.midi-pitch) <= .75
               and f.voiced_probability >= .2 and f.rms >= max(floor, .5*min(a.rms,b.rms)) for f in middle):
            accepted[left+1:right] = [True]*len(middle)
    for frame, keep in [*zip(frames, accepted), (None, False)]:
        if keep:
            if active and frame.time_seconds-active[-1].time_seconds > .015:
                runs.append(active)
                active = []
            active.append(frame)
        elif active:
            runs.append(active)
            active = []
    notes = []
    for run in runs:
        segments = []
        for a, b, pitch in _segments([f.midi for f in run], [f.voiced_probability for f in run]):
            for left, right, label in _held_pitch_segments(
                    [f.midi for f in run[a:b]], [f.voiced_probability for f in run[a:b]], pitch):
                segments.append((a+left, a+right, label))
        for a, b, pitch in _absorb_passing_glides(segments, run, attacks):
            pitch = _supported_pitch([f.midi for f in run[a:b]], [f.voiced_probability for f in run[a:b]], pitch)
            start = run[a].time_seconds
            end = min(duration, run[b-1].time_seconds+.01)
            cuts = [start]
            candidates = list(attacks[(attacks > start) & (attacks < end)])
            for cue in articulations:
                if cue - start < .14 or end - cue < .12 or any(abs(cue - t) < .14 for t in candidates):
                    continue
                nearby = [f for f in run[a:b] if abs(f.time_seconds - cue) <= .05]
                if (len(nearby) >= 8 and all(f.voiced_probability >= .75 and abs(f.midi - pitch) <= .75
                                              for f in nearby)):
                    candidates.append(cue)
            for onset in sorted(candidates):
                if onset-cuts[-1] >= .08-1e-9 and end-onset >= .08-1e-9:
                    cuts.append(float(onset))
            cuts.append(end)
            for index, (left, right) in enumerate(zip(cuts, cuts[1:])):
                if right-left < .079999:
                    continue
                notes.append(DetectedNote(name=librosa.midi_to_note(pitch, unicode=False), pitch=pitch,
                    start_seconds=round(left, 4), end_seconds=round(right, 4), duration_seconds=round(right-left, 4),
                    velocity=100, boundary_reason='onset' if index else 'pitch'))
    # Pitch relabeling can make two former pitch segments identical. Only
    # coalesce that zero-gap seam when it has no acoustic attack support.
    merged = []
    for note in notes:
        previous = merged[-1] if merged else None
        if (previous is not None and previous.pitch == note.pitch
                and abs(previous.end_seconds-note.start_seconds) <= 1e-8
                and note.boundary_reason == 'pitch'
                and not any(abs(float(onset)-note.start_seconds) <= .020000001 for onset in attacks)):
            merged[-1] = previous.model_copy(update={
                'end_seconds': note.end_seconds,
                'duration_seconds': round(note.end_seconds-previous.start_seconds, 4),
            })
        else:
            merged.append(note)
    pulsed = recover_pulsed_phrases(merged, frames, attacks, articulations, possible_articulations)
    stepped = _recover_articulated_steps(pulsed, frames, articulations, possible_articulations)
    return _recover_articulated_repeats(stepped, frames, articulations)


def extract_melody(samples: np.ndarray, sample_rate: int = 16000) -> tuple[list[DetectedNote], list[PitchFrame]]:
    # Own the buffer before hashing or waiting for another inference request.
    samples = np.array(samples, copy=True, order='C')
    if not len(samples) or len(samples)/sample_rate > POLICY['maximum_audio_seconds']:
        raise ValueError('Record or upload a melody between 0 and 60 seconds long.')
    if not np.isfinite(samples).all():
        raise ValueError('The recording contains invalid audio samples.')
    if float(np.max(abs(samples))) < .0001:
        return [], []
    with _INFERENCE_LOCK:
        extractor = TorchCrepePitchExtractor()
        key = _EXTRACTION_CACHE.key(samples, sample_rate, MODEL_VERSION, POLICY,
                                    extractor.version, asdict(extractor.config))
        cached = _EXTRACTION_CACHE.get(key)
        if cached is not None:
            return ([DetectedNote.model_validate(n) for n in cached['notes']],
                    [PitchFrame.model_validate(f) for f in cached['frames']])
        # Avoid excessive CPU oversubscription in concurrent API requests.
        import torch
        torch.set_num_threads(2)
        frames = extractor.extract(samples, sample_rate)
        strong, possible = _articulation_cues(samples, sample_rate)
        notes = decode_frames(frames, attack_times(samples, sample_rate), len(samples)/sample_rate, strong, possible)
        _EXTRACTION_CACHE.put(key, {'notes': [n.model_dump() for n in notes],
                                    'frames': [f.model_dump() for f in frames]})
        return notes, frames


def transcribe(*, audio: Path, output: Path, original_audio: Path,
               written_notes: list[int] | None = None, major_tonic: int | None = None, as_hummed: bool = False) -> dict[str, object]:
    samples, sr = librosa.load(audio, sr=16000, mono=True)
    detected, frames = extract_melody(samples, sr)
    neural_used = False
    diagnostics = {"audio_samples_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
                   "audio_dtype": str(samples.dtype), "raw_detected_count": len(detected)}
    if not written_notes and major_tonic is None and not as_hummed:
        candidate = automatic_notes(samples, sr, frames, detected, diagnostics=diagnostics)
        if candidate is not None:
            # Piano playback uses a comfortable register while retaining
            # intervals. "As hummed" keeps the original transcription path.
            shift = 12 if np.median([n.pitch for n in candidate]) < 55 else 0
            detected = [n.model_copy(update={
                'pitch': n.pitch+shift,
                'name': librosa.midi_to_note(n.pitch+shift, unicode=False),
            }) for n in candidate]
            neural_used = True
    notes, score_status = apply_written_notes(detected, written_notes or [])
    if written_notes and score_status == 'count_mismatch':
        aligned, status = align_written_attacks(detected, frames, written_notes, articulation_times(samples, sr))
        if status == 'matched':
            notes, score_status = aligned, status
    output.mkdir(parents=True, exist_ok=True)
    arrangement = None
    if score_status == 'automatic' and major_tonic is not None:
        notes = tune_to_major_key(detected, frames, major_tonic)
        score_status = 'key_only'
    elif score_status == 'automatic' and not as_hummed and not neural_used:
        notes, arrangement = automatic_piano(detected, frames)
        if arrangement is not None:
            score_status = 'auto_tuned'
        else:
            calibrated = calibrate_piano_tuning(detected, frames)
            if calibrated is not None:
                notes = calibrated
                score_status = 'tuning_adjusted'
    shutil.copy2(original_audio, output/f'original{original_audio.suffix or ".audio"}')
    shutil.copy2(audio, output/'normalized.wav')
    timeline = [{'pitch':n.pitch, 'start':n.start_seconds, 'end':n.end_seconds} for n in notes]
    method = 'CREPE full/Viterbi + confidence-gap continuity + minimum-duration phrase segmentation + sustained-pitch selection + energy-, harmonic- and pulse-supported repeats'
    if neural_used:
        method += ' with trained personal onset and pitch networks'
    if score_status == 'matched':
        method += ' with user-supplied written pitches'
    if score_status == 'key_only':
        method += ' with tuning in the user-selected major key'
    if score_status == 'tuning_adjusted':
        method += ' with recording-wide chromatic tuning'
    if arrangement is not None:
        method += ' with automatic major-key and piano register selection'
    _write_json(output/'timeline.json', {'schema_version':'melody-transcriber-timeline/1', 'duration_seconds':len(samples)/sr, 'method':method, 'notes':timeline})
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(0)
    instrument.notes = [pretty_midi.Note(n.velocity,n.pitch,n.start_seconds,n.end_seconds) for n in notes]
    midi.instruments.append(instrument)
    midi.write(str(output/'melody.mid'))
    _write_render(notes, len(samples)/sr, output/'melody.wav')
    _write_json(output/'pitch-frames.json', [f.model_dump() for f in frames])
    _write_json(output/'metadata.json', {'schema_version':'hum-melody-request/1', 'model_version':MODEL_VERSION,
        'pitch_source':'written_notes' if score_status == 'matched' else 'crepe',
        'score_status':score_status, 'major_tonic':major_tonic, 'piano_arrangement':arrangement, 'written_pitches':written_notes or [], 'detected_pitches':[n.pitch for n in detected],
        'learned':True,'trained_in_this_project':neural_used,
        'decoding_diagnostics': diagnostics, 'automatic_engine': 'personal-neural/3' if neural_used else 'crepe-decoder', 'settings':POLICY,
        'audio_sha256':hashlib.sha256(audio.read_bytes()).hexdigest(),'duration_seconds':len(samples)/sr,
        'note_count':len(notes),'notes':timeline})
    # Keep the frame clock through unvoiced gaps for sample playback.
    contour = [(f.time_seconds, f.midi if f.voiced and f.voiced_probability >= .75 else None)
               for f in frames]
    return {'notes':notes,'decoding_diagnostics': diagnostics,'model_version':MODEL_VERSION,'score_status':score_status,'piano_arrangement':arrangement,
            'pitch_contour':[] if score_status in ('matched', 'key_only', 'auto_tuned', 'tuning_adjusted') else contour,'clean_melody':MidiTranscription(
        midi_filename='hum-song.mid',midi_base64=b64encode((output/'melody.mid').read_bytes()).decode('ascii'),notes=notes)}
