"""Read an optional written melody and apply it to acoustically detected strikes."""
import re

import librosa
import numpy as np

from app.hum_pulse import dominant_pitch_region
from app.models import DetectedNote, PitchFrame


def parse_written_notes(text: str) -> list[int]:
    pitches = []
    for token in re.split(r'[\s,;.|]+', text.strip()):
        if not token:
            continue
        note = re.fullmatch(r'([A-Ga-g])([#♯b♭]?)(-?\d|[↓↑])?', token)
        if not note:
            raise ValueError(f'Unrecognized note “{token[:20]}”. Use note names such as G, F#4 or C↓.')
        name, accidental, register = note.groups()
        octave = {None: 4, '↓': 3, '↑': 5}.get(register)
        if octave is None:
            octave = int(register)
        pitch = 12 * (octave + 1) + {'C':0, 'D':2, 'E':4, 'F':5, 'G':7, 'A':9, 'B':11}[name.upper()]
        pitch += {'#':1, '♯':1, 'b':-1, '♭':-1, '':0}[accidental]
        if not 0 <= pitch <= 127:
            raise ValueError('Written notes must fit in the MIDI pitch range.')
        pitches.append(pitch)
    if text.strip() and not pitches:
        raise ValueError('Enter at least one written note.')
    return pitches


def apply_written_notes(notes: list[DetectedNote], written: list[int]) -> tuple[list[DetectedNote], str]:
    if not written:
        return notes, 'automatic'
    if len(notes) != len(written):
        return notes, 'count_mismatch'
    # Compare relative pitch classes, tolerating a different humming register
    # and key. The written register is used only after the sequence matches.
    difference = np.array([note.pitch for note in notes]) - written
    errors = abs((difference[:, None] - np.arange(12) + 6) % 12 - 6)
    offset = np.argmin(errors.mean(axis=0))
    if np.mean(errors[:, offset] <= 1) < .85 or errors[:, offset].max() > 3:
        return notes, 'pitch_mismatch'
    return [note.model_copy(update={'pitch': key, 'name': librosa.midi_to_note(key, unicode=False)})
            for note, key in zip(notes, written)], 'matched'


def align_written_attacks(notes, frames, written, cues):
    """Try the written pitches against separately detected harmonic strikes."""
    if not notes or not written:
        return notes, 'count_mismatch'
    phrases = []
    for note in notes:
        if not phrases or note.start_seconds-phrases[-1][-1].end_seconds > .11:
            phrases.append([])
        phrases[-1].append(note)
    candidates = []
    for phrase in phrases:
        start, end = phrase[0].start_seconds, phrase[-1].end_seconds
        bounds = [start]
        for cue in cues:
            if cue-bounds[-1] < .14 or end-cue < .10:
                continue
            strength = [f.onset_strength for f in frames if cue <= f.time_seconds <= cue+.08]
            if strength and max(strength) >= .18:
                bounds.append(float(cue))
        for a, b in zip(bounds, [*bounds[1:], end]):
            core = [f.midi for f in frames if a+.20*(b-a) <= f.time_seconds <= a+.75*(b-a)
                    and f.midi is not None and f.voiced and f.voiced_probability >= .75]
            if len(core) < 5:
                return notes, 'count_mismatch'
            key = int(np.clip(np.rint(np.median(dominant_pitch_region(np.asarray(core)))),0,127))
            candidates.append(DetectedNote(name=librosa.midi_to_note(key, unicode=False), pitch=key,
                start_seconds=round(a,4), end_seconds=round(b,4), duration_seconds=round(b-a,4),
                velocity=phrase[0].velocity, boundary_reason='onset'))
    corrected, status = apply_written_notes(candidates, written)
    if status != 'matched':
        return notes, status
    return corrected, 'matched'


def _pitch_centers(notes, frames, include_sustain=False, fallback_to_detected=True):
    times = np.array([f.time_seconds for f in frames])
    pitches = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .55
                        else np.nan for f in frames])

    def center(left, right):
        window = pitches[np.searchsorted(times, left):np.searchsorted(times, right, side='right')]
        voiced = window[np.isfinite(window)]
        if len(voiced) < 4:
            return None
        # Bound pairwise pitch comparisons on long held notes.
        if len(voiced) > 64:
            voiced = voiced[np.linspace(0, len(voiced) - 1, 64, dtype=int)]
        return float(np.median(dominant_pitch_region(voiced)))

    centers = []
    for note in notes:
        start, end, span = note.start_seconds, note.end_seconds, note.duration_seconds
        attack = center(start + min(.07, .25 * span), min(end - min(.04, .15 * span), start + .23))
        estimates = [] if attack is None else [attack]
        if include_sustain:
            sustain = center(start + .2 * span, end - .2 * span)
            if sustain is not None:
                estimates.append(sustain)
        centers.append(np.mean(estimates) if estimates else (note.pitch if fallback_to_detected else np.nan))
    return np.asarray(centers)


def _fit_major(centers, tonic):
    keys = np.array([k for k in range(128) if (k - tonic) % 12 in (0, 2, 4, 5, 7, 9, 11)])
    distances = centers[:, None] - keys
    offsets = np.linspace(-.75, .75, 31) if len(centers) >= 6 else [0.]
    offset = min(offsets, key=lambda o: (np.mean(np.min(abs(distances - o), axis=1) ** 1.5), abs(o)))
    corrected = keys[np.argmin(abs(distances - offset), axis=1)]
    return corrected, abs(centers - corrected - offset)


def _with_pitches(notes, pitches):
    return [note.model_copy(update={'pitch': int(key), 'name': librosa.midi_to_note(key, unicode=False)})
            for note, key in zip(notes, pitches, strict=True)]


def tune_to_major_key(notes: list[DetectedNote], frames: list[PitchFrame], tonic: int) -> list[DetectedNote]:
    if not notes:
        return []
    keys, _ = _fit_major(_pitch_centers(notes, frames), tonic)
    return _with_pitches(notes, keys)


def automatic_piano(notes, frames):
    """Use a recurring phrase ending as a candidate tonic, then check the whole melody."""
    if len(notes) < 8:
        return notes, None
    tonic = notes[-1].pitch % 12
    prior_resolution = any(note.pitch % 12 == tonic and following.start_seconds - note.end_seconds >= .18
                           for note, following in zip(notes, notes[1:]))
    if not prior_resolution:
        return notes, None
    keys, error = _fit_major(_pitch_centers(notes, frames, include_sustain=True), tonic)
    degrees = set((keys - tonic) % 12)
    if (keys[-1] % 12 != tonic or len(degrees) < 4 or not {4, 7} <= degrees
            or np.mean(error ** 2) > .35 ** 2 or np.max(error) > .80):
        return notes, None
    # Move a low melody as a unit so its intervals survive the register change.
    shift = 12 if np.median(keys) < 55 and max(keys) <= 115 else 0
    return _with_pitches(notes, keys + shift), {'tonic': tonic, 'octave_shift': shift // 12}


def calibrate_piano_tuning(notes, frames):
    """Quantize to all twelve keys when both halves support the same tuning offset."""
    if len(notes) < 12:
        return None
    original = np.array([note.pitch for note in notes])
    if len(np.unique(original)) < 3:
        return None
    centers = _pitch_centers(notes, frames, include_sustain=True, fallback_to_detected=False)
    offsets = []
    for half in np.array_split(centers, 2):
        observed = half[np.isfinite(half)]
        if len(observed) < max(6, .75 * len(half)):
            return None
        # Circular mean of fractional semitones, giving each strike equal weight.
        phase = np.mean(np.exp(2j * np.pi * observed))
        if abs(phase) < .25:
            return None
        offsets.append(np.angle(phase) / (2 * np.pi))
    offset = np.mean(offsets)
    if abs(offsets[0] - offsets[1]) > .15 or not .20 <= abs(offset) <= .46:
        return None

    tuned = centers - offset
    nearest = np.clip(np.rint(tuned), 0, 127)
    supported = (abs(tuned - nearest) <= .35) & (abs(nearest - original) == 1)
    if not np.any(supported):
        return None
    return _with_pitches(notes, np.where(supported, nearest, original))
