"""Recover strikes in hummed phrases with a recurring acoustic pulse."""
from typing import NamedTuple

import librosa
import numpy as np
from scipy.signal import find_peaks

from app.models import DetectedNote, PitchFrame


def dominant_pitch_region(voiced):
    """Return nearby frames supporting the densest part of a sung pitch contour."""
    support = np.exp(-.5 * ((voiced[:, None] - voiced) / .42) ** 2).sum(axis=1)
    center = voiced[np.argmax(support)]
    return voiced[abs(voiced - center) <= .75]


def _pulse_train(peaks, strengths, start, end):
    """Look for observed attacks spanning the phrase, allowing gradual tempo changes."""
    best = None
    for first in np.flatnonzero(peaks <= start + .20):
        for second in np.flatnonzero((peaks >= peaks[first] + .26) & (peaks <= peaks[first] + .70)):
            train = [first, second]
            initial = period = peaks[second] - peaks[first]
            while True:
                intervals = peaks - peaks[train[-1]]
                options = np.flatnonzero((abs(intervals - period) <= .24 * period)
                                         & (abs(intervals - initial) <= .30 * initial))
                if not len(options):
                    break
                train.append(options[np.argmin(abs(intervals[options] - period))])
                period = np.median(np.diff(peaks[train]))
            if len(train) < 3 or end - peaks[train[-1]] > 1.5 * period:
                continue
            merit = (len(train), float(np.mean(strengths[train])))
            if best is None or merit > best[0]:
                best = (merit, peaks[train], period)
    return best


def _merge_between_pulses(phrase, peaks, beat, attacks):
    """Use an observed reattack to complete a pulse train with weak spectral flux."""
    if not any(n.boundary_reason == 'onset' and n.pitch == prev.pitch
               for prev, n in zip(phrase, phrase[1:])):
        return phrase
    if any(n.start_seconds - prev.end_seconds > .011 for prev, n in zip(phrase, phrase[1:])):
        return phrase
    starts = np.array([n.start_seconds for n in phrase])
    # Align flux peaks to existing boundaries. Keep independently detected
    # reattacks even when the repeated pitch generates little spectral flux.
    pulses = {i: n.start_seconds + .05 for i, n in enumerate(phrase) if n.boundary_reason == 'onset'}
    for peak in peaks:
        i = int(np.argmin(abs(starts + .05 - peak)))
        if abs(starts[i] + .05 - peak) <= .25 * beat:
            if i in pulses and abs(peak - pulses[i]) > .25 * beat:
                return phrase
            pulses[i] = peak
        elif phrase[-1].end_seconds - peak > .5 * beat:
            return phrase

    kept = sorted(pulses)
    if len(kept) < 4 or kept[0] != 0 or kept[-1] != len(phrase)-1 or len(kept) == len(phrase):
        return phrase
    intervals = np.diff([pulses[i] for i in kept])
    if np.any(abs(intervals - beat) > .25 * beat):
        return phrase
    merged = []
    for i, stop in zip(kept, [*kept[1:], len(phrase)]):
        anchor = phrase[i]
        for fragment in phrase[i+1:stop]:
            limit = .65 if abs(fragment.pitch - anchor.pitch) <= 1 else .45
            if fragment.duration_seconds > limit * beat or np.any(abs(attacks - fragment.start_seconds) <= .035):
                return phrase
        end = phrase[stop-1].end_seconds
        merged.append(anchor.model_copy(update={'end_seconds': end,
            'duration_seconds': round(end-anchor.start_seconds, 4)}))
    return merged


class _PulsePlan(NamedTuple):
    beat: float
    subdivided: bool
    peaks: np.ndarray
    starts: np.ndarray
    fast: np.ndarray


def _subdivision_plan(phrase, peak_times, strong, possible, attacks):
    """Identify a measured beat and any half-beats supported by spectral peaks."""
    start, end = phrase[0].start_seconds, phrase[-1].end_seconds
    peaks = peak_times[(peak_times >= start-.02) & (peak_times <= end-.08)]
    if len(peaks) < 5:
        return None
    starts = []
    for peak in peaks:
        matches = strong[(strong >= peak-.08) & (strong <= peak+.01)]
        if not len(matches):
            matches = possible[(possible >= peak-.08) & (possible <= peak+.01)]
        starts.append(float(matches[-1]) if len(matches) else np.nan)
    starts = np.asarray(starts)
    marked = np.isfinite(starts)
    if np.count_nonzero(marked) < 4:
        return None
    first = np.flatnonzero(marked)[0]
    # A brief scoop at the start may precede the first articulated pitch.
    if first > 1 or starts[first]-start > .16 or not marked[-1]:
        return None
    peaks, starts, marked = peaks[first:], starts[first:], marked[first:]
    intervals = np.diff(peaks)
    full = intervals[marked[:-1] & marked[1:] & (intervals >= .28) & (intervals <= .68)]
    if len(full) < 3:
        return None
    beat = np.median(full)
    ratios = intervals / beat
    fast = abs(ratios-.5) <= .10
    if not np.all(fast | (abs(ratios-1) <= .21) | (abs(ratios-2) <= .30)):
        return None
    # Accept flux-only strikes only inside a consecutive run of subdivisions.
    subdivided = np.any(fast)
    if subdivided and not np.any(np.convolve(fast.astype(int), np.ones(3, dtype=int), 'valid') == 3):
        return None
    if np.any(~marked & ~(np.r_[False, fast] & np.r_[fast, False])) or end-peaks[-1] > 1.5*beat:
        return None
    starts = np.where(marked, starts, peaks-.05)
    inner = np.r_[strong, attacks]
    inner = inner[(inner > start+.10) & (inner < end-.08)]
    if any(np.min(abs(starts-onset)) > .08 for onset in inner):
        return None
    starts[0] = start
    # A clearly separate off-beat note inside a long beat must survive.
    for a, b in zip(starts, [*starts[1:], end]):
        if any(n.duration_seconds >= .18 and n.start_seconds > a+.08 and n.end_seconds < b-.08
               for n in phrase):
            return None
    return _PulsePlan(beat, subdivided, peaks, starts, np.r_[fast, False])


def _subdivision_pitches(plan, end, time, pitch):
    beat, _, peaks, starts, fast = plan
    centers = []
    for peak, stop, short in zip(peaks, [*starts[1:], end], fast):
        # Rapid notes often slide toward the next pitch during their release.
        # Longer notes give a wider stable interval after the initial scoop.
        left, right = ((peak-.02, peak+.035) if short else
                       (peak+.02, peak+.72*min(stop-peak, beat)))
        window = pitch[(time >= left-.0001) & (time <= right+.0001)]
        voiced = window[np.isfinite(window)]
        if len(voiced) < max(4, .7*len(window)):
            return None
        center = np.median(voiced if short else dominant_pitch_region(voiced))
        if not short and abs(voiced[0]-center) > 1.:
            # Give a slow scoop time to arrive. Measure the settled portion
            # after the voice first reaches the neighborhood of its target.
            extended = pitch[(time >= left) & (time <= peak+.85*min(stop-peak, beat))]
            extended = extended[np.isfinite(extended)]
            arrived = np.flatnonzero(abs(extended-center) <= .5)
            if len(arrived):
                center = np.median(dominant_pitch_region(extended[arrived[0]:]))
        centers.append(center)
    return np.asarray(centers)


def _recover_subdivisions(phrases, frames, time, flux, strong, possible, attacks):
    peaks, _ = find_peaks(flux, height=.24, prominence=.10, distance=13)
    peak_times = time[peaks]
    plans = [_subdivision_plan(ph, peak_times, strong, possible, attacks) for ph in phrases]
    if not any(plan and plan.subdivided for plan in plans):
        return None
    pitch = np.array([f.midi if f.voiced and f.voiced_probability >= .75 else np.nan for f in frames])
    centers = [None if plan is None else _subdivision_pitches(plan, ph[-1].end_seconds, time, pitch)
               for plan, ph in zip(plans, phrases)]
    result = []
    changed = False
    for i, (ph, plan, values) in enumerate(zip(phrases, plans, centers)):
        # Require a different phrase to establish the same beat independently,
        # with both regular notes and subdivisions represented across the pair.
        if values is None:
            result.extend(ph)
            continue
        peers = [j for j, other in enumerate(plans) if other and centers[j] is not None
                 and other.subdivided != plan.subdivided and abs(other.beat/plan.beat-1) <= .15]
        if not peers:
            result.extend(ph)
            continue
        # Estimate fractional tuning from the longer strikes in both phrases.
        anchors = np.concatenate([centers[j][~plans[j].fast] for j in [i, *peers]])
        tuning = np.mean(np.exp(2j*np.pi*anchors))
        offset = np.angle(tuning)/(2*np.pi) if abs(tuning) >= .4 else 0.
        tuned = values-offset
        keys = np.clip(np.rint(tuned), 36, 84).astype(int)
        # A borderline strike and an adjacent, clearly pitched strike can
        # share a key even when independent rounding puts them on either side.
        for n in np.flatnonzero(abs(keys-tuned) > .40):
            neighbors = [j for j in (n-1, n+1) if 0 <= j < len(keys)
                         and abs(tuned[j]-keys[j]) < .25 and abs(values[n]-values[j]) < .46]
            supported = {keys[j] for j in neighbors}
            if len(supported) == 1:
                keys[n] = supported.pop()
        starts = plan.starts
        for key, a, b in zip(keys, starts, [*starts[1:], ph[-1].end_seconds]):
            result.append(DetectedNote(name=librosa.midi_to_note(key, unicode=False), pitch=int(key),
                start_seconds=round(float(a), 4), end_seconds=round(float(b), 4),
                duration_seconds=round(float(b-a), 4), velocity=ph[0].velocity, boundary_reason='onset'))
        changed = True
    return result if changed else None


def recover_pulsed_phrases(notes: list[DetectedNote], frames: list[PitchFrame], attacks=(),
                           strong=(), possible=()) -> list[DetectedNote]:
    phrases = []
    for note in notes:
        if not phrases or note.start_seconds - phrases[-1][-1].end_seconds > .11:
            phrases.append([])
        phrases[-1].append(note)
    if len(phrases) < 2:
        return notes

    time = np.array([f.time_seconds for f in frames])
    flux = np.array([f.onset_strength for f in frames])
    peaks, _ = find_peaks(flux, height=.26, distance=13, prominence=.10)
    trains = []
    phrase_peaks = []
    for phrase in phrases:
        start, end = phrase[0].start_seconds, phrase[-1].end_seconds
        local = peaks[(time[peaks] >= start - .02) & (time[peaks] < end - .06)]
        phrase_peaks.append(time[local])
        trains.append(_pulse_train(time[local], flux[local], start, end))

    # Require independent long phrases to support the same pulse before
    # revising even a short phrase. A lone vibrato or tremolo is ambiguous.
    periods = [train[2] for train in trains if train is not None and len(train[1]) >= 5]
    if len(periods) < 2:
        if len(possible):
            recovered = _recover_subdivisions(phrases, frames, time, flux, np.asarray(strong),
                                              np.asarray(possible), np.asarray(attacks))
            if recovered is not None:
                return recovered
        return notes
    beat = np.median(periods)
    if np.count_nonzero(abs(np.asarray(periods) - beat) <= .18 * beat) < 2:
        return notes

    pitch = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .55
                      else np.nan for f in frames])
    recovered = []
    for phrase, train, local in zip(phrases, trains, phrase_peaks):
        if train is None:
            recovered.extend(_merge_between_pulses(phrase, local, beat, np.r_[attacks, strong]))
            continue
        if abs(train[2] - beat) > .25 * beat:
            recovered.extend(phrase)
            continue
        # The spectral-flux maximum lags the audible beginning of the strike.
        bounds = [phrase[0].start_seconds, *(train[1][1:] - .05), phrase[-1].end_seconds]
        replacements = []
        for start, end, peak in zip(bounds, bounds[1:], train[1]):
            duration = end - start
            core = pitch[(time >= max(start + .03, peak - .03))
                         & (time <= min(end - .04, peak + .38 * duration))]
            voiced = core[np.isfinite(core)]
            if len(voiced) < max(6, .50 * len(core)):
                break
            # A pitch slide or an early approach to the next attack can skew the
            # median. Prefer the densest pitch region inside the voiced core.
            neighborhood = dominant_pitch_region(voiced)
            if len(neighborhood) < .50 * len(voiced):
                break
            key = int(np.clip(np.rint(np.median(neighborhood)), 36, 84))
            replacements.append(DetectedNote(name=librosa.midi_to_note(key, unicode=False), pitch=key,
                start_seconds=round(start, 4), end_seconds=round(end, 4), duration_seconds=round(duration, 4),
                velocity=phrase[0].velocity, boundary_reason='onset'))
        recovered.extend(replacements if len(replacements) == len(bounds) - 1 else phrase)
    return recovered
