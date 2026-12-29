"""Harmonic attenuation and repeat timing for humming with quiet accompaniment."""
import librosa
import numpy as np


def reduce_voice(audio, sr):
    # Bound spectral memory for uploads longer than a microphone take. Keep
    # context on both sides so internal chunk edges have full pitch windows.
    chunk = sr * 30
    if len(audio) <= chunk:
        return _reduce_chunk(audio, sr)
    result = np.empty_like(audio)
    for start in range(0, len(audio), chunk):
        end = min(len(audio), start + chunk)
        left = max(0, start - 2048)
        right = min(len(audio), end + 2048)
        result[start:end] = _reduce_chunk(audio[left:right], sr)[start-left:end-left]
    return result


def _reduce_chunk(audio, sr):
    step, size = 256, 2048
    spectrum = librosa.stft(audio, n_fft=size, hop_length=step)
    pitches = librosa.yin(audio, fmin=70, fmax=700, sr=sr, frame_length=size, hop_length=step)
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=size)
    for frame, pitch in enumerate(pitches):
        harmonic = np.rint(frequencies / pitch)
        distance = abs(frequencies - harmonic * pitch)
        width = np.maximum(1.25 * sr / size, .022 * frequencies)
        weight = np.exp(-.5 * (distance / width) ** 2) * (harmonic >= 1)
        magnitude = abs(spectrum[:, frame]) ** 2
        harmonic_share = np.dot(weight, magnitude) / max(magnitude.sum(), 1e-16)
        if harmonic_share > .65:
            spectrum[:, frame] *= 1 - .84 * weight
    return librosa.istft(spectrum, hop_length=step, length=len(audio))


def _attacks(strengths, amplitudes, active, hop):
    names = "C C# D D# E F F# G G# A A# B".split()
    labels = [root + suffix for suffix in ("", "m") for root in names]
    triads = np.array([[(root + n) % 12 for n in (0, third, 7)]
                       for third in (4, 3) for root in range(12)])
    attacks = []
    for frame in range(2, len(active) - 2):
        window = slice(frame, frame + 3)
        if not active[window].all():
            continue
        # Only tones that rise together and persist across the attack vote.
        rising = np.median(amplitudes[:, window], axis=1) > 2 * amplitudes[:, frame - 2]
        evidence = np.median(strengths[:, window], axis=1) * rising
        scores = evidence[triads].min(axis=1)
        winner = scores.argmax()
        if scores[winner] < .08 or np.partition(scores, -2)[-2] > .8 * scores[winner]:
            continue
        time = (frame - .5) * hop
        if not attacks or time - attacks[-1][0] >= .22:
            attacks.append((time, labels[winner]))
    return attacks


def refine(segments, strengths, amplitudes, active, frame_seconds):
    """Return onset regions in seconds using frozen baseline labels as anchors."""
    timeline = [{k: s[k] for k in ("start_seconds", "end_seconds", "chord")} for s in segments]
    for time, label in _attacks(strengths, amplitudes, active, frame_seconds):
        i = next((i for i, s in enumerate(segments) if s["start_seconds"] <= time < s["end_seconds"]), None)
        if i is None:
            continue
        base = segments[i]
        if base["chord"] == "Unclear":
            # Only the adjacent recognized regions can supply identity. A new
            # short attack can never act as the anchor for the next one.
            candidates = []
            if i and time - base["start_seconds"] <= 1.0:
                candidates.append(segments[i - 1]["chord"])
            if i + 1 < len(segments) and base["end_seconds"] - time <= 1.0:
                candidates.append(segments[i + 1]["chord"])
            if label not in candidates:
                continue
        elif base["chord"] != label:
            continue

        j = next(j for j, s in enumerate(timeline) if s["start_seconds"] <= time < s["end_seconds"])
        current = timeline[j]
        start, end = current["start_seconds"], current["end_seconds"]
        # The coarse label boundary and attack cue may describe the same
        # strike. Retiming across an unclear interval consumes that boundary.
        if current["chord"] == "Unclear" and j + 1 < len(timeline):
            following = timeline[j + 1]
            if following["chord"] == label and end - time <= .24:
                following["start_seconds"] = time
                current["end_seconds"] = time
                continue
        if current["chord"] == label and time - start <= .24:
            if j and timeline[j - 1]["chord"] == "Unclear":
                timeline[j - 1]["end_seconds"] = time
                current["start_seconds"] = time
            continue
        if any(s["chord"] == label and abs(s["start_seconds"] - time) <= .22 for s in timeline):
            continue
        attack_end = end if current["chord"] == label else min(end, time + 3 * frame_seconds)
        replacement = [{**current, "end_seconds": time},
                       {"chord": label, "start_seconds": time, "end_seconds": attack_end}]
        if attack_end < end:
            replacement.append({**current, "start_seconds": attack_end})
        timeline[j:j + 1] = replacement
    return [s for s in timeline if s["start_seconds"] < s["end_seconds"]]
