import math
from statistics import median

import librosa
import numpy as np

from app.config import MelodyConfig
from app.models import DetectedNote, PitchFrame


def track_pitch(audio: np.ndarray, config: MelodyConfig) -> list[PitchFrame]:
    frequencies, voiced_flags, voiced_probabilities = librosa.pyin(
        audio,
        fmin=config.fmin_hz,
        fmax=config.fmax_hz,
        sr=config.sample_rate,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
        fill_na=np.nan,
    )
    times = librosa.times_like(frequencies, sr=config.sample_rate, hop_length=config.hop_length)
    onset_strengths = librosa.onset.onset_strength(
        y=audio, sr=config.sample_rate, hop_length=config.hop_length
    )
    rms_values = librosa.feature.rms(
        y=audio, frame_length=config.frame_length, hop_length=config.hop_length
    )[0]
    onset_peak = float(np.max(onset_strengths)) if len(onset_strengths) else 0
    if onset_peak > 0:
        onset_strengths = onset_strengths / onset_peak

    frames = []
    for index, (time, frequency, voiced, probability) in enumerate(
        zip(times, frequencies, voiced_flags, voiced_probabilities, strict=True)
    ):
        has_pitch = bool(voiced) and math.isfinite(float(frequency))
        probability_value = float(probability)
        if not math.isfinite(probability_value):
            probability_value = 0
        frequency_hz = round(float(frequency), 3) if has_pitch else None
        midi = round(float(librosa.hz_to_midi(frequency)), 3) if has_pitch else None
        frames.append(
            PitchFrame(
                time_seconds=round(float(time), 4),
                frequency_hz=frequency_hz,
                midi=midi,
                voiced=bool(voiced),
                voiced_probability=max(0, min(1, round(probability_value, 4))),
                onset_strength=round(float(onset_strengths[index]), 4) if index < len(onset_strengths) else 0,
                rms=round(float(rms_values[index]), 5) if index < len(rms_values) else 0,
            )
        )
    return frames


def _smoothed_pitches(frames: list[PitchFrame], config: MelodyConfig) -> list[float | None]:
    accepted = [
        frame.midi
        if frame.voiced
        and frame.midi is not None
        and frame.voiced_probability >= config.voiced_probability_threshold
        else None
        for frame in frames
    ]
    left_radius = (config.median_filter_frames - 1) // 2
    right_radius = config.median_filter_frames // 2
    smoothed: list[float | None] = []

    for index, pitch in enumerate(accepted):
        if pitch is None:
            smoothed.append(None)
            continue
        window = accepted[
            max(0, index - left_radius) : index + right_radius + 1
        ]
        smoothed.append(float(median(value for value in window if value is not None)))
    return smoothed


def clean_pitch_frames(
    frames: list[PitchFrame],
    config: MelodyConfig,
    *,
    backtrack_attacks: bool = False,
) -> list[DetectedNote]:
    if not frames:
        return []

    frame_seconds = config.hop_length / config.sample_rate
    stable_frames = max(1, math.ceil(config.stable_pitch_duration_seconds / frame_seconds))
    max_gap_frames = max(0, math.floor(config.max_unvoiced_gap_seconds / frame_seconds))
    pitches = _smoothed_pitches(frames, config)
    notes: list[DetectedNote] = []

    active_pitch: int | None = None
    active_start = 0.0
    active_last_voiced = 0.0
    active_probabilities: list[float] = []
    candidate_pitch: int | None = None
    candidate_start = 0.0
    candidate_start_index = 0
    candidate_count = 0
    candidate_probabilities: list[float] = []
    candidate_has_attack = False
    gap_count = 0
    active_boundary: str = "pitch"
    active_started_after_gap = False

    lookback_frames = max(
        1, math.ceil(config.repeated_note_energy_lookback_seconds / frame_seconds)
    )

    def has_attack(index: int) -> bool:
        frame = frames[index]
        previous = frames[max(0, index - lookback_frames) : index]
        if frame.onset_strength < config.repeated_note_onset_threshold or not previous:
            return False
        previous_rms = min(item.rms for item in previous)
        return previous_rms <= frame.rms * config.repeated_note_rms_dip_ratio

    def nearby_attack_index(index: int) -> int | None:
        start = max(0, index - stable_frames)
        attacks = [candidate for candidate in range(start, index + 1) if has_attack(candidate)]
        if not attacks:
            return None
        return max(attacks, key=lambda candidate: frames[candidate].onset_strength)

    def append_active(
        end: float, *, attack_support: bool = False, voicing_support: bool = False
    ) -> None:
        if active_pitch is None:
            return
        duration = max(0, end - active_start)
        mean_probability = sum(active_probabilities) / len(active_probabilities) if active_probabilities else 0.8
        confident_boundary = (
            voicing_support
            and active_started_after_gap
            and mean_probability >= min(0.8, config.voiced_probability_threshold + 0.1)
        )
        supported = (
            active_boundary == "onset" and (attack_support or voicing_support)
        ) or (
            active_started_after_gap and (attack_support or confident_boundary)
        )
        supported_minimum = stable_frames * frame_seconds
        if duration < config.minimum_note_duration_seconds and not (
            supported and duration + 1e-9 >= supported_minimum
        ):
            return
        notes.append(
            DetectedNote(
                name=librosa.midi_to_note(active_pitch, unicode=False),
                pitch=active_pitch,
                start_seconds=round(active_start, 3),
                end_seconds=round(end, 3),
                duration_seconds=round(duration, 3),
                velocity=max(1, min(127, round(mean_probability * 127))),
                boundary_reason=active_boundary,
            )
        )

    for index, (frame, smoothed_pitch) in enumerate(zip(frames, pitches, strict=True)):
        if smoothed_pitch is None:
            candidate_pitch = None
            candidate_count = 0
            candidate_probabilities = []
            candidate_has_attack = False
            if active_pitch is not None:
                gap_count += 1
                if gap_count > max_gap_frames:
                    append_active(active_last_voiced + frame_seconds, voicing_support=True)
                    active_pitch = None
                    active_probabilities = []
            continue

        gap_count = 0
        rounded_pitch = round(smoothed_pitch)
        if active_pitch is not None and abs(smoothed_pitch - active_pitch) <= config.pitch_tolerance_semitones:
            if (
                frame.time_seconds - active_start >= config.repeated_note_min_interval_seconds
                and has_attack(index)
            ):
                append_active(frame.time_seconds, attack_support=True)
                active_start = frame.time_seconds
                active_boundary = "onset"
                active_started_after_gap = False
                active_probabilities = []
            active_last_voiced = frame.time_seconds
            active_probabilities.append(frame.voiced_probability)
            candidate_pitch = None
            candidate_count = 0
            candidate_probabilities = []
            candidate_has_attack = False
            continue

        if candidate_pitch == rounded_pitch:
            candidate_count += 1
            candidate_probabilities.append(frame.voiced_probability)
        else:
            candidate_pitch = rounded_pitch
            candidate_start = frame.time_seconds
            candidate_start_index = index
            candidate_count = 1
            candidate_probabilities = [frame.voiced_probability]
            candidate_has_attack = (
                nearby_attack_index(index) is not None
                if backtrack_attacks
                else has_attack(index)
            )

        if candidate_count < stable_frames:
            continue

        attack_index = nearby_attack_index(candidate_start_index) if backtrack_attacks else None
        if attack_index is not None:
            candidate_start = frames[attack_index].time_seconds
            candidate_has_attack = True
        had_active_pitch = active_pitch is not None
        if had_active_pitch:
            append_active(candidate_start, attack_support=candidate_has_attack)
        active_pitch = candidate_pitch
        active_start = candidate_start
        active_last_voiced = frame.time_seconds
        active_probabilities = candidate_probabilities
        active_boundary = "onset" if candidate_has_attack else "pitch"
        active_started_after_gap = not had_active_pitch
        candidate_pitch = None
        candidate_count = 0
        candidate_probabilities = []
        candidate_has_attack = False

    if active_pitch is not None:
        append_active(active_last_voiced + frame_seconds)

    short_neighbor_window = max(0.35, config.merge_gap_seconds * 2)
    def supports_short_note(index: int, note: DetectedNote) -> bool:
        previous = notes[index - 1] if index > 0 else None
        following = notes[index + 1] if index + 1 < len(notes) else None
        previous_is_close = (
            previous is not None
            and note.start_seconds - previous.end_seconds <= short_neighbor_window
        )
        following_is_close = (
            following is not None
            and following.start_seconds - note.end_seconds <= short_neighbor_window
        )
        if backtrack_attacks and note.boundary_reason == "onset":
            is_drift_head = (
                following is not None
                and abs(note.pitch - following.pitch) == 1
                and following.start_seconds - note.end_seconds <= frame_seconds * 1.5
                and following.duration_seconds >= note.duration_seconds * 3
            )
            is_semitone_bridge = (
                previous is not None
                and following is not None
                and note.pitch - previous.pitch == following.pitch - note.pitch
                and abs(note.pitch - previous.pitch) == 1
            )
            return (previous_is_close or following_is_close) and (
                not is_semitone_bridge or is_drift_head
            )
        if previous is None or following is None:
            return previous_is_close or following_is_close
        neighboring_short_note = (
            previous.duration_seconds < config.minimum_note_duration_seconds
            or following.duration_seconds < config.minimum_note_duration_seconds
        )
        return previous_is_close and following_is_close and neighboring_short_note

    notes = [
        note
        for index, note in enumerate(notes)
        if note.duration_seconds >= config.minimum_note_duration_seconds
        or supports_short_note(index, note)
    ]

    consolidated: list[DetectedNote] = []
    index = 0
    while index < len(notes):
        first = notes[index]
        if index + 1 < len(notes):
            following = notes[index + 1]
            is_onset_drift_head = (
                first.boundary_reason == "onset"
                and abs(first.pitch - following.pitch) == 1
                and following.start_seconds - first.end_seconds <= frame_seconds * 1.5
                and following.duration_seconds >= first.duration_seconds * 3
            )
            if is_onset_drift_head:
                following.start_seconds = first.start_seconds
                following.duration_seconds = round(
                    following.end_seconds - following.start_seconds, 3
                )
                following.velocity = round((first.velocity + following.velocity) / 2)
                following.boundary_reason = "onset"
                consolidated.append(following)
                index += 2
                continue
        if index + 2 < len(notes):
            middle = notes[index + 1]
            last = notes[index + 2]
            is_semitone_drift = (
                first.pitch == last.pitch
                and abs(middle.pitch - first.pitch) == 1
                and middle.boundary_reason != "onset"
                and last.boundary_reason != "onset"
                and middle.start_seconds - first.end_seconds <= frame_seconds * 1.5
                and last.start_seconds - middle.end_seconds <= frame_seconds * 1.5
            )
            if is_semitone_drift:
                first.end_seconds = last.end_seconds
                first.duration_seconds = round(first.end_seconds - first.start_seconds, 3)
                first.velocity = round((first.velocity + middle.velocity + last.velocity) / 3)
                consolidated.append(first)
                index += 3
                continue
        consolidated.append(first)
        index += 1

    merged: list[DetectedNote] = []
    for note in consolidated:
        previous = merged[-1] if merged else None
        is_drift_tail = (
            previous
            and abs(previous.pitch - note.pitch) == 1
            and note.boundary_reason != "onset"
            and note.start_seconds - previous.end_seconds <= frame_seconds * 1.5
            and previous.duration_seconds >= 0.5
            and previous.duration_seconds >= note.duration_seconds * 3
        )
        if (
            previous
            and (
                is_drift_tail
                or (
                    previous.pitch == note.pitch
                    and note.boundary_reason != "onset"
                    and note.start_seconds - previous.end_seconds <= config.merge_gap_seconds
                )
            )
        ):
            previous.end_seconds = note.end_seconds
            previous.duration_seconds = round(previous.end_seconds - previous.start_seconds, 3)
            previous.velocity = round((previous.velocity + note.velocity) / 2)
        else:
            merged.append(note)
    return merged
