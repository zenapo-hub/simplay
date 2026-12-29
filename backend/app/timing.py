from dataclasses import dataclass
import math
from statistics import mean, median

import numpy as np

from app.config import MelodyConfig
from app.models import DetectedNote, PitchFrame
from app.note_timeline import inspect_monophonic_notes


MAX_RAPID_NOTE_SECONDS = 0.35
MAX_RAPID_GAP_SECONDS = 0.23
MIN_RAPID_TRANSITIONS = 2
MIN_GAP_ENERGY_RATIO = 0.25


@dataclass(frozen=True)
class TimingDiagnostics:
    note_count: int
    rapid_note_count: int
    total_note_seconds: float
    acoustic_activity_seconds: float
    activity_covered_seconds: float
    missed_activity_seconds: float
    activity_recall: float
    note_activity_precision: float
    onset_aligned_note_count: int
    mean_onset_delay_seconds: float | None
    timeline_issue_count: int


def repair_rapid_phrase_boundaries(
    frames: list[PitchFrame], notes: list[DetectedNote], config: MelodyConfig
) -> list[DetectedNote]:
    repaired = [note.model_copy(deep=True) for note in notes]
    candidates: list[tuple[int, float] | None] = []
    modified_note_indexes: set[int] = set()

    for index, (left, right) in enumerate(zip(repaired, repaired[1:])):
        gap = right.start_seconds - left.end_seconds
        if (
            left.pitch == right.pitch
            or left.duration_seconds > MAX_RAPID_NOTE_SECONDS
            or not 0 < gap <= MAX_RAPID_GAP_SECONDS
        ):
            candidates.append(None)
            continue

        gap_frames = [
            frame
            for frame in frames
            if left.end_seconds <= frame.time_seconds <= right.start_seconds
        ]
        context = [
            frame
            for frame in frames
            if left.end_seconds - config.repeated_note_energy_lookback_seconds
            <= frame.time_seconds
            <= right.start_seconds + config.repeated_note_energy_lookback_seconds
        ]
        if not gap_frames or not context:
            candidates.append(None)
            continue

        attack = max(gap_frames, key=lambda frame: frame.onset_strength)
        local_peak_rms = max(frame.rms for frame in context)
        has_continuous_energy = (
            local_peak_rms > 0
            and median(frame.rms for frame in gap_frames)
            >= local_peak_rms * MIN_GAP_ENERGY_RATIO
        )
        candidates.append(
            (index, attack.time_seconds)
            if attack.onset_strength >= config.repeated_note_onset_threshold
            and has_continuous_energy
            else None
        )

    run_start = 0
    while run_start < len(candidates):
        if candidates[run_start] is None:
            run_start += 1
            continue
        run_end = run_start
        while run_end + 1 < len(candidates) and candidates[run_end + 1] is not None:
            run_end += 1
        if run_end - run_start + 1 >= MIN_RAPID_TRANSITIONS:
            first_candidate = candidates[run_start]
            if first_candidate is None:
                run_start = run_end + 1
                continue
            first_note_index = first_candidate[0]
            first_note = repaired[first_note_index]
            lead_in_frames = [
                frame
                for frame in frames
                if first_note.start_seconds - MAX_RAPID_GAP_SECONDS
                <= frame.time_seconds
                <= first_note.start_seconds
            ]
            if lead_in_frames:
                attack = max(lead_in_frames, key=lambda frame: frame.onset_strength)
                local_peak_rms = max(frame.rms for frame in lead_in_frames)
                active_lead_in = [
                    frame.rms
                    for frame in lead_in_frames
                    if attack.time_seconds <= frame.time_seconds
                ]
                if (
                    attack.onset_strength >= config.repeated_note_onset_threshold
                    and local_peak_rms > 0
                    and active_lead_in
                    and median(active_lead_in) >= local_peak_rms * MIN_GAP_ENERGY_RATIO
                ):
                    first_note.start_seconds = round(attack.time_seconds, 3)
                    modified_note_indexes.add(first_note_index)
            for candidate_index in range(run_start, run_end + 1):
                candidate = candidates[candidate_index]
                if candidate is None:
                    continue
                note_index, boundary = candidate
                repaired[note_index].end_seconds = round(boundary, 3)
                repaired[note_index + 1].start_seconds = round(boundary, 3)
                modified_note_indexes.update({note_index, note_index + 1})
        run_start = run_end + 1

    for note_index in modified_note_indexes:
        note = repaired[note_index]
        note.duration_seconds = round(note.end_seconds - note.start_seconds, 3)
    return repaired


def _attack_times(frames: list[PitchFrame], config: MelodyConfig) -> list[float]:
    frame_seconds = config.hop_length / config.sample_rate
    lookback = max(
        1, math.ceil(config.repeated_note_energy_lookback_seconds / frame_seconds)
    )
    attacks = []
    for index, frame in enumerate(frames):
        previous = frames[max(0, index - lookback) : index]
        if (
            previous
            and frame.onset_strength >= config.repeated_note_onset_threshold
            and min(item.rms for item in previous)
            <= frame.rms * config.repeated_note_rms_dip_ratio
        ):
            attacks.append(frame.time_seconds)
    return attacks


def diagnose_timing(
    frames: list[PitchFrame], notes: list[DetectedNote], config: MelodyConfig
) -> TimingDiagnostics:
    if not frames:
        return TimingDiagnostics(0, 0, 0, 0, 0, 0, 0, 0, 0, None, len(inspect_monophonic_notes(notes)))

    frame_seconds = config.hop_length / config.sample_rate
    rms_values = np.asarray([frame.rms for frame in frames])
    floor = float(np.percentile(rms_values, 20))
    peak = float(np.percentile(rms_values, 95))
    activity_threshold = floor + (peak - floor) * 0.15
    active = [frame.rms >= activity_threshold for frame in frames]
    covered = [
        any(note.start_seconds <= frame.time_seconds < note.end_seconds for note in notes)
        for frame in frames
    ]
    activity_frames = sum(active)
    covered_frames = sum(covered)
    covered_activity_frames = sum(
        is_active and is_covered for is_active, is_covered in zip(active, covered, strict=True)
    )

    attacks = _attack_times(frames, config)
    alignment_window = max(0.12, config.stable_pitch_duration_seconds + frame_seconds)
    onset_delays = []
    for note in notes:
        nearby = [attack for attack in attacks if abs(note.start_seconds - attack) <= alignment_window]
        if nearby:
            attack = min(nearby, key=lambda value: abs(note.start_seconds - value))
            onset_delays.append(note.start_seconds - attack)

    total_note_seconds = sum(note.duration_seconds for note in notes)
    acoustic_activity_seconds = activity_frames * frame_seconds
    activity_covered_seconds = covered_activity_frames * frame_seconds
    missed_activity_seconds = (activity_frames - covered_activity_frames) * frame_seconds
    return TimingDiagnostics(
        note_count=len(notes),
        rapid_note_count=sum(note.duration_seconds <= 0.35 for note in notes),
        total_note_seconds=round(total_note_seconds, 4),
        acoustic_activity_seconds=round(acoustic_activity_seconds, 4),
        activity_covered_seconds=round(activity_covered_seconds, 4),
        missed_activity_seconds=round(missed_activity_seconds, 4),
        activity_recall=round(covered_activity_frames / activity_frames, 4) if activity_frames else 0,
        note_activity_precision=round(covered_activity_frames / covered_frames, 4) if covered_frames else 0,
        onset_aligned_note_count=len(onset_delays),
        mean_onset_delay_seconds=round(mean(onset_delays), 4) if onset_delays else None,
        timeline_issue_count=len(inspect_monophonic_notes(notes)),
    )
