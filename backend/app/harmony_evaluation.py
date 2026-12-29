import json
from hashlib import sha256
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.harmonization import harmonize
from app.models import DetectedNote, HarmonizationRequest, HarmonizationResponse


class HarmonyFixture(BaseModel):
    name: str
    notes: list[DetectedNote]
    expected_tonic_offset_from_first: int | None = None
    expected_mode: str | None = None
    required_roman_sequence: list[str] | None = None


class HarmonyEvaluationCheck(BaseModel):
    name: str
    passed: bool
    detail: str


class HarmonyEvaluationCase(BaseModel):
    fixture: str
    transposition: int
    passed: bool
    average_chord_tone_coverage: float
    average_harmonic_compatibility: float
    checks: list[HarmonyEvaluationCheck]


class HarmonyEvaluationReport(BaseModel):
    evaluator_version: str = "poc2-harmony-v1"
    passed: bool
    total_cases: int
    passed_cases: int
    average_chord_tone_coverage: float
    minimum_case_chord_tone_coverage: float
    average_harmonic_compatibility: float
    minimum_case_harmonic_compatibility: float
    cases: list[HarmonyEvaluationCase]


class PersistedHarmonyCase(BaseModel):
    recording_id: str
    reference_id: str
    eligible: bool
    passed: bool | None
    note_count: int
    average_chord_tone_coverage: float | None = None
    average_harmonic_compatibility: float | None = None
    failures: list[str] = Field(default_factory=list)


class PersistedHarmonyReport(BaseModel):
    source_batch_experiment_id: str
    total_recordings: int
    eligible_recordings: int
    passed_recordings: int
    average_chord_tone_coverage: float
    minimum_recording_chord_tone_coverage: float
    average_harmonic_compatibility: float
    minimum_recording_harmonic_compatibility: float
    passed: bool
    cases: list[PersistedHarmonyCase]


class HarmonyClosureReport(BaseModel):
    created_at: str
    harmonizer_version: str = "symbolic-harmonizer/1"
    harmonizer_code_sha256: str
    evaluator_code_sha256: str
    source_batch_sha256: str
    synthetic: HarmonyEvaluationReport
    persisted_clean_melodies: PersistedHarmonyReport
    passed: bool


def _notes(
    pitches: list[int],
    durations: list[float] | None = None,
    gaps: list[float] | None = None,
) -> list[DetectedNote]:
    durations = durations or [0.5] * len(pitches)
    gaps = gaps or [0.0] * len(pitches)
    start = 0.0
    result = []
    for pitch, duration, gap in zip(pitches, durations, gaps, strict=True):
        start += gap
        result.append(
            DetectedNote(
                name=str(pitch),
                pitch=pitch,
                start_seconds=start,
                end_seconds=start + duration,
                duration_seconds=duration,
                velocity=96,
                boundary_reason="onset",
            )
        )
        start += duration
    return result


HARMONY_FIXTURES = (
    HarmonyFixture(
        name="major",
        notes=_notes([60, 64, 67, 72], [0.5, 0.5, 0.5, 1.0]),
        expected_tonic_offset_from_first=0,
        expected_mode="major",
        required_roman_sequence=["I", "V", "I"],
    ),
    HarmonyFixture(
        name="minor",
        notes=_notes([57, 60, 64, 69], [0.5, 0.5, 0.5, 1.0]),
        expected_tonic_offset_from_first=0,
        expected_mode="minor",
        required_roman_sequence=["i", "V", "i"],
    ),
    HarmonyFixture(name="ambiguous_modal", notes=_notes([62, 65, 67, 69, 72, 74])),
    HarmonyFixture(name="ambiguous_tritone", notes=_notes([60, 66], [1.0, 1.0])),
    HarmonyFixture(name="repeated", notes=_notes([60, 60, 60, 67, 60])),
    HarmonyFixture(name="sustained", notes=_notes([60, 67], [2.0, 2.5])),
    HarmonyFixture(name="rests", notes=_notes([60, 64, 67], gaps=[0.0, 0.5, 0.75])),
    HarmonyFixture(
        name="passing_tones",
        notes=_notes(
            [60, 62, 64, 65, 67, 69, 71, 72],
            [1, 0.2, 1, 0.2, 1, 0.2, 0.2, 1],
        ),
    ),
    HarmonyFixture(
        name="chromatic",
        notes=_notes([60, 61, 64, 66, 67, 71, 72], [1, 0.2, 0.8, 0.2, 1, 0.2, 1]),
    ),
)


def _check(name: str, passed: bool, detail: str) -> HarmonyEvaluationCheck:
    return HarmonyEvaluationCheck(name=name, passed=passed, detail=detail)


def _timeline_is_valid(result: HarmonizationResponse) -> bool:
    start = min(note.start_seconds for note in result.source_melody)
    end = max(note.end_seconds for note in result.source_melody)
    return all(
        option.chords
        and option.chords[0].start_seconds == start
        and option.chords[-1].end_seconds == end
        and all(
            left.end_seconds == right.start_seconds
            for left, right in zip(option.chords, option.chords[1:])
        )
        and all(event.end_seconds > event.start_seconds for event in option.chords)
        and all(
            not any(
                note.start_seconds < boundary < note.end_seconds
                for note in result.source_melody
            )
            for boundary in [event.end_seconds for event in option.chords[:-1]]
        )
        for option in result.options
    )


def _signatures(result: HarmonizationResponse) -> set[tuple[tuple[int, str], ...]]:
    return {
        tuple((event.root_pitch_class, event.quality) for event in option.chords)
        for option in result.options
    }


def _invariant(
    base: HarmonizationResponse, shifted: HarmonizationResponse, offset: int
) -> bool:
    return (
        shifted.key.selected.mode == base.key.selected.mode
        and shifted.key.selected.tonic_pitch_class
        == (base.key.selected.tonic_pitch_class + offset) % 12
        and all(
            shifted_option.score == base_option.score
            and shifted_option.chord_tone_coverage == base_option.chord_tone_coverage
            and shifted_option.harmonic_compatibility == base_option.harmonic_compatibility
            and [event.roman_numeral for event in shifted_option.chords]
            == [event.roman_numeral for event in base_option.chords]
            and [event.quality for event in shifted_option.chords]
            == [event.quality for event in base_option.chords]
            and [
                (event.start_seconds, event.end_seconds)
                for event in shifted_option.chords
            ]
            == [
                (event.start_seconds, event.end_seconds)
                for event in base_option.chords
            ]
            and [event.root_pitch_class for event in shifted_option.chords]
            == [
                (event.root_pitch_class + offset) % 12
                for event in base_option.chords
            ]
            for base_option, shifted_option in zip(base.options, shifted.options, strict=True)
        )
    )


def evaluate_harmonizer() -> HarmonyEvaluationReport:
    cases = []
    for fixture in HARMONY_FIXTURES:
        base = harmonize(HarmonizationRequest(notes=fixture.notes))
        for offset in range(12):
            notes = [
                note.model_copy(update={"pitch": note.pitch + offset})
                for note in fixture.notes
            ]
            request = HarmonizationRequest(notes=notes)
            first = harmonize(request)
            second = harmonize(request)
            source_dump = [note.model_dump() for note in notes]
            average_coverage = round(
                sum(option.chord_tone_coverage for option in first.options) / len(first.options),
                2,
            )
            average_compatibility = round(
                sum(option.harmonic_compatibility for option in first.options) / len(first.options),
                2,
            )
            checks = [
                _check(
                    "exact_melody_equality",
                    [note.model_dump() for note in first.source_melody] == source_dump,
                    "source_melody must equal the locked request notes",
                ),
                _check(
                    "repeated_run_determinism",
                    first.model_dump() == second.model_dump(),
                    "identical requests must produce identical serialized responses",
                ),
                _check(
                    "valid_gap_free_timeline",
                    _timeline_is_valid(first),
                    "chords cover the melody without unsafe boundaries",
                ),
                _check(
                    "bounded_harmonic_rhythm",
                    all(len(option.chords) <= 4 for option in first.options),
                    "a short melody must use no more than four chord regions",
                ),
                _check(
                    "three_distinct_options",
                    len(first.options) == 3 and len(_signatures(first)) == 3,
                    "exactly three progression signatures are required",
                ),
                _check(
                    "fixed_key_expectation",
                    fixture.expected_mode is None
                    or (
                        first.key.selected.mode == fixture.expected_mode
                        and first.key.selected.tonic_pitch_class
                        == (
                            notes[0].pitch
                            + (fixture.expected_tonic_offset_from_first or 0)
                        )
                        % 12
                    ),
                    "unambiguous fixtures must infer their fixed expected key",
                ),
                _check(
                    "fixed_function_expectation",
                    fixture.required_roman_sequence is None
                    or any(
                        [event.roman_numeral for event in option.chords]
                        == fixture.required_roman_sequence
                        for option in first.options
                    ),
                    "top three must include the fixture's fixed expected harmonic function",
                ),
                _check(
                    "chord_tone_coverage",
                    all(0 <= option.chord_tone_coverage <= 100 for option in first.options)
                    and average_coverage >= 55,
                    "fixture-average chord-tone coverage must be at least 55%",
                ),
                _check(
                    "harmonic_compatibility",
                    all(0 <= option.harmonic_compatibility <= 100 for option in first.options)
                    and average_compatibility >= 75,
                    "fixture-average harmonic compatibility must be at least 75%",
                ),
                _check(
                    "tonic_ending_availability",
                    any(option.chords[-1].roman_numeral.lower() == "i" for option in first.options),
                    "at least one option must provide tonic closure",
                ),
                _check(
                    "transposition_invariance",
                    _invariant(base, first, offset),
                    "roots transpose while function and scores remain stable",
                ),
            ]
            cases.append(
                HarmonyEvaluationCase(
                    fixture=fixture.name,
                    transposition=offset,
                    passed=all(check.passed for check in checks),
                    average_chord_tone_coverage=average_coverage,
                    average_harmonic_compatibility=average_compatibility,
                    checks=checks,
                )
            )
    average_coverage = round(
        sum(case.average_chord_tone_coverage for case in cases) / len(cases), 2
    )
    average_compatibility = round(
        sum(case.average_harmonic_compatibility for case in cases) / len(cases), 2
    )
    aggregate_gate_passed = average_coverage >= 70 and average_compatibility >= 90
    return HarmonyEvaluationReport(
        passed=all(case.passed for case in cases) and aggregate_gate_passed,
        total_cases=len(cases),
        passed_cases=sum(case.passed for case in cases),
        average_chord_tone_coverage=average_coverage,
        minimum_case_chord_tone_coverage=min(
            case.average_chord_tone_coverage for case in cases
        ),
        average_harmonic_compatibility=average_compatibility,
        minimum_case_harmonic_compatibility=min(
            case.average_harmonic_compatibility for case in cases
        ),
        cases=cases,
    )


def evaluate_persisted_clean_melodies(batch_path: Path) -> PersistedHarmonyReport:
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    rows = batch["configurations"][0]["per_recording"]
    cases = []
    eligible_coverages = []
    eligible_compatibilities = []
    for row in rows:
        notes = [DetectedNote.model_validate(note) for note in row["detected_notes"]]
        if len(notes) < 2:
            cases.append(
                PersistedHarmonyCase(
                    recording_id=row["recording_id"],
                    reference_id=row["reference_id"],
                    eligible=False,
                    passed=None,
                    note_count=len(notes),
                    failures=["Fewer than two locked Clean Melody notes; harmonization is not applicable"],
                )
            )
            continue
        source_dump = [note.model_dump() for note in notes]
        first = harmonize(HarmonizationRequest(notes=notes))
        second = harmonize(HarmonizationRequest(notes=notes))
        average_coverage = round(
            sum(option.chord_tone_coverage for option in first.options) / len(first.options), 2
        )
        average_compatibility = round(
            sum(option.harmonic_compatibility for option in first.options) / len(first.options), 2
        )
        failures = []
        if [note.model_dump() for note in first.source_melody] != source_dump:
            failures.append("Locked Clean Melody changed")
        if first.model_dump() != second.model_dump():
            failures.append("Output was nondeterministic")
        if not _timeline_is_valid(first):
            failures.append("Chord timeline was invalid")
        if any(len(option.chords) > 4 for option in first.options):
            failures.append("Harmonic rhythm exceeded four chord regions")
        if len(first.options) != 3 or len(_signatures(first)) != 3:
            failures.append("Three distinct options were not produced")
        if average_coverage < 55:
            failures.append("Chord-tone coverage was below 55%")
        if average_compatibility < 75:
            failures.append("Harmonic compatibility was below 75%")
        if not any(option.chords[-1].roman_numeral.lower() == "i" for option in first.options):
            failures.append("No tonic-ending option was produced")
        eligible_coverages.append(average_coverage)
        eligible_compatibilities.append(average_compatibility)
        cases.append(
            PersistedHarmonyCase(
                recording_id=row["recording_id"],
                reference_id=row["reference_id"],
                eligible=True,
                passed=not failures,
                note_count=len(notes),
                average_chord_tone_coverage=average_coverage,
                average_harmonic_compatibility=average_compatibility,
                failures=failures,
            )
        )
    eligible_cases = [case for case in cases if case.eligible]
    if not eligible_cases:
        return PersistedHarmonyReport(
            source_batch_experiment_id=batch["id"],
            total_recordings=len(cases),
            eligible_recordings=0,
            passed_recordings=0,
            average_chord_tone_coverage=0,
            minimum_recording_chord_tone_coverage=0,
            average_harmonic_compatibility=0,
            minimum_recording_harmonic_compatibility=0,
            passed=False,
            cases=cases,
        )
    average_coverage = round(sum(eligible_coverages) / len(eligible_coverages), 2)
    average_compatibility = round(
        sum(eligible_compatibilities) / len(eligible_compatibilities), 2
    )
    passed = (
        all(case.passed for case in eligible_cases)
        and average_coverage >= 70
        and average_compatibility >= 90
    )
    return PersistedHarmonyReport(
        source_batch_experiment_id=batch["id"],
        total_recordings=len(cases),
        eligible_recordings=len(eligible_cases),
        passed_recordings=sum(case.passed for case in eligible_cases),
        average_chord_tone_coverage=average_coverage,
        minimum_recording_chord_tone_coverage=min(eligible_coverages),
        average_harmonic_compatibility=average_compatibility,
        minimum_recording_harmonic_compatibility=min(eligible_compatibilities),
        passed=passed,
        cases=cases,
    )


def persist_harmony_evaluation(path: Path, batch_path: Path) -> HarmonyClosureReport:
    synthetic = evaluate_harmonizer()
    persisted = evaluate_persisted_clean_melodies(batch_path)
    report = HarmonyClosureReport(
        created_at=datetime.now(UTC).isoformat(),
        harmonizer_code_sha256=sha256(
            (Path(__file__).parent / "harmonization.py").read_bytes()
        ).hexdigest(),
        evaluator_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        source_batch_sha256=sha256(batch_path.read_bytes()).hexdigest(),
        synthetic=synthetic,
        persisted_clean_melodies=persisted,
        passed=synthetic.passed and persisted.passed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.model_dump(), indent=2) + "\n", encoding="utf-8")
    return report
