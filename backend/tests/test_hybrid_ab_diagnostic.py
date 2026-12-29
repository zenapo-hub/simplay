from app.humtrans_metrics import NoteEvent
from app.hybrid_ab_diagnostic import split_repeated_pyin_notes


def test_temporal_peaks_only_split_inside_a_stable_pyin_pitch() -> None:
    notes = [NoteEvent(60, 0.0, 0.5), NoteEvent(62, 0.5, 1.0)]
    hybrid, additions = split_repeated_pyin_notes(
        notes,
        [
            {"frame": 20, "time_seconds": 0.2, "probability": 0.9},
            {"frame": 50, "time_seconds": 0.5, "probability": 0.9},
            {"frame": 75, "time_seconds": 0.75, "probability": 0.9},
        ],
    )

    assert [(note.pitch, note.start, note.end) for note in hybrid] == [
        (60, 0.0, 0.2),
        (60, 0.2, 0.5),
        (62, 0.5, 0.75),
        (62, 0.75, 1.0),
    ]
    assert [entry["pitch"] for entry in additions] == [60.0, 62.0]


def test_temporal_peaks_cannot_create_short_or_cross_pitch_boundaries() -> None:
    notes = [NoteEvent(60, 0.0, 0.5), NoteEvent(62, 0.5, 1.0)]
    hybrid, additions = split_repeated_pyin_notes(
        notes,
        [
            {"frame": 5, "time_seconds": 0.05, "probability": 0.9},
            {"frame": 50, "time_seconds": 0.5, "probability": 0.9},
            {"frame": 96, "time_seconds": 0.96, "probability": 0.9},
        ],
    )

    assert hybrid == notes
    assert additions == []
