"""Regression for an extra attack introduced by pitch relabeling."""
import json
from pathlib import Path
import numpy as np
import pytest
from app.hum_melody import decode_frames
from app.models import PitchFrame


def contour():
    return [PitchFrame(**f) for f in json.loads((Path(__file__).parent / 'fixtures' / 'relabel-seam-frames.json').read_text())]


@pytest.mark.parametrize('case,attacks,expected', [
    ('unsupported', [], [(47, 3.79, 4.4, 'pitch')]),
    # Near the old pitch boundary, too close to form an explicit 80 ms onset
    # segment; nevertheless this acoustic cue must prevent coalescing it.
    ('near_onset', [4.10], [(47, 3.79, 4.09, 'pitch'), (47, 4.09, 4.4, 'pitch')]),
    ('explicit_onset', [4.17], [(47, 3.79, 4.17, 'pitch'), (47, 4.17, 4.4, 'onset')]),
    ('gap', [], [(47, 3.79, 4.08, 'pitch'), (47, 4.1, 4.42, 'pitch')]),
])
def test_relabeling_does_not_invent_an_attack_but_preserves_supported_attacks_and_gaps(case, attacks, expected):
    frames = contour()
    if case == 'gap':
        frames = [f.model_copy(update={'time_seconds': f.time_seconds+.02}) if f.time_seconds >= 4.08 else f for f in frames]
    notes = decode_frames(frames, np.array(attacks), 4.42)
    assert [(n.pitch, n.start_seconds, n.end_seconds, n.boundary_reason) for n in notes if n.start_seconds >= 3.79] == expected
    assert [(n.pitch, n.start_seconds, n.end_seconds) for n in notes if n.start_seconds < 3.79] == [(49, 3.29, 3.46), (48, 3.46, 3.69), (45, 3.69, 3.79)]
