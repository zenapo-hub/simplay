"""Short neighboring note lost inside a longer decoded note in real singing.

The complete saved contour is replayed; no annotation times enter the decoder.
Sustain/vibrato/repeated-attack protections remain owned by test_hum_melody.
"""
import json
from pathlib import Path

import numpy as np

from app.hum_melody import decode_frames
from app.models import PitchFrame


def test_short_stable_neighbor_is_preserved_in_complete_recording():
    fixture = json.loads((Path(__file__).parent / 'fixtures' / 'vocadito31-plateau-frames.json').read_text())
    frames = [PitchFrame(**frame) for frame in fixture['frames']]
    # No attack is supplied: a real pitch change must not require a reattack.
    notes = decode_frames(frames, np.array([]), fixture['duration_seconds'])
    reference = fixture['reference_note']
    matches = [note for note in notes
               if note.pitch == reference['pitch']
               and abs(note.start_seconds-reference['start_seconds']) <= .05]
    assert len(matches) == 1, 'The agreed short C#4 must survive neighboring C4 segmentation'
    restored = matches[0]
    overlap = min(restored.end_seconds, reference['end_seconds']) - max(restored.start_seconds, reference['start_seconds'])
    assert overlap >= .12, 'A passing-pitch sliver does not recover the sustained note'
    preceding = [note for note in notes if note.pitch == 60 and note.start_seconds < restored.start_seconds
                 and abs(note.end_seconds-restored.start_seconds) <= .02]
    assert len(preceding) == 1 and preceding[0].duration_seconds >= .15


def test_brief_semitone_excursion_returning_to_held_pitch_does_not_split_sustain():
    # A high-confidence neighboring plateau alone is insufficient: returning
    # to the original held pitch distinguishes this excursion from a new note.
    pitches = [60.] * 30 + [61.] * 12 + [60.] * 30
    frames = [PitchFrame(time_seconds=i * .01, midi=pitch,
                         frequency_hz=440 * 2 ** ((pitch-69)/12),
                         voiced=True, voiced_probability=.95, rms=.1)
              for i, pitch in enumerate(pitches)]
    notes = decode_frames(frames, np.array([]), .72)
    assert [(note.pitch, note.start_seconds, note.end_seconds) for note in notes] == [(60, 0., .72)]


def test_held_turn_and_uninterrupted_glide_in_same_sung_phrase():
    fixture = json.loads((Path(__file__).parent / 'fixtures' / 'vocadito5-gestures.json').read_text())
    frames = [PitchFrame(time_seconds=t, midi=m, frequency_hz=None, voiced=voiced,
                         voiced_probability=confidence, rms=rms)
              for t, m, voiced, confidence, rms in fixture['contour']]
    notes = decode_frames(frames, np.array(fixture['attacks']), 6.)
    assert any(n.pitch == 61 and n.start_seconds <= 2.23 and n.end_seconds >= 2.29
               and n.duration_seconds < .25 for n in notes)
    # The rising pitch passes A3 on its way to B3 without a separate attack.
    glide = [n for n in notes if n.start_seconds < 3.35 and n.end_seconds > 3.22]
    assert [n.pitch for n in glide] == [59]
