import math
import numpy as np
from app.hum_melody import decode_frames, extract_melody
from app.models import PitchFrame


def frames(pitches, rms=None):
    return [PitchFrame(time_seconds=i*.01, midi=p, frequency_hz=440*2**((p-69)/12),
        voiced=True, voiced_probability=.95, rms=(rms[i] if rms else .1)) for i,p in enumerate(pitches)]


def test_phrase_preserves_quiet_ending_and_ignores_vibrato_without_losing_pitch_change():
    pitches=[60+.25*math.sin(i) for i in range(50)]+[64]*40
    result=decode_frames(frames(pitches,[.2]*50+[.01]*40),np.array([]),.9)
    assert [(n.pitch,n.start_seconds,n.end_seconds) for n in result]==[(60,0.,.5),(64,.5,.9)]


def test_repeated_attacks_need_energy_evidence_and_long_sustain_has_no_internal_boundary():
    contour=frames([60]*900)
    sustained=decode_frames(contour,np.array([]),9.)
    assert [(n.pitch,n.start_seconds,n.end_seconds) for n in sustained]==[(60,0.,9.)]
    repeated=decode_frames(contour,np.array([0.,3.,6.]),9.)
    assert [(n.pitch,n.start_seconds,n.end_seconds) for n in repeated]==[(60,0.,3.),(60,3.,6.),(60,6.,9.)]


def test_silence_is_empty_and_time_limit_is_explicit():
    assert extract_melody(np.zeros(16000))==([],[])
    import pytest
    with pytest.raises(ValueError,match='60 seconds'):
        extract_melody(np.zeros(16000*61))


def test_short_confidence_dip_preserves_sustain_but_not_pauses_attacks_or_pitch_changes():
    # These contours differ only in independent evidence at the uncertain gap.
    for case in ('sustain', 'pause', 'attack', 'pitch_change', 'long_gap', 'unknown_pitch'):
        contour = frames([60]*100)
        end = 54 if case == 'long_gap' else 52
        for i in range(50, end):
            contour[i] = contour[i].model_copy(update={'voiced_probability': .4})
        attacks = np.array([.51]) if case == 'attack' else np.array([])
        if case == 'pause':
            for i in range(50, end):
                contour[i] = contour[i].model_copy(update={'rms': .00001})
        if case == 'unknown_pitch':
            for i in range(50, end):
                contour[i] = contour[i].model_copy(update={'midi': None, 'voiced': False})
        if case == 'pitch_change':
            for i in range(52, 100):
                contour[i] = contour[i].model_copy(update={'midi': 64})
        notes = decode_frames(contour, attacks, 1.)
        expected = [(60, 0., 1.)] if case == 'sustain' else [(60, 0., .5), (64 if case == 'pitch_change' else 60, end*.01, 1.)]
        assert [(n.pitch, n.start_seconds, n.end_seconds) for n in notes] == expected, case


def test_note_pitch_uses_sustained_target_instead_of_averaging_a_slide():
    # A rising approach is not a separate note or a reason to invent its mean pitch.
    contour = frames([45+i*.2 for i in range(10)]+[47]*7)
    notes = decode_frames(contour, np.array([]), .17)
    assert [(n.pitch, n.start_seconds, n.end_seconds) for n in notes] == [(47, 0., .17)]
    # A genuinely sustained chromatic neighbor must keep its own pitch.
    sustained = decode_frames(frames([46+.1*math.sin(i) for i in range(17)]), np.array([]), .17)
    assert [(n.pitch, n.start_seconds, n.end_seconds) for n in sustained] == [(46, 0., .17)]


def test_same_pitch_articulation_with_a_continuous_fundamental():
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    # The singer keeps voicing A3 through a second articulated attack.
    upper = .002 + .065 * np.clip((t - .5) / .025, 0, 1)
    audio = .25 * np.sin(2*np.pi*220*t) + upper * np.sin(2*np.pi*880*t)
    notes, _ = extract_melody(audio.astype(np.float32), sample_rate)
    assert [note.pitch for note in notes] == [57, 57]
    assert abs(notes[1].start_seconds - .5) <= .05


def test_short_held_lower_note_before_longer_semitone_neighbor():
    contour = frames([45.] * 15 + [45.3, 45.6, 45.8] + [46.] * 28)
    notes = decode_frames(contour, np.array([]), .46)
    assert [note.pitch for note in notes] == [45, 46]
    assert .15 <= notes[1].start_seconds <= .18


def test_pulsed_repeats_keep_each_strike_and_leave_the_unpulsed_ending_held():
    # Two phrases at a common tempo, then a sustained note. There are no
    # pitch changes or deep energy dips inside any of the three phrases.
    contour = frames([60] * 200 + [60] * 30 + [65] * 200 + [65] * 30 + [67] * 100)
    for start in (0, 230):
        for offset in (6, 46, 86, 126, 166):
            contour[start + offset].onset_strength = .75
    for start in (200, 430):
        for frame in contour[start:start + 30]:
            frame.voiced = False
    notes = decode_frames(contour, np.array([]), 5.6)
    assert [note.pitch for note in notes] == [60] * 5 + [65] * 5 + [67]
    assert abs(notes[1].start_seconds - .4) <= .05
    assert (notes[-1].start_seconds, notes[-1].end_seconds) == (4.6, 5.6)


def test_weak_flux_repeat_completes_pulse_train_without_erasing_an_offbeat_attack():
    lead = [60] * 200 + [60] * 30 + [65] * 200 + [65] * 30
    ending = [64]*18 + [63]*18 + [60]*34 + [62]*12 + [64]*32 + [62]*32 + [59]*12 + [60]*80
    track = frames(lead + ending)
    for gap in (200, 430):
        for frame in track[gap:gap+30]:
            frame.voiced = False
    for origin in (0, 230):
        for peak in (5, 45, 85, 125, 165):
            track[origin + peak].onset_strength = .8
    for peak in (5, 41, 86, 119, 163):
        track[len(lead) + peak].onset_strength = .8
    start = len(lead) / 100
    repeat = start + 1.98
    def ending_notes(attacks):
        decoded = decode_frames(track, np.array(attacks), len(track)/100)
        return [n for n in decoded if n.start_seconds >= start]

    merged = ending_notes([repeat])
    assert [n.pitch for n in merged] == [64, 60, 64, 62, 60, 60]
    assert merged[-2].end_seconds == merged[-1].start_seconds == repeat
    accented = ending_notes([start + .18, repeat])
    assert any(n.pitch == 63 and abs(n.start_seconds - (start + .18)) < .011 for n in accented)


def test_automatic_piano_brightens_a_low_major_melody_and_preserves_chromatic_passages():
    from app.hum_score import automatic_piano

    # Two phrases in D major. Both resolve to D, and the second repeats A.
    for passing in (55, 56):
        pitches = [54, passing, 57, 50, 57, 57, 52, 50]
        track = frames([key - .2 for key in pitches[:4] for _ in range(30)] +
                       [50] * 25 + [key - .2 for key in pitches[4:] for _ in range(30)])
        for frame in track[120:145]:
            frame.voiced = False
        detected = decode_frames(track, np.array([1.75]), 2.65)
        played, arrangement = automatic_piano(detected, track)
        if passing == 55:
            assert arrangement == {'tonic': 2, 'octave_shift': 1}
            assert [n.pitch for n in played] == [p + 12 for p in pitches]
        else:
            assert arrangement is None
            assert [n.pitch for n in played] == pitches
        assert [(n.start_seconds, n.end_seconds) for n in played] == [(n.start_seconds, n.end_seconds) for n in detected]


def test_chromatic_hum_with_consistent_detuning_keeps_repeats_and_accidentals():
    from app.hum_score import calibrate_piano_tuning

    from app.models import DetectedNote

    phrase = [61, 61, 64, 65, 66, 62, 60]
    def take(second_half_offset):
        pitches = [key + offset + (-.24 if i == 0 else 0)
                   for offset in (-.32, second_half_offset) for i, key in enumerate(phrase)
                   for _ in range(36)]
        track = frames(pitches)
        detected = [DetectedNote(name="hum", pitch=round(pitches[i]), start_seconds=i/100,
                                 end_seconds=(i+36)/100, duration_seconds=.36, velocity=100)
                    for i in range(0, len(pitches), 36)]
        return detected, calibrate_piano_tuning(detected, track)

    detected, tuned = take(-.32)
    assert [n.pitch for n in detected] != phrase * 2
    assert [n.pitch for n in tuned] == phrase * 2
    assert [(n.start_seconds, n.end_seconds) for n in tuned] == [(n.start_seconds, n.end_seconds) for n in detected]
    _, drifting = take(.32)
    assert drifting is None


def test_articulated_semitone_return_and_repeat_in_a_slightly_flat_hum():
    # The broad pitch excursion returns to the first key. Only the second
    # plateau has an extra brightening, which can be corroborated by flux.
    for repeat_flux in (0., .7):
        levels = [58.66] * 70 + [59.66] * 76 + [58.96] * 34
        track = frames([p + .1 * math.sin(i / 3) for i, p in enumerate(levels)])
        track[73].onset_strength = .8
        track[111].onset_strength = repeat_flux
        notes = decode_frames(track, np.array([]), 1.80, [.70, 1.46], [1.08])
        result = [(n.start_seconds, n.pitch) for n in notes]
        expected = [(0., 59), (.70, 60)]
        if repeat_flux:
            expected.append((1.08, 60))
        assert result == [*expected, (1.46, 59)]


def test_half_beat_run_requires_observed_attacks_at_a_separately_established_tempo():
    # Two phrases on a 400 ms beat. In the second, four chromatic half-beats
    # descend before the voice returns to full beats. The opening note slides
    # into tune, and two strikes land on the same pitch.
    from app.hum_pulse import recover_pulsed_phrases
    from app.models import DetectedNote

    bars = [[(60, 40), (62, 40), (64, 80), (62, 40), (60, 40)],
            [(65, 40), (65, 40), (64, 20), (63, 20), (61, 20), (60, 20),
             (62, 40), (62, 40), (60, 40)]]
    track = []
    notes = []
    cues = []
    fast_peaks = []
    for bar in bars:
        if track:
            gap = frames([60]*30)
            for frame in gap:
                frame.voiced = False
            track.extend(gap)
        for i, (key, length) in enumerate(bar):
            start = len(track)
            attack = [key-3, key-2, key-1] if i == 0 else []
            region = frames(attack + [key-.2]*(length-len(attack)))
            region[5].onset_strength = .75
            track.extend(region)
            if length == 40 or length == 80 or (i and bar[i-1][1] != 20):
                cues.append(start/100)
            else:
                fast_peaks.append(start+5)
            # The initial decoder merges repeats, as it can on legato audio.
            if notes and notes[-1].pitch == key and notes[-1].end_seconds == start/100:
                notes[-1].end_seconds = len(track)/100
                notes[-1].duration_seconds = notes[-1].end_seconds-notes[-1].start_seconds
            else:
                notes.append(DetectedNote(name='hum', pitch=key, start_seconds=start/100,
                             end_seconds=len(track)/100, duration_seconds=length/100, velocity=90))
    for i, frame in enumerate(track):
        frame.time_seconds = i/100
    def play():
        return recover_pulsed_phrases(notes, track, strong=cues, possible=cues)
    assert [n.pitch for n in play()] == [key for bar in bars for key, _ in bar]
    track[fast_peaks[1]].onset_strength = 0
    assert play() == notes


def test_detuned_repeat_requires_stable_pitch_on_both_sides_of_harmonic_attack():
    for mode in ('repeat', 'vibrato', 'pitch_change'):
        values = [59.2]*100
        values[39:62] = [59.81]*23
        if mode == 'vibrato':
            values = [59.65+.5*math.sin(i) for i in range(100)]
        if mode == 'pitch_change':
            values[50:] = [60.65]*50
        track = frames(values)
        track[55].onset_strength = .5
        notes = decode_frames(track, np.array([]), 1., [.5])
        if mode == 'repeat':
            assert [(n.pitch,n.start_seconds,n.end_seconds) for n in notes] == [(59,0.,.5),(59,.5,1.)]
        elif mode == 'vibrato':
            assert len(notes) == 1
        else:
            assert [n.pitch for n in notes] == [59,61]


def test_written_melody_can_use_independent_attacks_when_automatic_notes_are_merged():
    from app.hum_score import align_written_attacks
    contour = frames([60]*120)
    for i in (45, 85):
        contour[i].onset_strength = .2
    detected = decode_frames(contour, np.array([]), 1.2)
    assert len(detected) == 1
    corrected, status = align_written_attacks(detected, contour, [60,60,60], [.4,.8])
    assert status == 'matched'
    assert [(n.pitch,n.start_seconds,n.end_seconds) for n in corrected] == [(60,0.,.4),(60,.4,.8),(60,.8,1.2)]
    unchanged, status = align_written_attacks(detected, contour, [60,60,60], [.4])
    assert status == 'count_mismatch'
    assert unchanged == detected


def test_neural_pitch_context_preserves_chromatic_controls_and_confident_neighbors():
    from app.hum_neural import contextual_pitches
    # A full chromatic line must survive the optional diatonic fit.
    chromatic = np.arange(60, 72)+.05
    certain = np.tile([.02,.96,.02], (12,1))
    assert contextual_pitches(chromatic, certain).tolist() == list(range(60,72))
    # One uncertain isolated rounding error in an otherwise coherent C-major
    # line can use the recording-wide tuning supported by the network.
    expected = np.array([60,60,62,64,64,65,67,69,67,65,64,62])
    centers = expected-.6
    evidence = np.tile([.02,.03,.95], (len(centers),1))
    evidence[2] = [.05,.75,.2]
    assert contextual_pitches(centers, evidence).tolist() == expected.tolist()


def test_pitch_phases_distinguish_a_release_slide_from_a_stable_note():
    from app.hum_neural import phase_features
    times = np.arange(201)/100
    pitches = np.full(len(times),60.)
    pitches[(times >= 1.) & (times <= 1.06)] = 62.
    pitches[(times >= 1.92) & (times <= 1.99)] = 58.
    features, moving = phase_features(np.array([60.,60.]), [(0.,1.),(1.,2.)], times, pitches)
    assert moving.tolist() == [False,True]
    np.testing.assert_allclose(features[:, -2:], [[0.,0.],[2/3,-2/3]], atol=1e-6)


def test_short_initial_hold_survives_but_a_continuous_approach_stays_single():
    from app.hum_neural import recover_initial_hold
    from app.models import DetectedNote
    note = DetectedNote(name='A2', pitch=45,start_seconds=0.,end_seconds=.38,
                        duration_seconds=.38,velocity=100,boundary_reason='onset')
    held = frames([47.05]*6+[46.8,46.5,46.2,45.8,45.4,45.2]+[45.]*26)
    result = recover_initial_hold([note], held)
    assert [n.pitch for n in result] == [47,45]
    assert result[0].end_seconds == result[1].start_seconds == .09
    sliding = frames(list(np.linspace(47.,45.,15))+[45.]*23)
    assert recover_initial_hold([note], sliding) == [note]
    uncertain = [f.model_copy(update={'voiced_probability':.6}) for f in held]
    assert recover_initial_hold([note], uncertain) == [note]
