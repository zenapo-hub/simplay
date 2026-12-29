import numpy as np
from app.hum_fallback import clean_unresolved_notes
from app.models import DetectedNote,PitchFrame


def note(pitch,start,end):
    return DetectedNote(name='test',pitch=pitch,start_seconds=start,end_seconds=end,duration_seconds=end-start,velocity=100)


def frames(pitches,confidence=.95):
    return [PitchFrame(time_seconds=i*.01,midi=p,frequency_hz=440*2**((p-69)/12),voiced=True,voiced_probability=confidence,rms=.1) for i,p in enumerate(pitches)]


def test_unresolved_hold_merges_unsupported_split_but_keeps_real_repeat():
    notes=[note(60,0.,.5),note(60,.5,1.)]
    assert len(clean_unresolved_notes(notes,frames([60]*100),[]))==1
    assert clean_unresolved_notes(notes,frames([60]*100),[.5])==notes


def test_supported_or_settled_short_chromatic_notes_are_preserved():
    notes=[note(60,0.,.3),note(59,.3,.44),note(58,.44,.8)]
    contour=frames([60]*30+[59]*14+[58]*36)
    assert clean_unresolved_notes(notes,contour,[])==notes
    unsettled=frames([60]*30+list(np.linspace(59.8,58.2,14))+[58]*36)
    assert clean_unresolved_notes(notes,unsettled,[.3])==notes
    assert [n.pitch for n in clean_unresolved_notes(notes,unsettled,[])]==[60,58]


def test_ending_scoop_does_not_remove_a_real_held_or_attacked_low_note():
    notes=[note(56,0.,.4),note(45,.4,.54),note(49,.54,1.)]
    unstable=frames([56]*40+list(np.linspace(48,45,7))+list(np.linspace(45,48,7))+[49]*46,.8)
    assert [n.pitch for n in clean_unresolved_notes(notes,unstable,[])]==[56,49]
    assert clean_unresolved_notes(notes,unstable,[.4])==notes
    assert clean_unresolved_notes(notes,frames([56]*40+[45]*14+[49]*46),[])==notes


def test_cleaned_phrase_tuning_uses_acoustic_context_in_any_key():
    from app.hum_fallback import tune_cleaned_fallback
    centers=[56.461,52.861,52.861,54.061,50.961,51.061,48.861,51.361,
             52.261,54.061,55.761,55.861,55.861,56.061,52.461,52.861,
             53.461,50.461,51.061,48.861,52.661,56.061,56.061,48.461]
    intended=[56,53,53,54,51,51,49,51,53,54,56,56,56,56,53,53,54,51,51,49,53,56,56,49]
    for shift in (0,2,5,7):
        contour=frames([p+shift for p in centers for _ in range(30)])
        notes=[note(round(p)+shift,i*.3,(i+1)*.3) for i,p in enumerate(centers)]
        actual=tune_cleaned_fallback(notes,contour)
        assert [n.pitch for n in actual]==[p+shift for p in intended]
        assert [(n.start_seconds,n.end_seconds) for n in actual]==[(n.start_seconds,n.end_seconds) for n in notes]


def test_held_chromatic_pitch_overrides_recording_wide_scale_fit():
    from app.hum_fallback import tune_cleaned_fallback
    centers=[56.061,52.861,52.861,54.061,50.961,51.061,48.861,51.361,
             52.1,54.061,55.761,55.861,55.861,56.061,52.461,52.861,
             53.461,50.461,51.061,48.861,52.661,56.061,56.061,48.461]
    contour=frames([p for p in centers for _ in range(30)])
    notes=[note(round(p),i*.3,(i+1)*.3) for i,p in enumerate(centers)]
    actual=tune_cleaned_fallback(notes,contour)
    assert actual[8].pitch==52
    assert actual[14].pitch==53
