import numpy as np
from app.hum_neural import recover_interval_centers


def test_sparse_bad_core_uses_its_own_confident_samples():
    times=np.arange(90)*.01
    pitches=np.r_[np.full(30,60.),np.full(30,64.),np.full(30,67.)]
    pitches[(times>=.375)&(times<=.51)]=np.nan
    intervals=[(0.,.3),(.3,.6),(.6,.9)]
    retained,centers,recovered,omitted=recover_interval_centers(intervals,times,pitches)
    assert retained==intervals
    assert centers.tolist()==[60.,64.,67.]
    assert recovered==[1]
    assert omitted==[]


def test_unvoiced_interval_is_omitted_without_inventing_neighbor_pitch():
    times=np.arange(90)*.01
    pitches=np.r_[np.full(30,60.),np.full(30,np.nan),np.full(30,67.)]
    retained,centers,recovered,omitted=recover_interval_centers([(0.,.3),(.3,.6),(.6,.9)],times,pitches)
    assert retained==[(0.,.3),(.6,.9)]
    assert centers.tolist()==[60.,67.]
    assert omitted==[1]
    assert recovered==[]


def test_learned_correction_needs_both_borderline_pitch_and_high_confidence():
    from app.hum_neural import supported_pitch_corrections
    centers=np.array([60.,60.46,60.46])
    probabilities=np.array([[.01,.01,.98],[.01,.01,.98],[.1,.1,.8]])
    assert supported_pitch_corrections(centers,probabilities).tolist()==[60,61,60]


def test_repeat_consensus_uses_recorded_body_and_preserves_a_real_chromatic_note():
    from app.hum_fallback import refine_recovered_pitches
    from app.models import DetectedNote,PitchFrame
    def make_note(pitch,start,end):
        return DetectedNote(name='test',pitch=pitch,start_seconds=start,end_seconds=end,duration_seconds=end-start,velocity=100)
    for shift in (0,5):
        notes=[make_note(60+shift,0.,.3),make_note(59+shift,.3,.6),make_note(60+shift,.6,.9)]
        for label,body in [('approach',[59]*8+[60]*22),('chromatic',[59]*30)]:
            pitches=[60]*30+body+[60]*30
            frames=[PitchFrame(time_seconds=i*.01,midi=p+shift,frequency_hz=440*2**((p+shift-69)/12),voiced=True,voiced_probability=.95,rms=.1) for i,p in enumerate(pitches)]
            actual=refine_recovered_pitches(notes,frames,[])
            assert actual[1].pitch==(60 if label=='approach' else 59)+shift
            assert [(n.start_seconds,n.end_seconds) for n in actual]==[(n.start_seconds,n.end_seconds) for n in notes]


def test_phrase_onset_can_settle_up_but_a_sustained_chromatic_start_is_preserved():
    from app.hum_fallback import refine_recovered_pitches
    from app.models import DetectedNote,PitchFrame
    notes=[DetectedNote(name='test',pitch=46,start_seconds=0.,end_seconds=.3,duration_seconds=.3,velocity=100)]
    for label,pitches in [('approach',[46]*20+[47]*10),('held',[46]*30)]:
        frames=[PitchFrame(time_seconds=i*.01,midi=p,frequency_hz=440*2**((p-69)/12),voiced=True,voiced_probability=.95,rms=.1) for i,p in enumerate(pitches)]
        actual=refine_recovered_pitches(notes,frames,[])
        assert actual[0].pitch==(47 if label=='approach' else 46)
