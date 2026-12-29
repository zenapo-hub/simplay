from types import SimpleNamespace
import numpy as np
import pytest
from app.hum_pitch_objective_audit import classify,intended_for,cue_for,independent_pitch


def test_voice_fidelity_and_musical_correctness_are_separate():
    assert classify(60,61,60)=='harmful'
    cue={'midi':[61.]*101,'confidence':[.99]*101}
    summary=cue_for(SimpleNamespace(start_seconds=0.,duration_seconds=1.),cue)
    assert summary['stable'] and summary['center_midi']==61.
    assert classify(61,60,60)=='beneficial'
    assert classify(61,62,60)=='both_wrong'
    assert classify(60,61,None)=='ambiguous_intended_target'


def test_ambiguous_timed_overlap_is_not_used_as_intent_truth():
    note=SimpleNamespace(start_seconds=0.,end_seconds=1.,duration_seconds=1.)
    assert intended_for(note,[{'start':0.,'end':.6,'pitch':60},{'start':.6,'end':1.,'pitch':62}]) is None
    assert intended_for(note,[{'start':0.,'end':.9,'pitch':60}])==60


def test_low_confidence_independent_cue_abstains():
    note=SimpleNamespace(start_seconds=0.,duration_seconds=1.)
    summary=cue_for(note,{'midi':[61.]*101,'confidence':[.3]*101})
    assert not summary['stable'] and summary['center_midi'] is None


def test_independent_cue_cache_is_bound_to_audio(tmp_path,monkeypatch):
    from app import hum_pitch_objective_audit as audit
    calls=[]
    def fake(audio,**kwargs):
        calls.append(1);return np.full(11,440.),np.ones(11,dtype=bool),np.full(11,.99)
    monkeypatch.setattr(audit.librosa,'pyin',fake)
    audio=np.zeros(1600,dtype=np.float32);cache=tmp_path/'cue.json'
    first=independent_pitch(audio,16000,cache);second=independent_pitch(audio,16000,cache)
    assert first==second and first['midi']==[69.]*11 and len(calls)==1
    audio[0]=.1
    with pytest.raises(ValueError,match='cache changed'):independent_pitch(audio,16000,cache)


def test_unsupported_correction_is_masked_without_teaching_keep():
    from app.hum_acoustic_pitch_pilot import training_targets
    note=SimpleNamespace(start_seconds=0.,end_seconds=1.,duration_seconds=1.,pitch=60)
    reference=[{'pitch':59,'start':0.,'end':1.}]
    evidence={'bases':np.array([60.]),'observations':np.full((1,4),60.)}
    target,consensus,supervised=training_targets([note],[reference,reference],evidence)
    assert target.tolist()==[1] and consensus.tolist()==[True] and supervised.tolist()==[False]
    reference=[{'pitch':61,'start':0.,'end':1.}];evidence['observations'][:]=61.
    target,consensus,supervised=training_targets([note],[reference,reference],evidence)
    assert target.tolist()==[3] and supervised.tolist()==[True]


def test_acoustic_checkpoint_cannot_be_loaded_as_post_normalization_model(tmp_path):
    import torch
    from app.hum_refiner import Refiner
    checkpoint=tmp_path/'pre-stage.pt'
    torch.save({'schema':'acoustic-pre-normalization/1','stage':'before_musical_normalization'},checkpoint)
    with pytest.raises(ValueError,match='Unsupported refiner checkpoint'):Refiner(checkpoint)


def test_musical_objective_preserves_boundaries_without_forcing_tracker_closeness(tmp_path):
    import torch
    from app.hum_cleanup import MelodyCleanup
    from app.hum_musical_residual_pilot import MusicalRefiner,SCHEMA
    from app.models import PitchFrame,DetectedNote
    model=MelodyCleanup()
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.output[-1].bias[1]=20.
    path=tmp_path/'musical.pt';torch.save({'schema':SCHEMA,'stage':'after_musical_normalization','state_dict':model.state_dict(),'threshold':.95},path)
    notes=[DetectedNote(pitch=60,name='C4',start_seconds=a,end_seconds=b,duration_seconds=b-a,velocity=90,boundary_reason='onset') for a,b in [(0.,.5),(.5,1.)]]
    frames=[PitchFrame(time_seconds=float(t),frequency_hz=265.,midi=60.2,voiced=True,voiced_probability=.99) for t in np.arange(0,1,.01)]
    result=MusicalRefiner(path).refine(notes,frames)
    assert [n.pitch for n in result]==[59,59]
    assert [n.pitch for n in notes]==[60,60]
    assert [(n.start_seconds,n.end_seconds) for n in result]==[(0.,.5),(.5,1.)]


@pytest.mark.parametrize('schema,stage',[('acoustic-pre-normalization/1','before_musical_normalization'),('musical-residual/1','before_musical_normalization')])
def test_musical_refiner_rejects_wrong_objective_stage(tmp_path,schema,stage):
    import torch
    from app.hum_musical_residual_pilot import MusicalRefiner
    path=tmp_path/'wrong-stage.pt';torch.save({'schema':schema,'stage':stage},path)
    with pytest.raises(ValueError,match='Wrong musical refiner stage'):MusicalRefiner(path)
