from types import SimpleNamespace
import numpy as np
from app.hum_refiner import consensus_targets,attack_targets,apply
from app.models import DetectedNote


def note(pitch=60,start=0.,end=1.):
    return DetectedNote(pitch=pitch,name='C4',start_seconds=start,end_seconds=end,duration_seconds=end-start,velocity=90,boundary_reason='pitch')


def test_disputed_pitch_is_excluded():
    a=[{'pitch':60,'start':0.,'end':1.}];b=[{'pitch':61,'start':0.,'end':1.}]
    target,mask=consensus_targets([note()],a,b,np.array([60.]))
    assert not mask.any()
    _,mask=consensus_targets([note()],a,a,np.array([60.]))
    assert mask.all()


def test_unmatched_attacks_are_not_negative_targets():
    first=[{'pitch':60,'start':.3,'end':.7}];second=[{'pitch':60,'start':.6,'end':.9}]
    _,valid=attack_targets(first,second,100)
    assert not valid[30] and not valid[60] and valid[5]


def test_held_note_does_not_split_without_energy_dip():
    evidence={'observations':np.array([[60.,60.,60.,60.]]),'bases':np.array([60.])}
    p=np.array([[0,0,1,0,0]]);onsets=np.zeros(100);onsets[50]=.99
    out=apply([note()],evidence,p,onsets,np.ones(16000,dtype=np.float32),16000)
    assert len(out)==1 and out[0].pitch==60


def test_acoustically_supported_repeat_is_split_and_existing_repeat_retained():
    evidence={'observations':np.array([[60.]*4]),'bases':np.array([60.]),'frame_times':np.arange(100)*.01,'frame_pitches':np.full(100,60.)}
    audio=np.ones(16000,dtype=np.float32);audio[6400:8000]=0.
    onsets=np.zeros(100);onsets[50]=.99;p=np.array([[0,0,1,0,0]])
    out=apply([note()],evidence,p,onsets,audio,16000)
    assert len(out)==2 and out[0].end_seconds==out[1].start_seconds==.5
    e={'observations':np.array([[60.]*4,[60.]*4]),'bases':np.array([60.,60.])}
    again=apply(out,e,np.repeat(p,2,axis=0),np.zeros(100),audio,16000)
    assert len(again)==2


def test_pitch_correction_requires_sung_core_support():
    evidence={'observations':np.array([[60.]*4]),'bases':np.array([60.]),'frame_times':np.arange(100)*.01,'frame_pitches':np.full(100,60.)};p=np.array([[0,0,0,.99,.01]])
    assert apply([note()],evidence,p,np.zeros(100),np.ones(16000),16000)[0].pitch==60
    evidence['observations'][:]=60.8
    assert apply([note()],evidence,p,np.zeros(100),np.ones(16000),16000)[0].pitch==61


def test_previous_public_singers_are_excluded_from_training():
    from app.hum_refiner_training import split_for
    assert all(split_for(singer)=='regression' for singer in ['S1','S18','S23'])
    assert all(split_for(singer)!='train' for singer in ['S4','S5','S9','S12','S29'])


def test_saved_bundle_reproduces_model_probabilities(tmp_path):
    import torch
    from app.hum_refiner import SCHEMA,Refiner,probabilities
    from app.hum_cleanup import MelodyCleanup
    from app.hum_neural import AttackModel
    torch.set_num_threads(1);torch.manual_seed(17)
    pitch=MelodyCleanup().eval();attack=AttackModel().eval()
    features={'pitch':torch.randn(1,3,35),'acoustic':torch.randn(1,2,48,50)}
    before=probabilities(features,pitch,attack)
    path=tmp_path/'candidate.pt';torch.save({'schema':SCHEMA,'pitch':pitch.state_dict(),'attack':attack.state_dict(),'settings':{'pitch_threshold':.95,'attack_threshold':.9}},path)
    loaded=Refiner(path);after=probabilities(features,loaded.pitch,loaded.attack)
    assert all(np.array_equal(a,b) for a,b in zip(before,after))


def test_pool_failure_reuses_complete_cache_and_finishes_preparation(tmp_path,monkeypatch,capsys):
    import json
    import librosa
    import soundfile as sf
    from concurrent.futures.process import BrokenProcessPool
    from app import hum_refiner_training as training
    from app.models import PitchFrame
    root=tmp_path/'data';folder=root/'benchmarks/vocadito/source'
    (folder/'Audio').mkdir(parents=True);(folder/'Annotations/Notes').mkdir(parents=True)
    audio=folder/'Audio/vocadito_1.wav';sf.write(audio,np.sin(2*np.pi*220*np.arange(16000)/16000)*.1,16000)
    (folder/'vocadito_metadata.csv').write_text('track_id,singer_id,average_pitch,language\n1,S2,57,none\n')
    for annotator in ['A1','A2']:(folder/'Annotations/Notes'/f'vocadito_1_notes{annotator}.csv').write_text('0.1,220,0.8\n')
    output=tmp_path/'output';cache=output/'prepared';cache.mkdir(parents=True)
    frames=[PitchFrame(time_seconds=float(t),frequency_hz=220.,midi=57.,voiced=True,voiced_probability=.99) for t in np.arange(.1,.9,.01)]
    payload={'crop_seconds':8.,'audio_sha256':training.digest(audio),'model_version':training.m.MODEL_VERSION,'notes':[note(57,.1,.9).model_dump()],'frames':[f.model_dump() for f in frames]}
    path=cache/'vocadito_1.json';path.write_text(json.dumps(payload));before=path.read_bytes()
    def terminated(*args,**kwargs):raise BrokenProcessPool('simulated worker termination')
    monkeypatch.setattr(training,'ProcessPoolExecutor',terminated)
    records=training.prepare(root,output,workers=2)
    assert len(records)==1 and records[0].mask.all()
    assert path.read_bytes()==before
    assert 'recovering_extraction_serially' in capsys.readouterr().out


def test_exact_exclusion_boundary_is_not_admitted_by_float_roundoff():
    evidence={'observations':np.array([[53.]*4]),'bases':np.array([53.]),'frame_times':np.arange(200)*.01,'frame_pitches':np.full(200,53.)}
    audio=np.ones(32000,dtype=np.float32);audio[16800:18400]=0.
    onsets=np.zeros(200);onsets[115]=.999
    out=apply([note(53,1.03,1.38)],evidence,np.array([[0,0,1,0,0]]),onsets,audio,16000)
    assert len(out)==1


def test_pitch_transition_cannot_be_added_as_a_same_pitch_repeat():
    evidence={'observations':np.array([[60.]*4]),'bases':np.array([60.]),'frame_times':np.arange(100)*.01,'frame_pitches':np.r_[np.full(50,60.),np.full(50,61.)]}
    audio=np.ones(16000,dtype=np.float32);audio[6400:8000]=0.
    onsets=np.zeros(100);onsets[50]=.999
    out=apply([note()],evidence,np.array([[0,0,1,0,0]]),onsets,audio,16000)
    assert len(out)==1


def test_validation_preserves_short_interior_annotated_notes():
    from app.hum_refiner_validation import clipped
    refs=[{'pitch':60,'start':.1,'end':.13},{'pitch':62,'start':.5,'end':1.1}]
    assert clipped(refs,0.,1.)==[{'pitch':60,'start':.1,'end':.13},{'pitch':62,'start':.5,'end':1.}]
    assert clipped(refs,.6,.4)==[{'pitch':62,'start':0.,'end':.4}]
