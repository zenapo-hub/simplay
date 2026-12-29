import numpy as np
import pytest
from app.hum_decay_guard import merge_decay_continuations
from app.models import DetectedNote,PitchFrame


def fixture(gain=1.):
    sr=16000;t=np.arange(sr*2)/sr;audio=(gain*np.exp(-1.5*t)*np.sin(2*np.pi*200*t)).astype(np.float32)
    frames=[PitchFrame(time_seconds=float(x),midi=60.,frequency_hz=261.6,voiced=True,voiced_probability=.95) for x in np.arange(0,2,.01)]
    notes=[DetectedNote(pitch=60,name='C4',start_seconds=a,end_seconds=b,duration_seconds=b-a,velocity=90,boundary_reason='onset') for a,b in [(0.,.6),(.6,1.5)]]
    return audio,sr,frames,notes


@pytest.mark.parametrize('gain',[1.,.1,.01])
def test_unsupported_weak_decay_split_merges_without_changing_pitch(gain):
    audio,sr,frames,notes=fixture(gain)
    out,merged=merge_decay_continuations(notes,audio,sr,frames,[.9,.4],[])
    assert merged==[.6] and len(out)==1
    assert out[0].pitch==60 and out[0].start_seconds==0 and out[0].end_seconds==1.5
    assert len(notes)==2 and notes[0].end_seconds==.6


@pytest.mark.parametrize('confidence,cues',[(.9,[]),(.4,[.6]),(.4,[.65])])
def test_model_or_acoustic_support_protects_repeated_attack(confidence,cues):
    audio,sr,frames,notes=fixture()
    out,merged=merge_decay_continuations(notes,audio,sr,frames,[.9,confidence],cues)
    assert len(out)==2 and not merged


def test_rearticulation_energy_rise_protects_quieter_repeat():
    audio,sr,frames,notes=fixture();audio[round(.53*sr):round(.60*sr)]*=.1
    out,merged=merge_decay_continuations(notes,audio,sr,frames,[.9,.4],[])
    assert len(out)==2 and not merged


@pytest.mark.parametrize('kind',['pitch_transition','low_confidence'])
def test_nonstationary_or_unreliable_pitch_abstains(kind):
    audio,sr,frames,notes=fixture()
    frames=[f.model_copy(update={'midi':61.} if kind=='pitch_transition' else {'voiced_probability':.2}) if f.time_seconds>=.6 else f for f in frames]
    out,merged=merge_decay_continuations(notes,audio,sr,frames,[.9,.4],[])
    assert len(out)==2 and not merged
