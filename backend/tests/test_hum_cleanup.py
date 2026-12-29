import numpy as np
import pytest
import torch
from app.hum_cleanup import measure_sequence,sequence_features,cleanup_notes
from app.hum_cleanup_training import assert_isolated,targets_for_intervals
from app.models import DetectedNote,PitchFrame


def notes_and_frames(shift=0):
    notes=[DetectedNote(name='C4',pitch=60+shift,start_seconds=i*.3,end_seconds=(i+1)*.3,duration_seconds=.3,velocity=90) for i in range(3)]
    frames=[PitchFrame(time_seconds=i*.01,midi=60.+shift,frequency_hz=440*2**((60+shift-69)/12),voiced=True,voiced_probability=.95,rms=.1) for i in range(90)]
    return notes,frames


def test_whole_melody_transposition_preserves_correction_features():
    a,fa=notes_and_frames();b,fb=notes_and_frames(5)
    np.testing.assert_allclose(sequence_features(measure_sequence(a,fa)),sequence_features(measure_sequence(b,fb)),atol=1e-6)


def test_cleanup_retains_every_repeated_attack_and_its_timing():
    class Correct(torch.nn.Module):
        def forward(self,x):
            logits=torch.full((*x.shape[:-1],5),-10.);logits[...,3]=10.;return logits
    notes,frames=notes_and_frames();actual=cleanup_notes(notes,measure_sequence(notes,frames),Correct(),.9)
    assert [n.pitch for n in actual]==[61,61,61]
    assert [n.name for n in actual]==['C#4']*3
    assert [(n.start_seconds,n.end_seconds,n.duration_seconds,n.velocity) for n in actual]==[(n.start_seconds,n.end_seconds,n.duration_seconds,n.velocity) for n in notes]


def test_mixed_reference_interval_is_excluded_from_cleanup_supervision():
    notes,_=notes_and_frames();reference=[{'pitch':60,'start':0.,'end':.15},{'pitch':61,'start':.15,'end':.3},{'pitch':60,'start':.3,'end':.9}]
    _,mask=targets_for_intervals(notes,reference,np.array([60.,60.,60.]))
    assert mask.tolist()==[False,True,True]


@pytest.mark.parametrize('duplicate',['family','audio_sha256'])
def test_reprocessed_audio_and_repeated_melodies_cannot_cross_splits(duplicate):
    rows=[{'family':'a','audio_sha256':'one','split':'train'}, {'family':'b','audio_sha256':'two','split':'test'}]
    rows[1][duplicate]=rows[0][duplicate]
    with pytest.raises(ValueError,match='crosses experiment splits'):assert_isolated(rows)
