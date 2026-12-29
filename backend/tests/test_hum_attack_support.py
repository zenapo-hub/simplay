import numpy as np
import torch
from app.hum_attack_support import acoustic_grid, attack_features, apply_verifier
from app.models import DetectedNote


def note(pitch,start,end):
    return DetectedNote(name='test',pitch=pitch,start_seconds=start,end_seconds=end,duration_seconds=end-start,velocity=100)


class Reject(torch.nn.Module):
    def forward(self,x):return torch.full((len(x),),-10.)


def test_learned_rejection_can_only_merge_contiguous_equal_pitch_notes():
    grid=acoustic_grid(np.sin(2*np.pi*220*np.arange(16000)/16000).astype(np.float32)*.1,16000)
    notes=[note(57,0.,.2),note(57,.2,.4),note(59,.4,.6),note(59,.7,.9)]
    result=apply_verifier(notes,grid,Reject(),np.zeros(16),np.ones(16),.1)
    assert [(n.pitch,n.start_seconds,n.end_seconds) for n in result]==[(57,0.,.4),(59,.4,.6),(59,.7,.9)]
    assert result[0].duration_seconds==.4
    assert np.isfinite(attack_features(grid,0.)).all()
    assert np.isfinite(attack_features(grid,1.)).all()


def test_missing_optional_asset_preserves_existing_notes(tmp_path):
    from app.hum_attack_support import verify_adaptive_attacks
    notes=[note(57,0.,.2),note(57,.2,.4)]
    assert verify_adaptive_attacks(notes,np.zeros(6400),16000,tmp_path) is notes


def test_confident_repeated_attacks_are_preserved():
    class Accept(torch.nn.Module):
        def forward(self,x):return torch.full((len(x),),10.)
    grid=acoustic_grid(np.zeros(16000,dtype=np.float32),16000)
    notes=[note(57,0.,.2),note(57,.2,.4)]
    assert apply_verifier(notes,grid,Accept(),np.zeros(16),np.ones(16),.02)==notes
