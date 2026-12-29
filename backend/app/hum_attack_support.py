"""Acoustic features and learned verification for adjacent equal-pitch strikes."""
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn

FEATURE_VERSION = 'local-acoustic-attack/1'


class AttackVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(16, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def acoustic_grid(audio, sr):
    bands = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=512, hop_length=160,
                                         n_mels=48, fmin=65, fmax=4000)
    log = np.log(np.maximum(bands, 1e-10))
    energy = np.log(np.maximum(bands.sum(axis=0), 1e-10))
    return log, energy


def attack_features(grid, time):
    log, energy = grid
    center = int(round(time/.01))
    def average(values, left, right):
        lo=max(0,center+left);hi=min(values.shape[-1],center+right)
        return values[...,lo:hi].mean(axis=-1) if hi>lo else values[...,min(max(center,0),values.shape[-1]-1)]
    before=average(log,-12,-4);after=average(log,1,7)
    spectrum = (after-before).reshape(6,8).mean(axis=1)
    e=[average(energy,left,right) for left,right in [(-15,-8),(-8,-3),(-3,1),(1,5),(5,10)]]
    levels=np.array(e[1:])-e[0]
    flux=np.maximum(np.diff(log,axis=1,prepend=log[:,:1]),0).mean(axis=0)
    pulses=[average(flux,left,right) for left,right in [(-8,-3),(-3,2),(2,7)]]
    brightness=log[24:].mean(axis=0)-log[:24].mean(axis=0)
    color=[average(brightness,left,right)-average(brightness,-12,-4) for left,right in [(-3,1),(1,5),(5,10)]]
    return np.clip(np.r_[spectrum,levels,pulses,color],-20,20).astype(np.float32)


def apply_verifier(notes, grid, model, mean, scale, threshold):
    """Merge only contiguous equal-pitch notes whose attack model abstains strongly."""
    if not notes:return notes
    features=np.stack([attack_features(grid,n.start_seconds) for n in notes])
    with torch.inference_mode():probabilities=model(torch.from_numpy((features-mean)/scale)).sigmoid().numpy()
    result=[notes[0]]
    for index,note in enumerate(notes[1:],1):
        previous=result[-1]
        if (note.pitch==previous.pitch and abs(note.start_seconds-previous.end_seconds)<=.03
                and probabilities[index]<threshold):
            result[-1]=previous.model_copy(update={'end_seconds':note.end_seconds,
                                                   'duration_seconds':round(note.end_seconds-previous.start_seconds,4)})
        else:result.append(note)
    return result


@lru_cache(maxsize=8)
def load_verifier(asset_directory):
    path=Path(asset_directory)/'hum-attack-verifier-v1.pt'
    if not path.exists():return None
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload['feature_version']!=FEATURE_VERSION:raise ValueError('Unsupported attack feature version')
    model=AttackVerifier();model.load_state_dict(payload['state_dict'])
    return (model.eval(),np.asarray(payload['mean'],dtype=np.float32),
            np.asarray(payload['scale'],dtype=np.float32),float(payload['threshold']))


def verify_adaptive_attacks(notes,audio,sample_rate,asset_directory,*,frames=None):
    """Apply only after adaptive decoding; older assets preserve their exact output."""
    bundle=load_verifier(str(asset_directory))
    if bundle is None or not any(a.pitch==b.pitch and abs(a.end_seconds-b.start_seconds)<=.03
                                 for a,b in zip(notes,notes[1:])):return notes
    model,mean,scale,threshold=bundle
    grid=acoustic_grid(audio,sample_rate)
    result=apply_verifier(notes,grid,model,mean,scale,threshold)
    if frames is None or len(result)<2:return result
    # A weak model response alone must not restart a smoothly fading hold.
    from app.hum_decay_guard import merge_decay_continuations
    from app.hum_melody import attack_times,_articulation_cues
    features=np.stack([attack_features(grid,n.start_seconds) for n in result])
    with torch.inference_mode():probabilities=model(torch.from_numpy((features-mean)/scale)).sigmoid().numpy()
    strong,possible=_articulation_cues(audio,sample_rate)
    cues=np.r_[attack_times(audio,sample_rate),strong,possible]
    result,_=merge_decay_continuations(result,audio,sample_rate,frames,probabilities,cues)
    return result
