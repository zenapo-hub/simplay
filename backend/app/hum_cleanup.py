"""Experimental sequence-level melody cleanup. No score lookup or timing changes."""
import numpy as np
import torch
from torch import nn

FEATURE_VERSION = 'note-acoustics-context/1'
FEATURE_COUNT = 35


class MelodyCleanup(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(FEATURE_COUNT, 32), nn.Tanh())
        self.context = nn.GRU(32, 32, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 5))

    def forward(self, features):
        states, _ = self.context(self.input(features))
        return self.output(states)


def measure_sequence(notes, frames):
    times = np.array([f.time_seconds for f in frames])
    values = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .55
                       else np.nan for f in frames])
    confidence = np.array([f.voiced_probability for f in frames])
    observations, quality, bases = [], [], []
    for note in notes:
        start, end = note.start_seconds, note.end_seconds
        span = end-start
        body = values[(times>=start)&(times<end)]
        finite = body[np.isfinite(body)]
        center = float(np.median(finite)) if len(finite) else float(note.pitch)
        row=[]
        for left,right in [(start+.25*span,start+.70*span),(start,end),
                           (start,min(end,start+.08)),(max(start,end-.08),end)]:
            window=values[(times>=left)&(times<right)]
            window=window[np.isfinite(window)]
            row.append(float(np.median(window)) if len(window)>=3 else center)
        bases.append(int(note.pitch+12*round((center-note.pitch)/12)))
        observations.append(row)
        q=confidence[(times>=start)&(times<end)]
        quality.append([float(np.mean(q)) if len(q) else 0.,
                        min(2.,float(np.median(abs(finite-center)))) if len(finite) else 2.])
    return {'bases':np.array(bases,dtype=float),'observations':np.array(observations),
            'quality':np.array(quality),'durations':np.array([n.duration_seconds for n in notes]),
            'gaps':np.array([0.,*[max(0.,b.start_seconds-a.end_seconds) for a,b in zip(notes,notes[1:])]])}


def sequence_features(evidence):
    bases=evidence['bases'];obs=evidence['observations'];count=len(bases)
    if not count:return np.empty((0,FEATURE_COUNT),dtype=np.float32)
    histogram=np.bincount(np.rint(bases).astype(int)%12,minlength=12)/count
    hist=np.stack([histogram[(int(round(p))+np.arange(12))%12] for p in bases])
    scale=np.array([0,2,4,5,7,9,11]);cost=[]
    for tonic in range(12):
        distances=abs((obs[:,0,None]-tonic-scale[None,:]+6)%12-6)
        cost.append(np.mean(np.minimum(distances.min(axis=1)**2,.75**2)))
    costs=np.array([np.array(cost)[(int(round(p))+np.arange(12))%12] for p in bases])
    before=np.r_[0.,np.diff(bases)];after=np.r_[np.diff(bases),0.]
    features=np.column_stack([np.clip((obs-bases[:,None])/2,-2,2),evidence['quality'],
                              np.clip(np.log2(np.maximum(evidence['durations'],.04)/.3),-3,3)/3,
                              np.clip(before,-12,12)/12,np.clip(after,-12,12)/12,
                              np.minimum(evidence['gaps'],.5)/.5,
                              np.minimum(np.r_[evidence['gaps'][1:],0.],.5)/.5,hist,costs])
    return features.astype(np.float32)


def cleanup_notes(notes,evidence,model,threshold):
    if not notes:return notes
    with torch.inference_mode():
        probabilities=model(torch.from_numpy(sequence_features(evidence))[None]).softmax(-1)[0].numpy()
    corrections=probabilities.argmax(axis=1)-2
    # A pitch-only stage cannot add, delete, retime or merge attacks.
    result=[]
    for i,(note,delta) in enumerate(zip(notes,corrections)):
        if delta and probabilities[i,delta+2]>=threshold:
            import librosa
            pitch=int(np.clip(note.pitch+delta,0,127))
            result.append(note.model_copy(update={'pitch':pitch,'name':librosa.midi_to_note(pitch,unicode=False)}))
        else:
            result.append(note)
    return result
