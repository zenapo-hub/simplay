"""Reject weak, unsupported same-pitch splits inside a smoothly fading hold."""
import numpy as np


def fading_continuation(audio,sr,time,frames):
    # Require a complete, scale-independent envelope on both sides of the split.
    if time-.16<0 or time+.20>len(audio)/sr:return False
    levels=[]
    for i in range(-4,5):
        block=audio[round((time+i*.04)*sr):round((time+(i+1)*.04)*sr)]
        if not len(block):return False
        levels.append(float(np.sqrt(np.mean(block**2))))
    levels=np.array(levels)
    if levels.max()<1e-5:return False
    if np.max(levels[1:]/np.maximum(levels[:-1],1e-9))>1.05:return False
    if np.mean(levels[-3:])>.9*np.mean(levels[:3]):return False
    centers=[]
    for left,right in [(time-.12,time-.02),(time+.02,time+.12)]:
        region=[f for f in frames if left<=f.time_seconds<right]
        values=np.array([f.midi for f in region if f.voiced and f.midi is not None and f.voiced_probability>=.85])
        if len(values)<max(6,.6*len(region)):return False
        center=float(np.median(values))
        if float(np.median(abs(values-center)))>.20+1e-6:return False
        centers.append(center)
    return abs(centers[0]-centers[1])<=.30+1e-6


def merge_decay_continuations(notes,audio,sr,frames,probabilities,cues):
    if len(probabilities)!=len(notes):raise ValueError('One verifier probability is required per note')
    result=[];merged=[];cues=np.asarray(cues,dtype=float)
    for i,note in enumerate(notes):
        previous=result[-1] if result else None
        unsupported=not len(cues) or np.min(abs(cues-note.start_seconds))>.08
        if (previous is not None and note.pitch==previous.pitch
                and abs(note.start_seconds-previous.end_seconds)<=.03
                and probabilities[i]<.5 and unsupported
                and fading_continuation(audio,sr,note.start_seconds,frames)):
            result[-1]=previous.model_copy(update={'end_seconds':note.end_seconds,'duration_seconds':round(note.end_seconds-previous.start_seconds,4)})
            merged.append(float(note.start_seconds))
        else:result.append(note)
    return result,merged
