"""Experimental real-vocal residual stage over the frozen production transcriber.

No reference notes or song identifiers are accepted by inference. This module is
not enabled in production until the training report's regression gates pass.
"""
from pathlib import Path
import librosa
import numpy as np
import torch
from scipy.signal import find_peaks
from app.hum_cleanup import MelodyCleanup,measure_sequence,sequence_features
from app.hum_neural import AttackModel,audio_features

SCHEMA='real-vocal-residual/1'
INFERENCE_POLICY='same-pitch-acoustic/2'


def consensus_targets(notes,first,second,bases):
    targets=np.full(len(notes),2,dtype=np.int64);valid=np.zeros(len(notes),dtype=bool)
    for i,n in enumerate(notes):
        votes=[]
        for reference in (first,second):
            overlap=np.array([max(0.,min(n.end_seconds,r['end'])-max(n.start_seconds,r['start'])) for r in reference])
            if not len(overlap) or overlap.max()<.7*n.duration_seconds:break
            r=reference[int(overlap.argmax())];delta=int((r['pitch']-round(bases[i])+6)%12-6)
            votes.append(delta)
        if len(votes)==2 and votes[0]==votes[1] and abs(votes[0])<=2:
            targets[i]=votes[0]+2;valid[i]=True
    return targets,valid


def attack_targets(first,second,frames):
    clock=np.arange(frames)*.01;target=np.zeros(frames,dtype=np.float32);valid=np.ones(frames,dtype=bool)
    for a,b in [(first,second),(second,first)]:
        for n in a:
            distances=[abs(n['start']-m['start']) for m in b]
            if distances and min(distances)<=.04:
                target=np.maximum(target,np.exp(-.5*((clock-n['start'])/.018)**2).astype(np.float32))
            else:valid[abs(clock-n['start'])<.1]=False
    return target,valid


def inputs(audio,sr,notes,frames):
    evidence=measure_sequence(notes,frames)
    evidence['frame_times']=np.array([f.time_seconds for f in frames])
    evidence['frame_pitches']=np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability>=.55 else np.nan for f in frames])
    return {'acoustic':torch.from_numpy(audio_features(audio,sr))[None],
            'pitch':torch.from_numpy(sequence_features(evidence))[None],'evidence':evidence}


def probabilities(features,pitch_model,attack_model):
    with torch.inference_mode():
        p=pitch_model(features['pitch']).softmax(-1)[0].numpy() if features['pitch'].shape[1] else np.empty((0,5))
        a=attack_model(features['acoustic']).sigmoid()[0].numpy()
    return p,a


def same_pitch_supported(evidence,time):
    times=evidence.get('frame_times',np.array([]));pitches=evidence.get('frame_pitches',np.array([]));centers=[]
    for left,right in [(time-.08,time-.015),(time+.015,time+.08)]:
        values=pitches[(times>=left)&(times<right)];values=values[np.isfinite(values)]
        if len(values)<3:return False
        center=float(np.median(values))
        if float(np.median(abs(values-center)))>.25+1e-6:return False
        centers.append(center)
    return abs(centers[0]-centers[1])<=.30+1e-6


def apply(notes,evidence,pitch_prob,attack_prob,audio,sr,pitch_threshold=.95,attack_threshold=.9,strict_same_pitch=True):
    result=[]
    peaks=find_peaks(attack_prob,height=attack_threshold,distance=12,prominence=.15)[0]*.01
    rms=librosa.feature.rms(y=audio,frame_length=512,hop_length=160)[0]
    for i,n in enumerate(notes):
        pitch=n.pitch;delta=int(pitch_prob[i].argmax())-2
        center=float(evidence['observations'][i,0]);base=float(evidence['bases'][i])
        # Corrections must improve agreement with the actually sung core.
        if delta and pitch_prob[i,delta+2]>=pitch_threshold and abs(center-base-delta)+.12<abs(center-base):pitch+=delta
        cuts=[]
        tolerance=1e-6 if strict_same_pitch else 0.
        for t in peaks[(peaks>n.start_seconds+.12+tolerance)&(peaks<n.end_seconds-.10-tolerance)]:
            frame=int(round(t/.01));left=rms[max(0,frame-6):frame];right=rms[frame:min(len(rms),frame+6)]
            # Independent energy dip guards held notes and vibrato against over-splitting.
            if len(left) and len(right) and left.min()<right.max()*.65:
                if strict_same_pitch and not same_pitch_supported(evidence,t):continue
                cuts.append(float(t))
        points=[n.start_seconds,*cuts,n.end_seconds]
        for j,(start,end) in enumerate(zip(points,points[1:])):
            result.append(n.model_copy(update={'pitch':pitch,'name':librosa.midi_to_note(pitch,unicode=False),
                'start_seconds':start,'end_seconds':end,'duration_seconds':end-start,
                'boundary_reason':n.boundary_reason if j==0 else 'onset'}))
    return result


class Refiner:
    def __init__(self,path):
        self.payload=torch.load(Path(path),map_location='cpu',weights_only=True)
        if self.payload.get('schema')!=SCHEMA:raise ValueError('Unsupported refiner checkpoint')
        self.pitch=MelodyCleanup().eval();self.attack=AttackModel().eval()
        self.pitch.load_state_dict(self.payload['pitch']);self.attack.load_state_dict(self.payload['attack'])
        self.policy=self.payload.get('inference_policy','legacy/1')
        if self.policy not in ('legacy/1',INFERENCE_POLICY):raise ValueError('Unsupported acoustic policy')

    def refine(self,audio,sr,frames,notes):
        if not notes:return []
        features=inputs(audio,sr,notes,frames);p,a=probabilities(features,self.pitch,self.attack)
        return apply(notes,features['evidence'],p,a,audio,sr,strict_same_pitch=self.policy==INFERENCE_POLICY,**self.payload['settings'])
