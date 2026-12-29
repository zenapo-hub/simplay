"""The inference path accepts only audio and a self-contained trained bundle."""
from dataclasses import asdict,dataclass
import hashlib
import json
import os
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
from scipy.signal import find_peaks
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

SCHEMA='simplay-audio-model/1'


@dataclass(frozen=True)
class Features:
    sample_rate:int=16000
    hop:int=160
    fft:int=1024
    mels:int=80
    low_midi:int=36
    high_midi:int=84

    @property
    def classes(self):return self.high_midi-self.low_midi+2


def audio_features(audio,config=Features()):
    audio=np.asarray(audio,dtype=np.float32)
    if audio.ndim!=1 or not len(audio) or not np.isfinite(audio).all():raise ValueError('Expected finite mono audio')
    mel=librosa.feature.melspectrogram(y=audio,sr=config.sample_rate,n_fft=config.fft,hop_length=config.hop,n_mels=config.mels,fmin=45,fmax=6500)
    values=np.log(np.maximum(mel,1e-8)).T
    return ((values-values.mean())/(values.std()+1e-6)).astype(np.float32)


class AudioMelodyModel(nn.Module):
    def __init__(self,config=Features(),hidden=64):
        super().__init__();self.config=config;self.hidden=hidden
        self.encoder=nn.Sequential(nn.Conv1d(config.mels,hidden,5,padding=2),nn.GELU(),nn.Conv1d(hidden,hidden,3,padding=1),nn.GELU())
        self.context=nn.GRU(hidden,hidden,batch_first=True,bidirectional=True)
        self.pitch=nn.Linear(hidden*2,config.classes)
        self.onset=nn.Sequential(nn.Conv1d(hidden*2,32,5,padding=2),nn.GELU(),nn.Conv1d(32,1,1))

    def forward(self,x,lengths=None):
        encoded=self.encoder(x.transpose(1,2)).transpose(1,2)
        if lengths is not None:
            packed=pack_padded_sequence(encoded,lengths.cpu(),batch_first=True,enforce_sorted=False)
            contextual,_=self.context(packed)
            contextual,_=pad_packed_sequence(contextual,batch_first=True,total_length=x.shape[1])
        else:contextual,_=self.context(encoded)
        return self.pitch(contextual),self.onset(contextual.transpose(1,2)).squeeze(1)


def decode(pitch_logits,onset_logits,duration,config=Features(),onset_threshold=.5,pitch_threshold=.3):
    probability=pitch_logits.softmax(-1).cpu().numpy()
    classes=probability.argmax(-1)
    classes[np.max(probability,axis=1)<pitch_threshold]=0
    onset=onset_logits.sigmoid().cpu().numpy()
    peaks=find_peaks(onset,height=onset_threshold,distance=8,prominence=.10)[0]
    attacks=set(int(p) for p in peaks)
    # Only persist a pitch change that lasts at least 30 ms, unless an attack supports it.
    stable=classes.copy();i=0
    while i<len(classes):
        j=i+1
        while j<len(classes) and classes[j]==classes[i]:j+=1
        if i and classes[i] and stable[i-1] and j-i<3 and not any(p in attacks for p in range(i,j)):
            stable[i:j]=stable[i-1]
        i=j
    notes=[];start=0;current=int(stable[0]) if len(stable) else 0
    for index in range(1,len(stable)+1):
        change=index==len(stable) or stable[index]!=current
        repeated=index<len(stable) and current and stable[index]==current and index in attacks and index-start>=8
        if not change and not repeated:continue
        left=start*config.hop/config.sample_rate;right=min(duration,index*config.hop/config.sample_rate)
        if current and right-left>=.06:
            pitch=current+config.low_midi-1
            notes.append({'pitch':int(pitch),'name':librosa.midi_to_note(int(pitch),unicode=False),'start':round(left,4),'end':round(right,4)})
        start=index;current=int(stable[index]) if index<len(stable) else 0
    return notes


def save_midi(notes,path):
    midi=pretty_midi.PrettyMIDI();instrument=pretty_midi.Instrument(0)
    instrument.notes=[pretty_midi.Note(90,n['pitch'],n['start'],n['end']) for n in notes]
    midi.instruments.append(instrument);midi.write(str(path))


def save_bundle(path,model,decoder,provenance):
    temporary=Path(str(path)+'.tmp')
    torch.save({'schema':SCHEMA,'features':asdict(model.config),'hidden':model.hidden,
                'state_dict':model.state_dict(),'decoder':decoder,'provenance':provenance},temporary)
    os.replace(temporary,path)


class Predictor:
    def __init__(self,checkpoint):
        self.path=Path(checkpoint)
        payload=torch.load(self.path,map_location='cpu',weights_only=True)
        if payload.get('schema')!=SCHEMA:raise ValueError('Unsupported standalone model bundle')
        self.config=Features(**payload['features']);self.decoder=payload['decoder']
        self.model=AudioMelodyModel(self.config,payload['hidden']);self.model.load_state_dict(payload['state_dict']);self.model.eval()
        self.provenance=payload['provenance'];self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()

    def transcribe(self,audio,sample_rate):
        if sample_rate!=self.config.sample_rate:audio=librosa.resample(audio,orig_sr=sample_rate,target_sr=self.config.sample_rate)
        if not len(audio) or len(audio)/self.config.sample_rate>60:raise ValueError('Use audio between 0 and 60 seconds')
        x=torch.from_numpy(audio_features(audio,self.config))[None]
        with torch.inference_mode():pitch,onset=self.model(x)
        notes=decode(pitch[0],onset[0],len(audio)/self.config.sample_rate,self.config,**self.decoder)
        return {'engine':SCHEMA,'checkpoint_sha256':self.sha256,'notes':notes,'duration_seconds':len(audio)/self.config.sample_rate}
