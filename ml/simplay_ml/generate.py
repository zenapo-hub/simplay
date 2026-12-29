"""Automatic, exactly labeled hum-like waveform generation. No recordings or pretrained voices."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import soundfile as sf
from .data import digest


def melody(rng,control=None):
    if control=='sustain':pitches=[int(rng.integers(45,68))];durations=[1.8]
    elif control=='repeats':pitches=[int(rng.integers(45,68))]*6;durations=[.25]*6
    elif control=='chromatic':pitches=list(range(48,60));durations=[.18]*12
    else:
        count=int(rng.integers(6,10));scale=np.array([0,2,3,5,7,8,10]) if rng.random()<.4 else np.array([0,2,4,5,7,9,11]);tonic=int(rng.integers(40,61));degree=int(rng.integers(0,7));pitches=[]
        for _ in range(count):
            degree=int(np.clip(degree+rng.choice([-2,-1,0,1,2],p=[.05,.2,.45,.25,.05]),0,6));pitches.append(int(tonic+scale[degree]))
        durations=rng.choice([.18,.24,.30,.42],len(pitches)).tolist()
    clock=.15;notes=[]
    for i,(pitch,duration) in enumerate(zip(pitches,durations)):
        notes.append({'pitch':pitch,'start':round(clock,4),'end':round(clock+duration,4)});clock+=duration
        if i%4==3:clock+=.12
    return notes,clock+.15


def synthesize(notes,duration,voice_seed,take_seed):
    sr=16000;rng=np.random.default_rng(take_seed);speaker=np.random.default_rng(voice_seed)
    formants=[speaker.uniform(250,600),speaker.uniform(900,2000),speaker.uniform(2200,3200)]
    widths=[150,250,400];rolloff=speaker.uniform(1.,1.8);breath=speaker.uniform(.001,.008);vibrato=speaker.uniform(.02,.12)
    audio=np.zeros(round(duration*sr),dtype=np.float64)
    for index,n in enumerate(notes):
        start=round(n['start']*sr);end=round(n['end']*sr);t=np.arange(end-start)/sr
        semitone=n['pitch']+rng.normal(0,.08)+vibrato*np.sin(2*np.pi*speaker.uniform(4.5,6.5)*t)
        f0=440*2**((semitone-69)/12);phase=np.cumsum(f0)*2*np.pi/sr
        signal=np.zeros(len(t));fundamental_gain=.15 if voice_seed%3==0 else 1.
        for harmonic in range(1,min(24,int(7000/np.max(f0)))):
            hz=harmonic*float(np.median(f0));color=.15+sum(np.exp(-.5*((hz-formant)/width)**2) for formant,width in zip(formants,widths))
            gain=color/harmonic**rolloff*(fundamental_gain if harmonic==1 else 1.)
            signal+=gain*np.sin(harmonic*phase+speaker.uniform(-.1,.1))
        attack=np.clip(t/.018,0,1);release=np.clip((t[-1]-t)/.025,0,1)
        envelope=attack*release
        signal=signal/(np.max(abs(signal))+1e-8)*speaker.uniform(.1,.35)
        audio[start:end]+=signal*envelope+breath*rng.normal(size=len(t))*envelope
    # Mild room reflections and microphone coloration vary by generated speaker.
    delay=int(speaker.uniform(.012,.032)*sr)
    audio[delay:]+=speaker.uniform(.02,.08)*audio[:-delay]
    audio=lfilter([1-speaker.uniform(.05,.2)],[1,-.1],audio)
    audio+=rng.normal(0,.0003,len(audio))
    return np.clip(audio,-.95,.95).astype(np.float32)


def generate_dataset(root,train=96,dev=16,test=16,takes=2,seed=1701):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);records=[]
    voices={'train':list(range(6)),'dev':[6,7],'test':[8,9]};offset=0
    for split,count in [('train',train),('dev',dev),('test',test)]:
        for index in range(count):
            melody_id=f'melody-{offset+index}';rng=np.random.default_rng(seed+offset+index)
            control=(['sustain','repeats','chromatic'][index] if split=='test' and index<3 else None)
            notes,duration=melody(rng,control)
            for take in range(takes):
                voice=voices[split][(index+take)%len(voices[split])];identifier=f'{split}-{index:04d}-{take}'
                folder=root/identifier;folder.mkdir();sf.write(folder/'audio.wav',synthesize(notes,duration,voice+100,seed+index*37+offset+take),16000,subtype='PCM_16')
                (folder/'notes.json').write_text(json.dumps(notes,indent=2)+'\n')
                records.append({'id':identifier,'split':split,'singer':f'synthetic-voice-{voice}','melody':melody_id,'audio':f'{identifier}/audio.wav','labels':f'{identifier}/notes.json','audio_sha256':digest(folder/'audio.wav'),'labels_sha256':digest(folder/'notes.json'),'rights':'generated','reference_quality':'known-generation','source':'synthetic-phonation','control':control})
        offset+=count
    manifest={'schema':'simplay-paired-audio/1','generator_seed':seed,'generation_config':{'train':train,'dev':dev,'test':test,'takes':takes,'seed':seed},'records':records,'limitations':['Generated voices are signal-model variations, not real singers.']}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return root/'manifest.json'
