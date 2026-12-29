"""Check that a trained residual model preserves correct controlled note inputs.

This tests the new stage over known-correct frame/note fixtures. It is not a
replacement for the separate real-recording comparisons against CREPE.
"""
import argparse
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
from app.hum_refiner import Refiner
from app.models import DetectedNote,PitchFrame


def run(checkpoint,output):
    refiner=Refiner(checkpoint);results=[]
    for name,pitches,duration in [('sustain',[57],1.8),('vibrato',[57],1.8),('repeated',[57]*6,.25),('chromatic',list(range(54,66)),.18)]:
        length=.15+len(pitches)*duration+.15;audio=np.zeros(round(length*16000),dtype=np.float32);notes=[]
        for i,pitch in enumerate(pitches):
            start=.15+i*duration;end=start+duration;t=np.arange(round(duration*16000))/16000
            envelope=np.minimum(1,t/.018)*np.minimum(1,(duration-t)/.02)
            instant=pitch+(.22*np.sin(2*np.pi*5*t) if name=='vibrato' else np.zeros_like(t))
            phase=np.cumsum(librosa.midi_to_hz(instant))*2*np.pi/16000
            signal=.14*envelope*(np.sin(phase)+.4*np.sin(2*phase)+.2*np.sin(3*phase))
            if name=='vibrato':signal*=1+.3*np.sin(2*np.pi*3*t)
            left=round(start*16000);right=min(len(audio),left+len(signal));audio[left:right]=signal[:right-left]
            notes.append(DetectedNote(pitch=pitch,name=librosa.midi_to_note(pitch,unicode=False),start_seconds=start,end_seconds=end,duration_seconds=duration,velocity=90,boundary_reason='onset'))
        frames=[]
        for t in np.arange(0,length,.01):
            active=next((n for n in notes if n.start_seconds<=t<n.end_seconds),None)
            midi=float(active.pitch)+(.22*np.sin(2*np.pi*5*(t-active.start_seconds)) if name=='vibrato' else 0.) if active else None
            frames.append(PitchFrame(time_seconds=float(t),frequency_hz=float(librosa.midi_to_hz(midi)) if active else None,midi=midi,voiced=active is not None,voiced_probability=.99 if active else 0.,rms=.1 if active else 0.))
        candidate=refiner.refine(audio,16000,frames,notes)
        same=len(candidate)==len(notes) and all(a.pitch==b.pitch and abs(a.start_seconds-b.start_seconds)<1e-8 and abs(a.end_seconds-b.end_seconds)<1e-8 for a,b in zip(notes,candidate))
        results.append({'name':name,'expected':len(notes),'actual':len(candidate),'passed':same})
    result={'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'schema':'real-vocal-refiner-controls/1','scope':'trained residual stage over known-correct synthetic frames/notes','passed':all(r['passed'] for r in results),'controls':results}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();raise SystemExit(0 if run(args.checkpoint,args.output)['passed'] else 1)
