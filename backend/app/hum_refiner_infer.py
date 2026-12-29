"""Render a candidate automatically, without accepting reference notes or a key."""
import argparse
import hashlib
import json
from pathlib import Path

import librosa
import pretty_midi
from app import hum_melody
from app.hum_refiner import Refiner
from app.models import PitchFrame
from app.pyin_stable_candidate import _write_render


def run(args):
    if args.output.exists():raise ValueError('Use a new output folder')
    refiner=Refiner(args.checkpoint)
    baseline=hum_melody.transcribe(audio=args.audio,original_audio=args.audio,output=args.output/'baseline')
    audio,sr=librosa.load(args.audio,sr=16000,mono=True)
    frames=[PitchFrame(**f) for f in json.loads((args.output/'baseline/pitch-frames.json').read_text())]
    notes=refiner.refine(audio,sr,frames,baseline['notes'])
    midi=pretty_midi.PrettyMIDI();instrument=pretty_midi.Instrument(0)
    instrument.notes=[pretty_midi.Note(n.velocity,n.pitch,n.start_seconds,n.end_seconds) for n in notes]
    midi.instruments.append(instrument);midi.write(str(args.output/'candidate.mid'))
    _write_render(notes,len(audio)/sr,args.output/'candidate.wav')
    result={'model':'real-vocal-residual/1','checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'inference_policy':refiner.policy,'candidate_mode':True,'app_changed':False,
            'baseline_version':baseline['model_version'],'audio_sha256':hashlib.sha256(args.audio.read_bytes()).hexdigest(),'baseline_notes':[n.model_dump() for n in baseline['notes']],'candidate_notes':[n.model_dump() for n in notes]}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'baseline_count':len(baseline['notes']),'candidate_count':len(notes),'output':str(args.output)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audio',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);run(parser.parse_args())
