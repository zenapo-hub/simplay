"""Read-only audit of rejected pitch changes against voice and musical targets.

CREPE agreement is a selection condition, not independent validation. pYIN is
therefore measured separately; neither tracker establishes a singer's intent.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import soundfile as sf
import torch
from app import hum_melody as m
from app.hum_refiner import Refiner,inputs,apply,consensus_targets
from app.hum_refiner_training import references
from app.hum_refiner_validation import clipped
from app.hum_training import digest,read_recordings,edit_distance
from app.hum_training_audit import replay
from app.models import PitchFrame


def distance(center,pitch):return abs((center-pitch+6)%12-6)


def intended_for(note,reference):
    overlap=np.array([max(0.,min(note.end_seconds,r['end'])-max(note.start_seconds,r['start'])) for r in reference])
    if not len(overlap) or overlap.max()<.7*note.duration_seconds:return None
    if overlap.max()/max(overlap.sum(),1e-9)<.7:return None
    return int(reference[int(overlap.argmax())]['pitch'])


def classify(before,after,target):
    if target is None:return 'ambiguous_intended_target'
    old=before%12==target%12;new=after%12==target%12
    return 'harmful' if old and not new else ('beneficial' if new and not old else ('both_wrong' if not old and not new else 'equivalent'))


def independent_pitch(audio,sr,cache):
    key={'audio_samples_sha256':__import__('hashlib').sha256(audio.astype(np.float32).tobytes()).hexdigest(),'sr':sr,'method':'librosa.pyin','librosa':librosa.__version__,'frame_length':2048,'hop_length':160,'fmin':50.,'fmax':1000.}
    if cache.exists():
        payload=json.loads(cache.read_text())
        if payload['config']!=key:raise ValueError('Independent cue cache changed')
    else:
        f0,voiced,confidence=librosa.pyin(audio.astype(np.float32),sr=sr,fmin=50.,fmax=1000.,frame_length=2048,hop_length=160)
        payload={'config':key,'midi':[float(librosa.hz_to_midi(x)) if good and np.isfinite(x) else None for x,good in zip(f0,voiced)],'confidence':confidence.tolist()}
        tmp=cache.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(cache)
    return payload


def cue_for(note,cue):
    clock=np.arange(len(cue['midi']))*.01;start=note.start_seconds+.25*note.duration_seconds;end=note.start_seconds+.70*note.duration_seconds
    selected=(clock>=start)&(clock<end);pitch=np.array([x if x is not None else np.nan for x in cue['midi']]);prob=np.array(cue['confidence'])
    good=selected&np.isfinite(pitch)&(prob>=.8);values=pitch[good]
    center=float(np.median(values)) if len(values) else None;mad=float(np.median(abs(values-center))) if len(values) else None
    coverage=float(good.sum()/max(1,selected.sum()))
    return {'center_midi':center,'mad':mad,'coverage':coverage,'frames':int(good.sum()),'stable':len(values)>=3 and coverage>=.6 and mad<=.30}


def pitch_only(model,audio,sr,frames,notes):
    if not notes:return [],None,None
    features=inputs(audio,sr,notes,frames)
    with torch.inference_mode():p=model.pitch(features['pitch'])[0].softmax(-1).numpy()
    result=apply(notes,features['evidence'],p,np.zeros(features['acoustic'].shape[-1]),audio,sr,pitch_threshold=model.payload['settings']['pitch_threshold'],attack_threshold=1.1)
    if [(n.start_seconds,n.end_seconds) for n in notes]!=[(n.start_seconds,n.end_seconds) for n in result]:raise AssertionError('Pitch audit changed boundaries')
    return result,features,p


def baseline(audio,sr,frames,raw=None):
    if raw is None:
        strong,possible=m._articulation_cues(audio,sr);raw=m.decode_frames(frames,m.attack_times(audio,sr),len(audio)/sr,strong,possible)
    notes,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),raw)
    return notes,raw


def run(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True);cache=out/'independent-pyin';cache.mkdir(exist_ok=True)
    model=Refiner(args.checkpoint);manifest=json.loads((args.data_root/'local-tests/automated-training/expanded-manifest.json').read_text())
    records=[]
    for r in read_recordings(manifest,args.data_root):records.append((r.identifier,r.audio.astype(np.float32),r.sample_rate,r.frames,r.reference,True))
    folder=args.data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';audio,sr=sf.read(folder/'normalized.wav',dtype='float32')
    frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())];guide=json.loads((args.data_root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes']
    records.append(('bc52',audio,sr,frames,guide,False))
    rows=[];record_reports=[]
    for identifier,audio,sr,frames,reference,timed in records:
        before,raw=baseline(audio,sr,frames);after,features,p=pitch_only(model,audio,sr,frames,before)
        cue=independent_pitch(audio,sr,cache/f'{identifier}.json')
        sequence=[r['pitch'] for r in reference];old=[n.pitch for n in before];new=[n.pitch for n in after]
        # Frozen-model placement ablation, not a newly trained candidate.
        pre,_,_=pitch_only(model,audio,sr,frames,raw);pre_final,_=baseline(audio,sr,frames,pre)
        info={'id':identifier,'reference_quality':'assisted_timing' if timed else 'untimed_written_sequence','before_errors':edit_distance(sequence,old),'after_errors':edit_distance(sequence,new),'pre_normalization_errors':edit_distance(sequence,[n.pitch for n in pre_final]),'before_count':len(before),'after_count':len(after),'pre_normalization_count':len(pre_final),'raw_pitch_proposals':sum(a.pitch!=b.pitch for a,b in zip(raw,pre)),'pre_final_pitch_differences':sum(a.pitch!=b.pitch for a,b in zip(before,pre_final)) if len(before)==len(pre_final) else None,'pre_final_timing_differences':sum(abs(a.start_seconds-b.start_seconds)>1e-6 or abs(a.end_seconds-b.end_seconds)>1e-6 for a,b in zip(before,pre_final)) if len(before)==len(pre_final) else None,'changes':0}
        for index,(a,b) in enumerate(zip(before,after)):
            if a.pitch==b.pitch:continue
            target=intended_for(a,reference) if timed else None;independent=cue_for(a,cue)
            old_distance=distance(independent['center_midi'],a.pitch) if independent['stable'] else None
            new_distance=distance(independent['center_midi'],b.pitch) if independent['stable'] else None
            toward=independent['stable'] and new_distance+.20<old_distance
            one=old.copy();one[index]=b.pitch;undone=new.copy();undone[index]=a.pitch
            effect=classify(a.pitch,b.pitch,target)
            row={'id':identifier,'note_index':index,'start':a.start_seconds,'end':a.end_seconds,'before':a.pitch,'after':b.pitch,'intended_pitch':target,'reference_assignment':'dominant_timed_overlap' if timed else 'unassigned_untimed','intended_effect':effect,'model_probability':float(p[index,b.pitch-a.pitch+2]),'crepe_center_midi':float(features['evidence']['observations'][index,0]),'independent_pyin':independent,'independent_distance_before':old_distance,'independent_distance_after':new_distance,'moves_toward_independent_voice':bool(toward),'isolated_edit_delta':edit_distance(sequence,one)-info['before_errors'],'candidate_error_reduction_if_reverted':info['after_errors']-edit_distance(sequence,undone)}
            row['diagnosis']='voice_fidelity_vs_musical_target_conflict' if effect=='harmful' and toward else ('harmful_not_independently_supported' if effect=='harmful' and independent['stable'] else ('harmful_independent_cue_uncertain' if effect=='harmful' else effect))
            rows.append(row);info['changes']+=1
        record_reports.append(info);print(json.dumps(info),flush=True)
    # Audit the supervised objective on real-vocal gradient examples only.
    public_root=args.data_root/'benchmarks/vocadito/source';training=json.loads((args.run/'manifest.json').read_text());public=[];target_counts=Counter()
    for e in training['records']:
        if e['split']!='train':continue
        payload=json.loads((args.run/'prepared'/f"{e['id']}.json").read_text());frames=[PitchFrame(**f) for f in payload['frames']]
        audio,sr=librosa.load(public_root/'Audio'/f"{e['id']}.wav",sr=16000,duration=8.)
        refs=[clipped(references(public_root,e['id'],a),0.,len(audio)/sr) for a in ['A1','A2']]
        f0_path=public_root/'Annotations/F0'/f"{e['id']}_f0.csv"
        annotated_f0=np.loadtxt(f0_path,delimiter=',',ndmin=2)
        before,raw=baseline(audio,sr,frames)
        for stage,notes in [('post_normalization',before),('pre_normalization',raw)]:
            features=inputs(audio,sr,notes,frames);y,valid=consensus_targets(notes,*refs,features['evidence']['bases'])
            target_counts[stage+'_eligible']+=int(valid.sum());target_counts[stage+'_corrections']+=int(((y!=2)&valid).sum())
            for i in np.flatnonzero((y!=2)&valid):
                delta=int(y[i])-2;center=float(features['evidence']['observations'][i,0]);base=float(features['evidence']['bases'][i]);toward=abs(center-base-delta)+.12<abs(center-base)
                target_counts[stage+('_toward_crepe' if toward else '_opposes_crepe')]+=1
                note=notes[i];clock=annotated_f0[:,0];hz=annotated_f0[:,1]
                body=(clock>=note.start_seconds+.25*note.duration_seconds)&(clock<note.start_seconds+.70*note.duration_seconds)
                voiced=body&(hz>0);values=librosa.hz_to_midi(hz[voiced]);f0_center=float(np.median(values)) if len(values) else None
                reliable=len(values)>=3 and voiced.sum()/max(1,body.sum())>=.6 and float(np.median(abs(values-f0_center)))<=.3
                f0_effect=('toward' if distance(f0_center,notes[i].pitch+delta)+.2<distance(f0_center,notes[i].pitch) else ('away' if distance(f0_center,notes[i].pitch)+.2<distance(f0_center,notes[i].pitch+delta) else 'indeterminate')) if reliable else 'uncertain'
                target_counts[stage+'_annotated_f0_'+f0_effect]+=1
                public.append({'id':e['id'],'stage':stage,'index':int(i),'before_pitch':notes[i].pitch,'target_pitch':notes[i].pitch+delta,'crepe_center':center,'passes_current_acoustic_direction_gate':bool(toward),'annotated_f0_center':f0_center,'annotated_f0_stable':bool(reliable),'label_action_relative_to_annotated_f0':f0_effect,'f0_annotation_sha256':digest(f0_path)})
    report={'checkpoint_sha256':digest(args.checkpoint),'source_sha256':digest(Path(__file__)),'changes':rows,'recordings':record_reports,'timed_effects':dict(Counter(r['intended_effect'] for r in rows if r['reference_assignment']=='dominant_timed_overlap')),'diagnoses':dict(Counter(r['diagnosis'] for r in rows)),'training_target_counts':dict(target_counts),'training_targets':public,'app_changed':False,'limitations':['pYIN is an independent estimate, not ground truth.','Intended musical labels are user-supplied with assisted timing; ambiguous overlaps remain unassigned.','BC52 has no verified timing, so only sequence-level effects are scored.','Stage-placement ablation uses frozen weights trained at the old location; it does not establish new-model generalization.','Personal pitch frames are replayed; public gradient examples are not an unseen evaluation.']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    lines=['# Pitch-objective audit','','No app or model weights were changed.','','| Recording | Pitch changes | Baseline errors | Rejected post-stage errors | Frozen pre-stage errors |','|---|---:|---:|---:|---:|']
    for r in record_reports:lines.append(f"| {r['id']} | {r['changes']} | {r['before_errors']} | {r['after_errors']} | {r['pre_normalization_errors']} |")
    lines+=['','Timed-label effects: '+str(report['timed_effects']),'','Diagnoses: '+str(report['diagnoses']),'','Gradient target audit: '+str(report['training_target_counts']),'','Every change and its independent pYIN evidence is listed in report.json.','',*report['limitations']]
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in report.items() if k in ['timed_effects','diagnoses','training_target_counts']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
