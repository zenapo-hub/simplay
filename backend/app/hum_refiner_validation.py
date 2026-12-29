"""Validate fixed learned weights with the corrected same-pitch inference policy.

Continuation windows are frozen before evaluation. They are new audio regions
of the held-out singers/songs, not independent new recordings.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import soundfile as sf
import torch
from app import hum_melody as m
from app.hum_refiner import Refiner,inputs,INFERENCE_POLICY
from app.hum_refiner_training import references,measures,evaluate,total
from app.hum_training import digest,read_recordings,edit_distance
from app.hum_training_audit import replay
from app.models import DetectedNote,PitchFrame
from app.hum_refiner_controls import run as controls


def clipped(reference,start,duration):
    return [{**n,'start':max(0.,n['start']-start),'end':min(duration,n['end']-start)} for n in reference if n['start']<start+duration-.06 and n['end']>start]


def continuation_cache(job):
    root,folder,entry=job;torch.set_num_threads(2);identifier=entry['id'];path=folder/f'{identifier}.json'
    if path.exists():return path
    source=root/'Audio'/f'{identifier}.wav'
    if digest(source)!=entry['audio_sha256']:raise ValueError('Source audio changed')
    audio,sr=librosa.load(source,sr=16000,mono=True,offset=8.,duration=4.)
    if len(audio)<8000:
        payload={'skipped':'less_than_half_second_remaining','id':identifier}
    else:
        detected,frames=m.extract_melody(audio,sr);notes,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),detected)
        payload={'id':identifier,'audio_sha256':entry['audio_sha256'],'model_version':m.MODEL_VERSION,'offset':8.,'duration':len(audio)/sr,'notes':[n.model_dump() for n in notes],'frames':[f.model_dump() for f in frames]}
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(payload));temporary.replace(path)
    print(json.dumps({'continuation_extracted':identifier}),flush=True);return path


def record(root,identifier,cache,split,start,duration):
    payload=json.loads(cache.read_text());audio,sr=librosa.load(root/'Audio'/f'{identifier}.wav',sr=16000,mono=True,offset=start,duration=duration)
    frames=[PitchFrame(**f) for f in payload['frames']];notes=[DetectedNote(**n) for n in payload['notes']]
    refs=[clipped(references(root,identifier,annotator),start,len(audio)/sr) for annotator in ['A1','A2']]
    return SimpleNamespace(identifier=identifier,split=split,audio=audio,sr=sr,frames=frames,notes=notes,features=inputs(audio,sr,notes,frames),references=refs)


def compare(records,model):
    before=evaluate(records);after=evaluate(records,model.pitch,model.attack,model.payload['settings'])
    regressions=[a['id'] for a,b in zip(before,after) if b['errors']>a['errors'] or b['recovered']<a['recovered'] or b['onset_f1']+1e-9<a['onset_f1']]
    return {'before':before,'after':after,'errors_before':total(before)[0],'errors_after':total(after)[0],'regressions':regressions}


def personal(root,model):
    result=[];manifest=json.loads((root/'local-tests/automated-training/expanded-manifest.json').read_text())
    for r in read_recordings(manifest,root):
        strong,possible=m._articulation_cues(r.audio,r.sample_rate);raw=m.decode_frames(r.frames,m.attack_times(r.audio,r.sample_rate),len(r.audio)/r.sample_rate,strong,possible)
        before,_=replay(r,raw);after=model.refine(r.audio,r.sample_rate,r.frames,before)
        result.append({'id':r.identifier,'before':measures(r.reference,before),'after':measures(r.reference,after)})
    folder=root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';audio,sr=librosa.load(folder/'normalized.wav',sr=16000)
    frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())];strong,possible=m._articulation_cues(audio,sr)
    raw=m.decode_frames(frames,m.attack_times(audio,sr),len(audio)/sr,strong,possible);before,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),raw)
    after=model.refine(audio,sr,frames,before);guide=json.loads((root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes']
    bc={'before_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in before]),'after_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in after]),'before_count':len(before),'after_count':len(after)}
    failures=[r['id'] for r in result if r['after']['errors']>r['before']['errors'] or r['after']['recovered']<r['before']['recovered'] or r['after']['onset_f1']+1e-9<r['before']['onset_f1']]
    if bc['after_errors']>bc['before_errors']:failures.append('personal-bc52')
    return {'records':result,'bc52':bc,'regressions':failures}


def run(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True);root=args.data_root/'benchmarks/vocadito/source'
    original=json.loads((args.run/'report.json').read_text());manifest=json.loads((args.run/'manifest.json').read_text())
    if manifest['baseline_version']!=m.MODEL_VERSION:raise ValueError('Production baseline changed')
    for entry in manifest['records']:
        for file,key in [(root/'Audio'/f"{entry['id']}.wav",'audio_sha256'),*[(root/'Annotations/Notes'/f"{entry['id']}_notes{a}.csv",a+'_sha256') for a in ['A1','A2']]]:
            if digest(file)!=entry[key]:raise ValueError('Frozen source changed')
    # Freeze the extra evaluation windows before any corrected-policy predictions.
    entries=[{**row,'offset':8.,'duration':4.} for row in manifest['records'] if row['split']=='test']
    frozen=out/'continuation-manifest.json'
    payload={'records':entries,'selection':'all original test IDs; fixed seconds 8-12; skip only if less than 0.5 seconds remain','limitations':['New regions of held-out recordings, not new independent recordings.','The first-window evaluation is now a regression test because its failure informed the policy correction.']}
    if frozen.exists() and json.loads(frozen.read_text())!=payload:raise ValueError('Continuation manifest changed')
    frozen.write_text(json.dumps(payload,indent=2)+'\n')
    source_checkpoint=args.checkpoint or args.run/'candidate.pt'
    bundle=torch.load(source_checkpoint,map_location='cpu',weights_only=True)
    original_bundle=torch.load(args.run/'candidate.pt',map_location='cpu',weights_only=True)
    learned_weights_changed=any(not torch.equal(bundle[head][key],value) for head in ['pitch','attack'] for key,value in original_bundle[head].items())
    if digest(args.run/'candidate.pt')!=original['checkpoint_sha256']:raise ValueError('Learned weights changed')
    if args.checkpoint and bundle.get('parent_checkpoint_sha256')!=original['checkpoint_sha256']:raise ValueError('Pitch-stage parent changed')
    bundle.update(inference_policy=INFERENCE_POLICY,parent_checkpoint_sha256=digest(source_checkpoint),inference_source_sha256=digest(Path(__file__).with_name('hum_refiner.py')))
    checkpoint=out/'candidate.pt';torch.save(bundle,checkpoint);model=Refiner(checkpoint)
    groups={}
    for split in ['dev','test','regression']:
        records=[record(root,e['id'],args.run/'prepared'/f"{e['id']}.json",split,0.,8.) for e in manifest['records'] if e['split']==split]
        groups[split]=compare(records,model)
    for split,key in [('test','test_before'),('regression','public_regression_before')]:
        if groups[split]['before']!=original[key]:raise ValueError('Baseline metric parity failed: '+split)
    individuals=personal(args.data_root,model);control=controls(checkpoint,out/'controls.json')
    report={'policy':INFERENCE_POLICY,'checkpoint_sha256':digest(checkpoint),'parent_checkpoint_sha256':digest(source_checkpoint),'original_learned_checkpoint_sha256':original['checkpoint_sha256'],'weights_changed':learned_weights_changed,'confidence_settings_changed':bundle['settings']!=original['settings'],'groups':groups,'personal':individuals,'controls':control,'app_changed':False,'continuation_manifest_sha256':digest(frozen),'limitations':payload['limitations']+['Small real-singing corpus; this does not prove general closed-mouth-hum accuracy.','Personal comparisons replay stored pitch frames.']}
    failures=[*groups['test']['regressions'],*groups['regression']['regressions'],*individuals['regressions']]
    if not control['passed']:failures.append('controlled_notes_damaged')
    report['initial_regressions']=failures;(out/'initial-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'initial_regressions':failures,'test_before':groups['test']['errors_before'],'test_after':groups['test']['errors_after']}),flush=True)
    if failures or args.initial_only:
        report.update(promotion_eligible=False,continuation_evaluation='not_run_due_to_existing_regressions' if failures else 'pending_explicit_full_evaluation')
    else:
        cache=out/'continuation-cache';cache.mkdir(exist_ok=True);jobs=[(root,cache,e) for e in entries]
        try:
            with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(continuation_cache,jobs))
        except BrokenProcessPool:
            for job in jobs:continuation_cache(job)
        records=[];skipped=[]
        for entry in entries:
            file=cache/f"{entry['id']}.json";value=json.loads(file.read_text())
            if value.get('skipped'):skipped.append(entry['id']);continue
            records.append(record(root,entry['id'],file,'continuation',8.,4.))
        future=compare(records,model);report['continuation']=future;report['continuation_skipped']=skipped
        future_gain=future['errors_after']<future['errors_before'] or sum(r['recovered'] for r in future['after'])>sum(r['recovered'] for r in future['before'])
        report['promotion_eligible']=not future['regressions'] and bool(records) and future_gain and groups['dev']['errors_after']<groups['dev']['errors_before'] and groups['test']['errors_after']<groups['test']['errors_before']
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for name in ['hum_refiner.py','hum_refiner_validation.py']: (out/name).write_text(Path(__file__).with_name(name).read_text())
    print(json.dumps({'promotion_eligible':report['promotion_eligible'],'report':str(out/'report.json')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--initial-only',action='store_true');p.add_argument('--checkpoint',type=Path);run(p.parse_args())
