"""Corrected acoustic-pitch objective, upstream of untouched musical tuning.

Only observable sung-pitch labels supervise this head. Targets its current
inference safety policy forbids are masked, never relabeled as 'keep'.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import torch
from torch import nn
from app import hum_melody as m
from app.hum_cleanup import MelodyCleanup
from app.hum_refiner import inputs,consensus_targets,apply
from app.hum_refiner_training import references,measures
from app.hum_refiner_validation import clipped
from app.hum_pitch_objective_audit import baseline
from app.hum_training import digest,read_recordings,edit_distance
from app.models import PitchFrame


def training_targets(notes,refs,evidence):
    y,consensus=consensus_targets(notes,*refs,evidence['bases'])
    delta=y-2;center=evidence['observations'][:,0] if len(notes) else np.array([]);base=evidence['bases']
    allowed=(delta==0)|(abs(center-base-delta)+.12<abs(center-base))
    return y,consensus,consensus&allowed


def adjust(model,r,threshold):
    if not r.raw:return []
    with torch.inference_mode():p=model(r.features['pitch'])[0].softmax(-1).numpy()
    return apply(r.raw,r.features['evidence'],p,np.zeros(r.features['acoustic'].shape[-1]),r.audio,r.sr,pitch_threshold=threshold,attack_threshold=1.1)


def score(records,model=None,threshold=1.1):
    result=[]
    for r in records:
        raw=r.raw if model is None else adjust(model,r,threshold)
        final,_=baseline(r.audio,r.sr,r.frames,raw)
        values=[measures(ref,final) for ref in r.refs]
        result.append({'id':r.id,'errors':float(np.mean([v['errors'] for v in values])),'onset_f1':float(np.mean([v['onset_f1'] for v in values])),'recovered':sum(v['recovered'] for v in values),'count':len(final)})
    return result


def load_public(root,run,out):
    source=root/'benchmarks/vocadito/source';manifest=json.loads((run/'manifest.json').read_text());result=[];entries=[]
    for e in manifest['records']:
        audio_path=source/'Audio'/f"{e['id']}.wav"
        if digest(audio_path)!=e['audio_sha256']:raise ValueError('Audio changed')
        for a in ['A1','A2']:
            if digest(source/'Annotations/Notes'/f"{e['id']}_notes{a}.csv")!=e[a+'_sha256']:raise ValueError('Annotation changed')
        audio,sr=librosa.load(audio_path,sr=16000,duration=8.)
        frames=[PitchFrame(**f) for f in json.loads((run/'prepared'/f"{e['id']}.json").read_text())['frames']]
        _,raw=baseline(audio,sr,frames);features=inputs(audio,sr,raw,frames)
        refs=[clipped(references(source,e['id'],a),0.,len(audio)/sr) for a in ['A1','A2']]
        y,valid,eligible=training_targets(raw,refs,features['evidence'])
        result.append(SimpleNamespace(id=e['id'],split=e['split'],audio=audio,sr=sr,frames=frames,raw=raw,features=features,refs=refs,y=torch.tensor(y),mask=torch.tensor(eligible)))
        entries.append({**e,'raw_intervals':len(raw),'consensus_targets':int(valid.sum()),'consensus_corrections':int(((y!=2)&valid).sum()),'supervised_targets':int(eligible.sum()),'actionable_corrections':int(((y!=2)&eligible).sum()),'unsupported_targets_masked':int((valid&~eligible).sum())})
    payload={'stage':'before_musical_normalization','target_kind':'observed_sung_pitch','policy':'only_actions_supported_by_current_acoustic_gate','records':entries,'baseline_version':m.MODEL_VERSION,'source_run_manifest_sha256':digest(run/'manifest.json'),'inference_inputs':['audio','frozen_pitch_frames','raw_detected_notes'],'limitations':['This objective does not infer a different intended melody from incorrectly sung notes.','Tracker-opposing targets need independent acoustic evidence and a different action policy.','Known personal material and previously inspected public splits are regression checks, not pristine holdouts.']}
    (out/'manifest.json').write_text(json.dumps(payload,indent=2)+'\n');return result,payload


def run(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True)
    records,manifest=load_public(args.data_root,args.run,out);train=[r for r in records if r.split=='train'];dev=[r for r in records if r.split=='dev']
    torch.manual_seed(2901);rng=np.random.default_rng(2901);model=MelodyCleanup()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    labels=np.concatenate([r.y[r.mask].numpy() for r in train]);counts=np.bincount(labels,minlength=5)
    weights=torch.tensor(np.clip(np.sqrt(len(labels)/(5*np.maximum(counts,1))),.5,3),dtype=torch.float32)
    best=(float('inf'),float('inf'));history=[]
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            for i in rng.permutation(len(train)):
                r=train[i]
                if not r.mask.any():continue
                optimizer.zero_grad();logits=model(r.features['pitch'])[0]
                loss=nn.functional.cross_entropy(logits[r.mask],r.y[r.mask],weight=weights);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        model.eval();options=[]
        for threshold in [.7,.9,1.1]:
            rows=score(dev,model,threshold);key=(sum(r['errors'] for r in rows),-threshold)
            options.append((key,threshold))
        key,threshold=min(options,key=lambda x:x[0]);selected=key<best
        if selected:
            best=key;torch.save({'schema':'acoustic-pre-normalization/1','state_dict':model.state_dict(),'threshold':threshold,'epoch':epoch,'stage':'before_musical_normalization','target_kind':'observed_sung_pitch','manifest_sha256':digest(out/'manifest.json')},out/'candidate.pt')
        history.append({'epoch':epoch,'development_errors':key[0],'threshold':threshold,'selected':selected})
        if selected or epoch%20==0:print(json.dumps(history[-1]),flush=True)
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    saved=torch.load(out/'candidate.pt',map_location='cpu',weights_only=True);model.load_state_dict(saved['state_dict']);model.eval();threshold=saved['threshold']
    cohorts={}
    for split in ['dev','test','regression']:
        group=[r for r in records if r.split==split];before=score(group);after=score(group,model,threshold)
        cohorts[split]={'before':before,'after':after,'regressions':[a['id'] for a,b in zip(before,after) if b['errors']>a['errors'] or b['recovered']<a['recovered'] or b['onset_f1']+1e-9<a['onset_f1']]}
    personal=[];source=json.loads((args.data_root/'local-tests/automated-training/expanded-manifest.json').read_text())
    for r in read_recordings(source,args.data_root):
        before,raw=baseline(r.audio,r.sample_rate,r.frames);x=SimpleNamespace(raw=raw,features=inputs(r.audio,r.sample_rate,raw,r.frames),audio=r.audio,sr=r.sample_rate)
        after,_=baseline(r.audio,r.sample_rate,r.frames,adjust(model,x,threshold));personal.append({'id':r.identifier,'before':measures(r.reference,before),'after':measures(r.reference,after)})
    folder=args.data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';audio,sr=librosa.load(folder/'normalized.wav',sr=16000);frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())]
    before,raw=baseline(audio,sr,frames);x=SimpleNamespace(raw=raw,features=inputs(audio,sr,raw,frames),audio=audio,sr=sr);after,_=baseline(audio,sr,frames,adjust(model,x,threshold));guide=json.loads((args.data_root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes']
    bc={'before_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in before]),'after_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in after]),'before_count':len(before),'after_count':len(after)}
    report={'stage':saved['stage'],'target_kind':saved['target_kind'],'selected_epoch':saved['epoch'],'threshold':threshold,'training_counts':{k:sum(r[k] for r in manifest['records'] if r['split']=='train') for k in ['consensus_targets','consensus_corrections','supervised_targets','actionable_corrections','unsupported_targets_masked']},'cohorts':cohorts,'personal':personal,'bc52':bc,'app_changed':False,'promoted':False,'limitations':manifest['limitations']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['cohorts','personal']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=80);run(p.parse_args())
