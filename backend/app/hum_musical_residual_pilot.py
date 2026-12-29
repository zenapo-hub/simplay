"""Musical-note objective after tuning, with no pull-toward-tracker rule.

Training-only observation perturbations retain the original annotated note
identity. They are synthetic feature examples, not new independent recordings.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import librosa
import numpy as np
import torch
from torch import nn
from app.hum_cleanup import MelodyCleanup,measure_sequence,sequence_features,cleanup_notes
from app.hum_refiner import consensus_targets
from app.hum_refiner_training import references,measures
from app.hum_refiner_validation import clipped
from app.hum_pitch_objective_audit import baseline
from app.hum_training import read_recordings,digest,edit_distance
from app.models import PitchFrame

SCHEMA='musical-residual/1'


class MusicalRefiner:
    def __init__(self,path):
        self.payload=torch.load(path,map_location='cpu',weights_only=True)
        if self.payload.get('schema')!=SCHEMA or self.payload.get('stage')!='after_musical_normalization':raise ValueError('Wrong musical refiner stage')
        self.model=MelodyCleanup().eval();self.model.load_state_dict(self.payload['state_dict'])
    def refine(self,notes,frames):
        return cleanup_notes(notes,measure_sequence(notes,frames),self.model,self.payload['threshold'])


def prepare(root,source,out,variants):
    original=json.loads((source/'manifest.json').read_text());folder=root/'benchmarks/vocadito/source';records=[];examples=[];entries=[];rng=np.random.default_rng(2902)
    for e in original['records']:
        path=folder/'Audio'/f"{e['id']}.wav"
        if digest(path)!=e['audio_sha256']:raise ValueError('Source changed')
        for a in ['A1','A2']:
            if digest(folder/'Annotations/Notes'/f"{e['id']}_notes{a}.csv")!=e[a+'_sha256']:raise ValueError('Labels changed')
        audio,sr=librosa.load(path,sr=16000,duration=8.)
        frames=[PitchFrame(**f) for f in json.loads((source/'prepared'/f"{e['id']}.json").read_text())['frames']]
        notes,_=baseline(audio,sr,frames);refs=[clipped(references(folder,e['id'],a),0.,len(audio)/sr) for a in ['A1','A2']]
        records.append(SimpleNamespace(id=e['id'],split=e['split'],notes=notes,frames=frames,refs=refs))
        if e['split']!='train':continue
        for variant in range(variants+1):
            observed=frames
            if variant:
                clock=np.array([f.time_seconds for f in frames]);shift=np.full(len(clock),rng.uniform(-.3,.3))
                for n in refs[0]:
                    if rng.random()<.35:shift[(clock>=n['start'])&(clock<n['end'])]+=rng.choice([-1,1])*rng.uniform(.25,.7)
                shift=np.convolve(shift,np.ones(9)/9,mode='same')
                observed=[f.model_copy(update={'midi':float(f.midi+delta),'frequency_hz':float(librosa.midi_to_hz(f.midi+delta))}) if f.midi is not None and f.voiced else f for f,delta in zip(frames,shift)]
                observed_notes,_=baseline(audio,sr,observed)
            else:observed_notes=notes
            evidence=measure_sequence(observed_notes,observed);y,valid=consensus_targets(observed_notes,*refs,evidence['bases'])
            examples.append((torch.from_numpy(sequence_features(evidence))[None],torch.tensor(y),torch.tensor(valid)))
            entries.append({'id':e['id'],'variant':variant,'valid':int(valid.sum()),'keep':int(((y==2)&valid).sum()),'corrections':int(((y!=2)&valid).sum())})
        print(json.dumps({'prepared_training_source':e['id']}),flush=True)
    payload={'stage':'after_musical_normalization','target':'original annotated note identity; unchanged under training-only observation perturbations','inference_rule':'calibrated learned correction confidence; no hard proximity-to-original-tracker objective','training_examples':entries,'source_manifest_sha256':digest(source/'manifest.json'),'variants_per_training_recording':variants,'limitations':['Perturbed frames approximate intonation/tracking errors; they are not newly recorded human performances.','No new independent families are created by augmentation.','No user recording supplies gradients or development selection.','Existing public and personal comparisons are reused regression material.']}
    (out/'manifest.json').write_text(json.dumps(payload,indent=2)+'\n');return records,examples


def score(records,model=None,threshold=1.1):
    rows=[]
    for r in records:
        notes=r.notes if model is None else cleanup_notes(r.notes,measure_sequence(r.notes,r.frames),model,threshold)
        values=[measures(ref,notes) for ref in r.refs]
        rows.append({'id':r.id,'errors':float(np.mean([v['errors'] for v in values])),'count':len(notes),'recovered':sum(v['recovered'] for v in values),'onset_f1':float(np.mean([v['onset_f1'] for v in values]))})
    return rows


def run(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(parents=True,exist_ok=True)
    records,train=prepare(args.data_root,args.run,out,args.variants);dev=[r for r in records if r.split=='dev'];before_dev=score(dev)
    torch.manual_seed(2903);rng=np.random.default_rng(2903);model=MelodyCleanup()
    with torch.no_grad():model.output[-1].bias[2]=3.
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);best=(float('inf'),0.);history=[]
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            for i in rng.permutation(len(train)):
                x,y,mask=train[i]
                if not mask.any():continue
                optimizer.zero_grad();loss=nn.functional.cross_entropy(model(x)[0][mask],y[mask],weight=torch.tensor([1.,1.,3.,1.,1.]))
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        model.eval();options=[]
        for threshold in [.85,.95,.99,1.1]:
            rows=score(dev,model,threshold)
            if any(b['errors']>a['errors'] or b['recovered']<a['recovered'] for a,b in zip(before_dev,rows)):continue
            options.append(((sum(r['errors'] for r in rows),-threshold),threshold))
        key,threshold=min(options,key=lambda x:x[0]);selected=key<best
        if selected:
            best=key;torch.save({'schema':SCHEMA,'stage':'after_musical_normalization','state_dict':model.state_dict(),'threshold':threshold,'epoch':epoch,'manifest_sha256':digest(out/'manifest.json'),'objective':'musical note identity with asymmetric penalty for altering correct notes'},out/'candidate.pt')
        history.append({'epoch':epoch,'development_errors':key[0],'threshold':threshold,'selected':selected})
        if selected or epoch%10==0:print(json.dumps(history[-1]),flush=True)
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n');selected=MusicalRefiner(out/'candidate.pt');model=selected.model;threshold=selected.payload['threshold']
    cohorts={}
    for split in ['dev','test','regression']:
        group=[r for r in records if r.split==split];a=score(group);b=score(group,model,threshold);cohorts[split]={'before':a,'after':b,'regressions':[x['id'] for x,y in zip(a,b) if y['errors']>x['errors'] or y['recovered']<x['recovered']]}
    own=[];manifest=json.loads((args.data_root/'local-tests/automated-training/expanded-manifest.json').read_text())
    for r in read_recordings(manifest,args.data_root):
        notes,_=baseline(r.audio,r.sample_rate,r.frames);new=selected.refine(notes,r.frames)
        own.append({'id':r.identifier,'before':measures(r.reference,notes),'after':measures(r.reference,new)})
    folder=args.data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';audio,sr=librosa.load(folder/'normalized.wav',sr=16000);frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())];notes,_=baseline(audio,sr,frames);new=selected.refine(notes,frames);guide=json.loads((args.data_root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes']
    bc={'before_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in notes]),'after_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in new]),'count_before':len(notes),'count_after':len(new)}
    report={'objective':'musical notes after tuning; preserve note identity under observation perturbation','selected_epoch':selected.payload['epoch'],'threshold':threshold,'cohorts':cohorts,'personal':own,'bc52':bc,'app_changed':False,'promoted':False,'checkpoint_sha256':digest(out/'candidate.pt'),'limitations':['Small, previously inspected corpus; existing test material is reused regression data.','This experiment cannot establish unseen-recording generalization.','No source audio or intended note names are required at inference beyond the automatic notes/frames.']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'selected_epoch':report['selected_epoch'],'threshold':threshold}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--variants',type=int,default=4);run(p.parse_args())
