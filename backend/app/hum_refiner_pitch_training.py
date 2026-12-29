"""Train the residual pitch head independently; the learned attack head is frozen."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
from app.hum_refiner import Refiner,consensus_targets,apply,INFERENCE_POLICY
from app.hum_refiner_validation import record
from app.hum_refiner_training import measures,total
from app.hum_training import digest


def run(args):
    torch.set_num_threads(2);torch.manual_seed(2802);rng=np.random.default_rng(2802)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise ValueError('Use a fresh experiment output')
    manifest=json.loads((args.run/'manifest.json').read_text());root=args.data_root/'benchmarks/vocadito/source'
    base=torch.load(args.run/'candidate.pt',map_location='cpu',weights_only=True);model=Refiner(args.run/'candidate.pt')
    model.attack.eval().requires_grad_(False);pitch=model.pitch
    train=[];dev=[]
    for e in manifest['records']:
        if e['split'] not in ['train','dev']:continue
        r=record(root,e['id'],args.run/'prepared'/f"{e['id']}.json",e['split'],0.,8.)
        y,mask=consensus_targets(r.notes,*r.references,r.features['evidence']['bases'])
        if int(mask.sum())!=e['pitch_targets']:raise ValueError('Training target parity changed')
        r.y=torch.tensor(y);r.valid=torch.tensor(mask)
        if e['split']=='train':train.append(r)
        else:
            with torch.inference_mode():r.onsets=model.attack(r.features['acoustic']).sigmoid()[0].numpy()
            dev.append(r)
    labels=np.concatenate([r.y[r.valid].numpy() for r in train]);counts=np.bincount(labels,minlength=5)
    weights=torch.tensor(np.clip(np.sqrt(len(labels)/(5*np.maximum(counts,1))),.5,3),dtype=torch.float32)
    optimizer=torch.optim.AdamW(pitch.parameters(),lr=.001,weight_decay=.01)
    best=(float('inf'),float('inf'),float('inf'));history=[];stale=0
    for epoch in range(args.epochs+1):
        losses=[]
        if epoch:
            pitch.train()
            for i in rng.permutation(len(train)):
                r=train[i]
                if not r.valid.any():continue
                optimizer.zero_grad();features=r.features['pitch']+torch.randn_like(r.features['pitch'])*.015
                loss=nn.functional.cross_entropy(pitch(features)[0][r.valid],r.y[r.valid],weight=weights)
                loss.backward();nn.utils.clip_grad_norm_(pitch.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        pitch.eval();outputs={}
        with torch.inference_mode():
            for r in dev:outputs[r.identifier]=pitch(r.features['pitch'])[0].softmax(-1).numpy()
        options=[]
        for threshold in [.55,.7,.85,.95,1.1]:
            rows=[]
            for r in dev:
                notes=apply(r.notes,r.features['evidence'],outputs[r.identifier],r.onsets,r.audio,r.sr,pitch_threshold=threshold,attack_threshold=base['settings']['attack_threshold'])
                scores=[measures(ref,notes) for ref in r.references]
                rows.append({'errors':float(np.mean([s['errors'] for s in scores])),'onset_f1':float(np.mean([s['onset_f1'] for s in scores]))})
            score=total(rows);options.append(((score[0],-score[1],-threshold),threshold))
        score,threshold=min(options,key=lambda x:x[0]);improved=score<best
        if improved:
            best=score;stale=0;bundle={**base,'pitch':pitch.state_dict(),'inference_policy':INFERENCE_POLICY,'settings':{**base['settings'],'pitch_threshold':threshold},'pitch_epoch':epoch,'pitch_training_ids':[r.identifier for r in train],'pitch_training_method':'independent CE; inverse-sqrt class weights; only A1/A2 consensus; no test gradients','parent_checkpoint_sha256':digest(args.run/'candidate.pt')}
            torch.save(bundle,out/'candidate.pt')
        else:stale+=1
        history.append({'epoch':epoch,'loss':float(np.mean(losses)) if losses else None,'development_errors':score[0],'threshold':threshold,'selected':improved})
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        if epoch%10==0 or improved:print(json.dumps(history[-1]),flush=True)
        if epoch>=60 and stale>=60:break
    selected=Refiner(out/'candidate.pt');p=[];y=[]
    with torch.inference_mode():
        for r in train:p.extend(selected.pitch(r.features['pitch'])[0].softmax(-1).numpy()[r.valid]);y.extend(r.y[r.valid].numpy())
    p=np.array(p);y=np.array(y);changed=y!=2
    report={'training_intervals':len(y),'correction_targets':int(changed.sum()),'class_counts':counts.tolist(),'class_weights':weights.tolist(),'training_accuracy':float(np.mean(p.argmax(-1)==y)),'correction_target_accuracy':float(np.mean(p.argmax(-1)[changed]==y[changed])),'selected_epoch':selected.payload['pitch_epoch'],'settings':selected.payload['settings'],'checkpoint_sha256':digest(out/'candidate.pt'),'parent_checkpoint_sha256':digest(args.run/'candidate.pt'),'attack_weights_unchanged':all(torch.equal(a,b) for a,b in zip(base['attack'].values(),selected.payload['attack'].values())),'selection':'development only; higher threshold breaks equal-score ties','test_or_personal_labels_used_for_gradients':False,'app_changed':False}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=160);run(p.parse_args())
