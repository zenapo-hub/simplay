"""Train same-pitch attack verification on real attacks and synthetic interior cuts."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from app import hum_neural
from app.hum_training import digest, read_recordings, read_external
from app.hum_decoder_training import safe_against
from app.hum_training_audit import result_metrics
from app.hum_attack_support import AttackVerifier, acoustic_grid, attack_features, apply_verifier, FEATURE_VERSION
from app.models import DetectedNote


def run(args):
    torch.set_num_threads(2);args.output.mkdir(exist_ok=False,parents=True)
    source=json.loads(args.baseline.read_text());manifest=source['manifest']
    records=read_recordings(manifest,args.data_root)+read_external(manifest,args.data_root)
    saved={r['id']:r for r in source['baseline']}
    if any(digest(hum_neural.ASSETS/name)!=sha for name,sha in source['baseline_assets_sha256'].items()):raise ValueError('Baseline assets changed')
    grids={r.identifier:acoustic_grid(r.audio,r.sample_rate) for r in records if r.split!='external-regression'}
    train=[r for r in records if r.split=='train'];dev=next(r for r in records if r.split=='dev')
    x=[];y=[];provenance=[]
    for r in train:
        grid=grids[r.identifier]
        for i,n in enumerate(r.reference):
            if i and n['pitch']==r.reference[i-1]['pitch'] and n['start']-r.reference[i-1]['end']<=.03:
                x.append(attack_features(grid,n['start']));y.append(1.);provenance.append({'id':r.identifier,'time':n['start'],'kind':'labeled_repeated_attack'})
            if n['end']-n['start']>.32:
                for fraction in (.35,.65):
                    t=n['start']+fraction*(n['end']-n['start'])
                    if min(t-n['start'],n['end']-t)<.11:continue
                    x.append(attack_features(grid,t));y.append(0.);provenance.append({'id':r.identifier,'time':t,'kind':'synthetic_cut_inside_labeled_note'})
    x=np.stack(x);mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.1)
    tensor=torch.from_numpy((x-mean)/scale);target=torch.tensor(y,dtype=torch.float32)
    baseline_notes={key:[DetectedNote(**n) for n in row['notes']] for key,row in saved.items()}
    dev_base=saved[dev.identifier]
    if not dev_base.get('adaptive_output_used'):raise ValueError('Development recording must exercise the adaptive decoder')
    selection=None;runs=[]
    # Whole recordings remain separate. No development examples enter gradients.
    for seed in (1701,1901):
        for decay in (.03,.3):
            torch.manual_seed(seed);model=AttackVerifier();opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=decay)
            history=[]
            for epoch in range(1,201):
                model.train();opt.zero_grad();logits=model(tensor+torch.randn_like(tensor)*.03)
                loss=nn.functional.binary_cross_entropy_with_logits(logits,target,pos_weight=torch.tensor((len(y)-sum(y))/sum(y)))
                loss.backward();opt.step()
                if epoch%20:continue
                model.eval()
                for threshold in (.02,.05,.1,.2,.3):
                    notes=apply_verifier(baseline_notes[dev.identifier],grids[dev.identifier],model,mean,scale,threshold)
                    metrics=result_metrics(dev,notes)
                    if safe_against(dev_base,metrics) and metrics['note_name_edit_errors']<dev_base['note_name_edit_errors']:
                        rank=(metrics['note_name_edit_errors'],-metrics['onsets']['f1'],threshold)
                        if selection is None or rank<selection['rank']:
                            selection={'seed':seed,'weight_decay':decay,'epoch':epoch,'threshold':threshold,'rank':rank,'dev_metrics':metrics}
                            torch.save({'state_dict':model.state_dict(),'mean':mean.tolist(),'scale':scale.tolist(),'threshold':threshold,'feature_version':FEATURE_VERSION,'training_ids':[r.identifier for r in train],'examples':len(y)},args.output/'hum-attack-verifier-v1.pt')
                history.append({'epoch':epoch,'loss':float(loss.detach())})
            runs.append({'seed':seed,'weight_decay':decay,'history':history})
            print(json.dumps({'seed':seed,'weight_decay':decay,'selected':selection}),flush=True)
    result=[]
    if selection:
        payload=torch.load(args.output/'hum-attack-verifier-v1.pt',weights_only=True);model=AttackVerifier();model.load_state_dict(payload['state_dict']);model.eval()
        for r in records:
            notes=baseline_notes[r.identifier]
            # Match the production scope, including its earlier decoding and voice guards.
            supported=bool(saved[r.identifier].get('adaptive_output_used'))
            if supported:
                grid=grids.get(r.identifier)
                if grid is None:grid=acoustic_grid(r.audio,r.sample_rate)
                notes=apply_verifier(notes,grid,model,mean,scale,selection['threshold'])
            result.append({'id':r.identifier,'split':r.split,'adaptive_scope':supported,**result_metrics(r,notes),'notes':[n.model_dump() for n in notes]})
    else:result=source['baseline']
    regressions=[r['id'] for r in result if not safe_against(saved[r['id']],r)]
    report={'schema_version':'hum-attack-verifier-training/2','scope':'adaptive decoder outputs only','selection':selection,'runs':runs,'examples':provenance,'baseline':source['baseline'],'candidate':result,'regressions':regressions,'promotion_eligible':bool(selection and not regressions),'manifest':manifest,'baseline_assets_sha256':source['baseline_assets_sha256'],'limitations':['Small personal-singer development experiment. Prior development recordings, not unseen validation.','Synthetic negatives are cuts within labeled notes, not independent recorded negative examples.','Existing labels were assisted by past decoders.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copy2(Path(__file__),args.output/'trainer-source.py');shutil.copy2(Path(__file__).with_name('hum_attack_support.py'),args.output/'feature-source.py')
    print(json.dumps({'complete':True,'promotion_eligible':report['promotion_eligible'],'regressions':regressions}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())


if __name__=='__main__':main()
