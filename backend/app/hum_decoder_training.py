"""Conservative decoder-interval training with complete-output development selection."""
import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from scipy.signal import find_peaks
from torch import nn

from app import hum_melody, hum_neural
from app.hum_training import digest, read_recordings, read_external, use_assets, augmented_views
from app.hum_training_audit import replay, result_metrics


def interval_targets(intervals, centers, reference):
    """Supervise only unambiguous intervals with a representable pitch correction."""
    targets, mask = [], []
    for (start, end), center in zip(intervals, centers):
        # Require both whole interval and the stable measurement window to agree.
        def coverage(left, right):
            votes = {}
            for n in reference:
                overlap = max(0., min(right,n['end'])-max(left,n['start']))
                votes[n['pitch'] % 12] = votes.get(n['pitch'] % 12,0.)+overlap
            return max(votes, key=votes.get), max(votes.values())/max(1e-9,right-left)
        key, share = coverage(start,end)
        core_key, core_share = coverage(start+.25*(end-start),start+.70*(end-start))
        target = key+12*round((center-key)/12)
        correction = int(target-round(center))
        mask.append(share >= .85 and core_share >= .9 and key == core_key and abs(correction)<=1 and abs(target-center)<=1.5)
        targets.append(int(np.clip(correction,-1,1))+1)
    return torch.tensor(targets), torch.tensor(mask)


def decoded_intervals(record, detected, model, threshold):
    with torch.inference_mode():
        probs = model(record.features).sigmoid()[0].numpy()
    attacks = find_peaks(probs, height=threshold, distance=14, prominence=.15)[0]*.01
    phrases = []
    for n in detected:
        if not phrases or n.start_seconds-phrases[-1][-1].end_seconds>.11: phrases.append([])
        phrases[-1].append(n)
    result=[]
    for phrase in phrases:
        start,end=phrase[0].start_seconds,phrase[-1].end_seconds
        cuts=[start,*attacks[(attacks>=start+.20)&(attacks<=end-.10)]]
        result.extend(zip(cuts,[*cuts[1:],end]))
    return result


def score(records, detected, assets):
    use_assets(assets)
    result=[]
    for r in records:
        notes,route=replay(r,detected[r.identifier])
        result.append({'id':r.identifier,'split':r.split,**route,**result_metrics(r,notes),
                       'notes':[n.model_dump() for n in notes]})
    return result


def save_models(folder, onset, pitch, threshold, metadata):
    torch.save({'state_dict':onset.state_dict(),'threshold':threshold,**metadata},folder/'hum-onset-v2.pt')
    torch.save({'state_dict':pitch.state_dict(),'feature_version':'attack-sustain-release/1',**metadata},folder/'hum-pitch-v3.pt')


def safe_against(before, after):
    return (after['note_name_edit_errors'] <= before['note_name_edit_errors'] and
            after['onsets']['f1']+1e-9 >= before['onsets']['f1'] and
            after['repeated_attacks']['onset_and_pitch_matched'] >= before['repeated_attacks']['onset_and_pitch_matched'] and
            after['matched_onset_pitch_class_errors'] <= before['matched_onset_pitch_class_errors'])


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    manifest=json.loads(args.manifest.read_text())
    for r in manifest['records']:
        if r['id'].startswith('7879eb72'):r['split']='dev'
        elif r['split']=='dev':r['split']='regression'
    manifest['limitations'].append('Development recording previously used in earlier training. Reassigned before this experiment; not an unseen holdout.')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assets=hum_neural.ASSETS
    original_hashes={p.name:digest(p) for p in assets.glob('hum-*')}
    records=read_recordings(manifest,args.data_root)
    external=read_external(manifest,args.data_root)
    train=[r for r in records if r.split=='train'];dev=[r for r in records if r.split=='dev']
    detected={}
    for r in records+external:
        strong,possible=hum_melody._articulation_cues(r.audio,r.sample_rate)
        detected[r.identifier]=hum_melody.decode_frames(r.frames,hum_melody.attack_times(r.audio,r.sample_rate),len(r.audio)/r.sample_rate,strong,possible)
    baseline=score(records+external,detected,assets)
    base_dev=next(x for x in baseline if x['split']=='dev')
    onset0,threshold=hum_neural.load_adaptive_onset();pitch0=hum_neural.load_phase_pitch()
    views={r.identifier:augmented_views(r) for r in train}
    examples=[]
    for r in train:
        intervals=decoded_intervals(r,detected[r.identifier],onset0,threshold)
        times=np.array([f.time_seconds for f in r.frames]);pitches=np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability>=.75 else np.nan for f in r.frames])
        measured=[hum_neural.note_centers([interval],times,pitches) for interval in intervals]
        centers=np.array([float(value[0]) if value is not None else np.nan for value in measured])
        valid=np.isfinite(centers)
        if not valid.any():continue
        # Fill only context features; missing-core intervals never get supervised targets.
        centers=np.interp(np.arange(len(centers)),np.flatnonzero(valid),centers[valid])
        inputs,_=hum_neural.phase_features(centers,intervals,times,pitches)
        targets,mask=interval_targets(intervals,centers,r.reference)
        mask &= torch.from_numpy(valid)
        x=torch.from_numpy(inputs)
        with torch.no_grad(): teacher=pitch0(x).softmax(-1)
        examples.append((x,targets,mask,teacher))
    print(json.dumps({'train_recordings':len(train),'decoder_examples':sum(len(x[0]) for x in examples),'unambiguous_examples':sum(int(x[2].sum()) for x in examples),'dev_baseline_errors':base_dev['note_name_edit_errors']}),flush=True)
    runs=[];selection=None
    try:
        for profile,rate in [('onset',.00002),('onset',.0001),('onset',.0002),('pitch',.00002),('pitch',.0001),('pitch',.0002)]:
            torch.manual_seed(2401)
            rng=np.random.default_rng(2401)
            name=f'{profile}-lr{rate:g}';folder=args.output/name;folder.mkdir()
            for source in assets.glob('hum-*'):shutil.copy2(source,folder/source.name)
            onset=copy.deepcopy(onset0);pitch=copy.deepcopy(pitch0)
            optimizer=torch.optim.AdamW((onset if profile=='onset' else pitch).parameters(),lr=rate,weight_decay=.03)
            history=[]
            for epoch in range(1,args.epochs+1):
                (onset if profile=='onset' else pitch).train()
                if profile=='onset':
                    for r in train:
                        x,y=views[r.identifier][int(rng.integers(4))]
                        optimizer.zero_grad()
                        logits=onset(x)
                        with torch.no_grad():teacher=onset0(x).sigmoid()
                        loss=nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor(6.))+.5*nn.functional.binary_cross_entropy_with_logits(logits,teacher)
                        loss.backward();nn.utils.clip_grad_norm_(onset.parameters(),1.);optimizer.step()
                else:
                    for x,y,mask,teacher in examples:
                        optimizer.zero_grad();logits=pitch(x)
                        supervised=nn.functional.cross_entropy(logits[mask],y[mask]) if mask.any() else logits.sum()*0
                        # Distill on every production-like interval, including ambiguous transitions.
                        loss=supervised+2.*nn.functional.kl_div(logits.log_softmax(-1),teacher,reduction='batchmean')
                        loss.backward();nn.utils.clip_grad_norm_(pitch.parameters(),1.);optimizer.step()
                if epoch%10 and epoch!=args.epochs:continue
                meta={'experiment':'decoder-interval/1','profile':profile,'learning_rate':rate,'epoch':epoch,
                      'gradient_training_ids':[r.identifier for r in train],
                      'frozen_component':'pitch' if profile=='onset' else 'onset'}
                save_models(folder,onset,pitch,threshold,meta)
                metrics=score(dev,detected,folder)[0]
                summary={'epoch':epoch,'errors':metrics['note_name_edit_errors'],'onset_f1':metrics['onsets']['f1'],'repeats':metrics['repeated_attacks']['onset_and_pitch_matched']}
                history.append(summary);print(json.dumps({'candidate':name,**summary}),flush=True)
                rank=(metrics['note_name_edit_errors'],-metrics['onsets']['f1'])
                if safe_against(base_dev,metrics) and rank<(base_dev['note_name_edit_errors'],-base_dev['onsets']['f1']) and (selection is None or rank<selection['rank']):
                    selected=args.output/'selected';selected.mkdir(exist_ok=True)
                    for source in folder.glob('hum-*'):shutil.copy2(source,selected/source.name)
                    selection={'candidate':name,'epoch':epoch,'rank':rank,'assets':str(selected),'dev_metrics':metrics}
            runs.append({'candidate':name,'history':history})
            (args.output/'progress.json').write_text(json.dumps(runs,indent=2)+'\n')
        final=score(records+external,detected,Path(selection['assets'])) if selection else baseline
        regressions=[a['id'] for b,a in zip(baseline,final) if not safe_against(b,a)]
        improved=sum(x['note_name_edit_errors'] for x in final)<sum(x['note_name_edit_errors'] for x in baseline)
        report={'schema_version':'hum-decoder-training/1','manifest':manifest,'runs':runs,'selection':selection,'baseline':baseline,'candidate':final,'regressions':regressions,'promotion_eligible':bool(selection and improved and not regressions),'baseline_assets_sha256':original_hashes,'pitch_training_decoder_intervals':sum(len(x[0]) for x in examples),'unambiguous_pitch_intervals':sum(int(x[2].sum()) for x in examples),'limitations':manifest['limitations']}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        shutil.copy2(Path(__file__),args.output/'trainer-source.py')
        print(json.dumps({'complete':True,'selected':None if selection is None else selection['candidate'],'promotion_eligible':report['promotion_eligible']}),flush=True)
    finally:use_assets(assets)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60)
    args=p.parse_args()
    if args.epochs<1:p.error('epochs must be positive')
    run(args)


if __name__=='__main__':main()
