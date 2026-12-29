"""Train phrase cleanup with melody-family splits and frozen evaluation."""
import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
import torch
from torch import nn

from app import hum_melody as m, hum_neural
from app.hum_cleanup import MelodyCleanup, measure_sequence, sequence_features, cleanup_notes, FEATURE_VERSION
from app.hum_training import read_recordings,read_external,digest,edit_distance
from app.hum_training_audit import replay,result_metrics
from app.hum_decoder_training import safe_against


@dataclass
class Example:
    record: object
    notes: list
    evidence: dict
    targets: np.ndarray
    mask: np.ndarray
    family: str
    split: str


def assert_isolated(entries):
    seen_audio={};seen_family={}
    for e in entries:
        for value,seen,label in [(e['audio_sha256'],seen_audio,'audio'),(e['family'],seen_family,'melody family')]:
            if value in seen and seen[value]!=e['split']:
                raise ValueError(f'{label} crosses experiment splits')
            seen[value]=e['split']


def targets_for_intervals(notes,reference,bases):
    targets=[];mask=[]
    for note,base in zip(notes,bases):
        overlaps=[max(0.,min(note.end_seconds,n['end'])-max(note.start_seconds,n['start'])) for n in reference]
        index=int(np.argmax(overlaps));expected=reference[index]['pitch']
        delta=int((expected-int(round(base))+6)%12-6)
        total=sum(overlaps);share=max(overlaps)/max(total,1e-9)
        targets.append(int(np.clip(delta,-2,2))+2)
        mask.append(total/max(.001,note.duration_seconds)>=.6 and share>=.7 and abs(delta)<=2)
    return np.array(targets),np.array(mask)


def prepare(manifest,data_root,out):
    records=read_recordings(manifest,data_root);examples=[];entries=[]
    families={'db6c':'c-start','63d7':'aab','7879':'chromatic-c','fb04':'e-a','90db':'acb','45fb':'gee'}
    for r in records:
        prefix=r.identifier[:4];split='dev' if prefix in ('db6c','fb04') else 'train'
        r.audio=r.audio.astype(np.float32)
        strong,possible=m._articulation_cues(r.audio,r.sample_rate)
        detected=m.decode_frames(r.frames,m.attack_times(r.audio,r.sample_rate),len(r.audio)/r.sample_rate,strong,possible)
        notes,_=replay(r,detected);evidence=measure_sequence(notes,r.frames)
        targets,mask=targets_for_intervals(notes,r.reference,evidence['bases'])
        examples.append(Example(r,notes,evidence,targets,mask,families[prefix],split))
        entry=next(e for e in manifest['records'] if e['id']==r.identifier)
        entries.append({**entry,'split':split,'family':families[prefix]})
    # The new 52-note melody is scored in order; its guide has no verified hum timings.
    folder=data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e'
    entries.append({'id':folder.name,'split':'test','family':'bc52','audio_sha256':digest(folder/'normalized.wav'),
                    'recording':str(folder.relative_to(data_root)),'frames_sha256':digest(folder/'pitch-frames.json'),
                    'guide':'local-tests/original-melody/b-c-four-lines-notes.json',
                    'guide_sha256':digest(data_root/'local-tests/original-melody/b-c-four-lines-notes.json')})
    assert_isolated(entries)
    (out/'split-manifest.json').write_text(json.dumps({'entries':entries,'limitations':[
        'All material informed earlier development; this experiment alone excludes development/test melody families from gradients.',
        'Timing labels are acoustically assisted, not independent musician annotations.',
        'No external HumTrans comparison audio or MIDI enters training.']},indent=2)+'\n')
    return examples,entries


def augment(example,rng,rate):
    e={key:value.copy() for key,value in example.evidence.items()};labels=example.targets.copy();mask=example.mask.copy()
    shift=int(rng.integers(-6,7));e['bases']+=shift;e['observations']+=shift
    if rng.random()<.75:
        corrupt=rng.random(len(labels))<rate
        delta=rng.choice([-1,1],len(labels))*corrupt
        # Intonation mistakes affect both acoustics and the faithful transcription.
        e['bases']+=delta;e['observations']+=delta[:,None]
        residual=labels-2-delta;mask&=abs(residual)<=2;labels=np.clip(residual,-2,2)+2
        e['observations']+=rng.normal(0,.12,(len(labels),1))
        e['observations']+=rng.normal(0,.025,e['observations'].shape)
    e['durations']*=rng.uniform(.85,1.15)
    return torch.from_numpy(sequence_features(e))[None],torch.tensor(labels),torch.tensor(mask)


def score(examples,model,threshold):
    rows=[]
    for x in examples:
        notes=x.notes if model is None else cleanup_notes(x.notes,x.evidence,model,threshold)
        metrics=result_metrics(x.record,notes)
        rows.append({'id':x.record.identifier,'split':x.split,'family':x.family,**metrics,
                     'changed_pitches':sum(a.pitch!=b.pitch for a,b in zip(notes,x.notes)),
                     'notes':[n.model_dump() for n in notes]})
    return rows


def controls(model,threshold):
    from app.models import DetectedNote,PitchFrame
    rows=[]
    patterns={'chromatic_scale':list(range(48,61)),'held_accidental':[60,60,66,66,67,65,64,63,62],
              'repeated_attacks':[60]*8+[64]*4+[60]*4,'sustain':[61]}
    for name,pattern in patterns.items():
        for shift in (0,3,7):
            pitches=[p+shift for p in pattern]
            notes=[DetectedNote(name='control',pitch=p,start_seconds=i*.3,end_seconds=(i+1)*.3,duration_seconds=.3,velocity=100) for i,p in enumerate(pitches)]
            frames=[PitchFrame(time_seconds=i*.01,midi=p,frequency_hz=440*2**((p-69)/12),voiced=True,voiced_probability=.98,rms=.1) for i,p in enumerate([p for p in pitches for _ in range(30)])]
            after=cleanup_notes(notes,measure_sequence(notes,frames),model,threshold)
            rows.append({'pattern':name,'transpose':shift,'changed':sum(a.pitch!=b.pitch for a,b in zip(notes,after))})
    return rows


def run(args):
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    manifest=json.loads(args.manifest.read_text());examples,entries=prepare(manifest,args.data_root,args.output)
    train=[x for x in examples if x.split=='train'];dev=[x for x in examples if x.split=='dev']
    baseline=score(examples,None,1.);base_dev=[r for r in baseline if r['split']=='dev'];base_by_id={r['id']:r for r in baseline}
    (args.output/'baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
    counts={'training_recordings':len(train),'training_note_intervals':sum(len(x.notes) for x in train),
            'eligible_training_pairs':sum(int(x.mask.sum()) for x in train),'development_recordings':len(dev),
            'training_families':[x.family for x in train],'dev_families':[x.family for x in dev]}
    print(json.dumps(counts),flush=True);runs=[];selected=None
    for seed in (1701,1901):
        for corruption in (.1,.3):
            torch.manual_seed(seed);rng=np.random.default_rng(seed);model=MelodyCleanup()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
            name=f'seed-{seed}-corruption-{corruption}';history=[];best=None
            synthetic_hashes=set();synthetic_kinds={}
            for epoch in range(1,args.epochs+1):
                model.train()
                for _ in range(4):
                    for index in rng.permutation(len(train)):
                        features,targets,mask=augment(train[index],rng,corruption)
                        if not mask.any():continue
                        optimizer.zero_grad();logits=model(features)[0]
                        losses=nn.functional.cross_entropy(logits[mask],targets[mask],reduction='none')
                        weights=torch.where(targets[mask]==2,1.,3.)
                        loss=(losses*weights).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                if args.synthetic_steps:
                    from app.hum_cleanup_synthetic import synthetic_example
                    for _ in range(args.synthetic_steps):
                        features,targets,mask,signature,kind=synthetic_example(rng)
                        synthetic_hashes.add(signature)
                        synthetic_kinds[str(kind)]=synthetic_kinds.get(str(kind),0)+1
                        optimizer.zero_grad();logits=model(features)[0]
                        losses=nn.functional.cross_entropy(logits[mask],targets[mask],reduction='none')
                        weights=torch.where(targets[mask]==2,1.,3.)
                        loss=(losses*weights).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                if epoch%10 and epoch!=args.epochs:continue
                model.eval();options=[]
                for threshold in [t for t in (.5,.6,.7,.75,.85,.9,.95,.98) if t>=args.minimum_confidence]:
                    rows=score(dev,model,threshold);regressions=[r['id'] for r in rows if not safe_against(base_by_id[r['id']],r)]
                    errors=sum(r['note_name_edit_errors'] for r in rows);changes=sum(r['changed_pitches'] for r in rows)
                    rank=(len(regressions),errors,changes,-threshold)
                    options.append((rank,threshold,rows))
                rank,threshold,rows=min(options,key=lambda x:x[0]);history.append({'epoch':epoch,'dev_errors':rank[1],'dev_regressions':rank[0],'changed':rank[2],'threshold':threshold})
                if best is None or rank<best['rank']:
                    best={'rank':rank,'epoch':epoch,'threshold':threshold,'metrics':rows}
                    path=args.output/(name+'.pt');torch.save({'state_dict':model.state_dict(),'feature_version':FEATURE_VERSION,'threshold':threshold,
                        'seed':seed,'epoch':epoch,'training_families':[x.family for x in train],'corruption':corruption},path)
                if epoch%40==0:print(json.dumps({'candidate':name,**history[-1]}),flush=True)
            record={'candidate':name,**best,'history':history,'unique_synthetic_melodies':len(synthetic_hashes),'synthetic_types':synthetic_kinds};runs.append(record)
            if selected is None or best['rank']<selected['rank']:
                selected={**best,'candidate':name,'path':str(args.output/(name+'.pt'))}
            (args.output/'progress.json').write_text(json.dumps(runs,indent=2)+'\n')
    payload=torch.load(selected['path'],weights_only=True);model=MelodyCleanup();model.load_state_dict(payload['state_dict']);model.eval();threshold=selected['threshold']
    after=score(examples,model,threshold);regressions=[r['id'] for r in after if not safe_against(base_by_id[r['id']],r)]
    # Only now load and evaluate the held-out melody and external regression corpus.
    from app.models import PitchFrame
    folder=args.data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';audio,sr=sf.read(folder/'normalized.wav',dtype='float32');frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())];strong,possible=m._articulation_cues(audio,sr);detected=m.decode_frames(frames,m.attack_times(audio,sr),len(audio)/sr,strong,possible)
    from types import SimpleNamespace
    record=SimpleNamespace(audio=audio,sample_rate=sr,frames=frames);notes,_=replay(record,detected);cleaned=cleanup_notes(notes,measure_sequence(notes,frames),model,threshold);guide=json.loads((args.data_root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes'];expected=[g['pitch'] for g in guide]
    test={'baseline_errors':edit_distance(expected,[n.pitch for n in notes]),'candidate_errors':edit_distance(expected,[n.pitch for n in cleaned]),'baseline_count':len(notes),'candidate_count':len(cleaned),'changed_notes':sum(a.pitch!=b.pitch for a,b in zip(notes,cleaned)),'notes':[n.model_dump() for n in cleaned]}
    # A second take of a training-family melody is a regression, not a holdout.
    extra=args.data_root/'local-tests/cloud-recording-reviews/98901ae4-0fe3-49a6-8454-530955af1443'
    a,sr=sf.read(extra/'normalized.wav',dtype='float32')
    fr=[PitchFrame(**f) for f in json.loads((extra/'pitch-frames.json').read_text())]
    strong,possible=m._articulation_cues(a,sr)
    detected=m.decode_frames(fr,m.attack_times(a,sr),len(a)/sr,strong,possible)
    r=SimpleNamespace(audio=a,sample_rate=sr,frames=fr)
    before_notes,_=replay(r,detected)
    after_notes=cleanup_notes(before_notes,measure_sequence(before_notes,fr),model,threshold)
    expected=[p+1 for p in json.loads((extra/'intended-notes.json').read_text())['pitches']]
    extra_regression={'family':'gee','baseline_errors':edit_distance(expected,[n.pitch for n in before_notes]),
                      'candidate_errors':edit_distance(expected,[n.pitch for n in after_notes])}
    repeated_indices=[i for i in range(1,len(guide)) if guide[i]['pitch']==guide[i-1]['pitch']]
    test['lost_correct_repeated_pairs']=[i for i in repeated_indices
        if all(notes[j].pitch%12==guide[j]['pitch']%12 for j in (i-1,i))
        and not all(cleaned[j].pitch%12==guide[j]['pitch']%12 for j in (i-1,i))]
    synthetic=controls(model,threshold);external=[]
    for r in read_external(manifest,args.data_root):
        strong,possible=m._articulation_cues(r.audio,r.sample_rate);detected=m.decode_frames(r.frames,m.attack_times(r.audio,r.sample_rate),len(r.audio)/r.sample_rate,strong,possible);notes,_=replay(r,detected);cleaned=cleanup_notes(notes,measure_sequence(notes,r.frames),model,threshold)
        before=result_metrics(r,notes);result=result_metrics(r,cleaned);external.append({'id':r.identifier,'baseline':before,'candidate':result,'regressed':not safe_against(before,result)})
    dev_improved=sum(r['note_name_edit_errors'] for r in selected['metrics'])<sum(r['note_name_edit_errors'] for r in base_dev)
    eligible=bool(dev_improved and not test['lost_correct_repeated_pairs'] and not regressions and test['candidate_errors']<test['baseline_errors'] and not any(r['changed'] for r in synthetic) and not any(r['regressed'] for r in external) and extra_regression['candidate_errors']<=extra_regression['baseline_errors'])
    report={'schema_version':'melody-cleanup-experiment/2','epochs':args.epochs,'synthetic_steps_per_epoch':args.synthetic_steps,'minimum_confidence':args.minimum_confidence,'counts':counts,'runs':runs,'selected_by_development_only':selected,'baseline':baseline,'candidate':after,'personal_regressions':regressions,'held_out_melody':test,'extra_family_regression':extra_regression,'synthetic_controls':synthetic,'external_regressions':external,'development_improved':dev_improved,'promotion_eligible':eligible,'baseline_assets_sha256':{p.name:digest(p) for p in hum_neural.ASSETS.glob('hum-*')},'baseline_source_sha256':{name:digest(Path(__file__).with_name(name)) for name in ['hum_melody.py','hum_neural.py','hum_fallback.py']},'limitations':['One personal singer, four gradient-training melody families.','All source recordings were inspected in prior development. This is not a pristine holdout.','Augmented observations are not independent recordings.','The correction model cannot establish a missing intended note with certainty.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copy2(Path(__file__),args.output/'trainer-source.py');shutil.copy2(Path(__file__).with_name('hum_cleanup.py'),args.output/'model-source.py')
    if args.synthetic_steps:shutil.copy2(Path(__file__).with_name('hum_cleanup_synthetic.py'),args.output/'synthetic-source.py')
    print(json.dumps({'complete':True,'development_improved':dev_improved,'held_out':{k:v for k,v in test.items() if k!='notes'},'promotion_eligible':eligible,'personal_regressions':regressions,'changed_controls':sum(bool(x['changed']) for x in synthetic),'external_regressions':sum(x['regressed'] for x in external)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=160);p.add_argument('--synthetic-steps',type=int,default=0);p.add_argument('--minimum-confidence',type=float,default=.75);args=p.parse_args()
    if args.epochs<1 or args.synthetic_steps<0:p.error('epochs must be positive and synthetic steps nonnegative')
    if not .5<=args.minimum_confidence<=.98:p.error('minimum confidence must be between .5 and .98')
    run(args)


if __name__=='__main__':main()
