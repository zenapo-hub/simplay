"""Real-vocal residual training; production pitch extractor and decoder stay frozen."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import librosa
import numpy as np
import torch
from torch import nn
from app import hum_melody as m,hum_neural as neural
from app.hum_refiner import inputs,probabilities,apply,consensus_targets,attack_targets,Refiner,SCHEMA,INFERENCE_POLICY
from app.hum_cleanup import MelodyCleanup
from app.hum_training_audit import replay
from app.hum_training import read_recordings,digest
from app.models import DetectedNote,PitchFrame


def split_for(singer):
    # Fixed, singer-disjoint split; repeated tracks from a singer stay together.
    n=int(singer[1:])
    if n in {1,18,23}:return 'regression'
    return 'dev' if n in {4,8,12,16,20} else ('test' if n in {5,9,13,17,21,24,29} else 'train')


def references(root,identifier,annotator):
    values=np.loadtxt(root/'Annotations/Notes'/f'{identifier}_notes{annotator}.csv',delimiter=',',ndmin=2)
    return [{'pitch':int(round(librosa.hz_to_midi(hz))),'start':float(start),'end':float(start+duration)} for start,hz,duration in values if duration>0 and hz>0]


def extract_cached(job):
    folder,cache,row=job;torch.set_num_threads(2)
    identifier='vocadito_'+row['track_id'];audio_file=folder/'Audio'/f'{identifier}.wav'
    cache_file=cache/f'{identifier}.json';sha=digest(audio_file)
    if cache_file.exists():return identifier
    audio,sr=librosa.load(audio_file,sr=16000,mono=True,duration=8.)
    detected,frames=m.extract_melody(audio,sr)
    notes,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),detected)
    payload={'crop_seconds':8.,'audio_sha256':sha,'model_version':m.MODEL_VERSION,'frames':[f.model_dump() for f in frames],'notes':[n.model_dump() for n in notes]}
    temp=cache_file.with_suffix('.tmp');temp.write_text(json.dumps(payload));temp.replace(cache_file)
    return identifier


def prepare(root,out,workers=2):
    folder=root/'benchmarks/vocadito/source';cache=out/'prepared';cache.mkdir(exist_ok=True);records=[];entries=[]
    metadata=list(csv.DictReader((folder/'vocadito_metadata.csv').open()))
    if workers>1:
        try:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                for identifier in pool.map(extract_cached,[(folder,cache,row) for row in metadata]):print(json.dumps({'extracted':identifier}),flush=True)
        except BrokenProcessPool:
            print(json.dumps({'status':'recovering_extraction_serially','reason':'worker_terminated','completed_cache_retained':True}),flush=True)
            for row in metadata:extract_cached((folder,cache,row))
    else:
        for row in metadata:extract_cached((folder,cache,row))
    for row in metadata:
        identifier='vocadito_'+row['track_id'];audio_file=folder/'Audio'/f'{identifier}.wav'
        cache_file=cache/f'{identifier}.json';sha=digest(audio_file)
        first=references(folder,identifier,'A1');second=references(folder,identifier,'A2')
        audio,sr=librosa.load(audio_file,sr=16000,mono=True,duration=8.)
        first=[{**n,'end':min(n['end'],len(audio)/sr)} for n in first if n['start']<len(audio)/sr-.06]
        second=[{**n,'end':min(n['end'],len(audio)/sr)} for n in second if n['start']<len(audio)/sr-.06]
        # Fixed first eight seconds of every excerpt, chosen without inspecting labels.
        if cache_file.exists():
            payload=json.loads(cache_file.read_text())
            if payload['audio_sha256']!=sha or payload['model_version']!=m.MODEL_VERSION or payload.get('crop_seconds')!=8.:raise ValueError('Extraction cache changed')
            frames=[PitchFrame(**x) for x in payload['frames']];notes=[DetectedNote(**x) for x in payload['notes']]
        else:
            detected,frames=m.extract_melody(audio,sr)
            notes,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),detected)
            payload={'crop_seconds':8.,'audio_sha256':sha,'model_version':m.MODEL_VERSION,'frames':[f.model_dump() for f in frames],'notes':[n.model_dump() for n in notes]}
            temp=cache_file.with_suffix('.tmp');temp.write_text(json.dumps(payload));temp.replace(cache_file)
        features=inputs(audio,sr,notes,frames);target,mask=consensus_targets(notes,first,second,features['evidence']['bases']);a,valid=attack_targets(first,second,features['acoustic'].shape[-1])
        entry={'id':identifier,'singer':row['singer_id'],'split':split_for(row['singer_id']),'audio_sha256':sha,
               'A1_sha256':digest(folder/'Annotations/Notes'/f'{identifier}_notesA1.csv'),'A2_sha256':digest(folder/'Annotations/Notes'/f'{identifier}_notesA2.csv'),'pitch_targets':int(mask.sum()),'pitch_corrections':int(((target!=2)&mask).sum()),'onset_masked_frames':int((~valid).sum())}
        entries.append(entry);records.append(SimpleNamespace(identifier=identifier,split=entry['split'],audio=audio,sr=sr,frames=frames,notes=notes,features=features,target=torch.tensor(target),mask=torch.tensor(mask),attack=torch.tensor(a),attack_valid=torch.tensor(valid),references=[first,second]))
        print(json.dumps({'prepared':identifier,**entry}),flush=True)
    for key in ['audio_sha256','singer']:
        seen={}
        for e in entries:
            if e[key] in seen and seen[e[key]]!=e['split']:raise ValueError(key+' leaked across splits')
            seen[e[key]]=e['split']
    (out/'manifest.json').write_text(json.dumps({'records':entries,'license':'CC-BY-4.0','source':'https://zenodo.org/records/5578807','crop_seconds':8.,'baseline_version':m.MODEL_VERSION,'baseline_source':{p:digest(Path(__file__).with_name(p)) for p in ['hum_melody.py','hum_neural.py','hum_refiner.py']},'baseline_assets':{p.name:digest(p) for p in neural.ASSETS.glob('hum-*')},'limitations':['Vocadito is singing, not a humming-only corpus.','Both musician annotations scored; only consensus targets supervise.','Singer splits do not establish independently verified song-family splits.','Some public clips appeared in prior evaluations; these are not pristine project holdouts.']},indent=2)+'\n')
    return records


def measures(ref,notes):
    from app.humtrans_metrics import NoteEvent,_one_to_one_matches
    from app.hum_training import edit_distance
    expected=[NoteEvent(n['pitch'],n['start'],n['end']) for n in ref];actual=[NoteEvent(n.pitch,n.start_seconds,n.end_seconds) for n in notes]
    pairs=_one_to_one_matches(expected,actual,lambda a,b:abs(a.start-b.start)<=.08);mapping=dict(pairs)
    repeats=[i for i in range(1,len(ref)) if ref[i]['pitch']==ref[i-1]['pitch']]
    return {'errors':edit_distance([n['pitch'] for n in ref],[n.pitch for n in notes]),'onset_f1':2*len(pairs)/max(1,len(expected)+len(actual)),
            'repeats':len(repeats),'recovered':sum(i in mapping and ref[i]['pitch']%12==notes[mapping[i]].pitch%12 for i in repeats),'count':len(notes)}


def evaluate(records,pitch=None,attack=None,settings=None,outputs=None):
    rows=[]
    for r in records:
        notes=r.notes
        if pitch is not None:
            p,a=outputs[r.identifier] if outputs is not None else probabilities(r.features,pitch,attack);notes=apply(notes,r.features['evidence'],p,a,r.audio,r.sr,**settings)
        scores=[measures(ref,notes) for ref in r.references]
        rows.append({'id':r.identifier,'errors':float(np.mean([s['errors'] for s in scores])),'onset_f1':float(np.mean([s['onset_f1'] for s in scores])),
                     'repeats':sum(s['repeats'] for s in scores),'recovered':sum(s['recovered'] for s in scores),'count':len(notes)})
    return rows


def total(rows):
    return sum(r['errors'] for r in rows),sum(r['onset_f1'] for r in rows)/max(1,len(rows))


def run(args):
    torch.set_num_threads(2);torch.manual_seed(2801);rng=np.random.default_rng(2801)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise ValueError('Completed experiment exists; use a new output')
    records=prepare(args.data_root,out,args.workers)
    # Lazy backbone initialization during a cache miss must not alter head initialization.
    torch.manual_seed(2801)
    train=[r for r in records if r.split=='train'];dev=[r for r in records if r.split=='dev'];test=[r for r in records if r.split=='test']
    pitch=MelodyCleanup();attack=neural.AttackModel();attack.load_state_dict(neural.load_models()[0].state_dict())
    optimizer=torch.optim.AdamW([*pitch.parameters(),*attack.parameters()],lr=.0003)
    baseline_dev=evaluate(dev);base_score=total(baseline_dev);best=(float('inf'),float('inf'));history=[]
    for epoch in range(1,args.epochs+1):
        pitch.train();attack.train();losses=[]
        for i in rng.permutation(len(train)):
            r=train[i];optimizer.zero_grad();logits=attack(r.features['acoustic'])[0]
            loss=nn.functional.binary_cross_entropy_with_logits(logits[r.attack_valid],r.attack[r.attack_valid],pos_weight=torch.tensor(8.))
            if r.mask.any():loss=loss+nn.functional.cross_entropy(pitch(r.features['pitch'])[0][r.mask],r.target[r.mask],weight=torch.tensor([1.,1.,.6,1.,1.]))
            loss.backward();nn.utils.clip_grad_norm_([*pitch.parameters(),*attack.parameters()],1.);optimizer.step();losses.append(float(loss.detach()))
        pitch.eval();attack.eval();choices=[]
        outputs={r.identifier:probabilities(r.features,pitch,attack) for r in dev}
        for pt in (.85,.95,1.1):
            for at in (.7,.9,1.1):
                settings={'pitch_threshold':pt,'attack_threshold':at};rows=evaluate(dev,pitch,attack,settings,outputs);score=total(rows)
                choices.append(((score[0],-score[1]),settings,rows))
        score,settings,rows=min(choices,key=lambda x:x[0]);history.append({'epoch':epoch,'loss':float(np.mean(losses)),'development':rows,'settings':settings})
        print(json.dumps({'epoch':epoch,'loss':history[-1]['loss'],'development_errors':score[0],'development_onset_f1':-score[1],'baseline_errors':base_score[0],'settings':settings}),flush=True)
        if score<best:
            best=score;temp=out/'candidate.tmp';torch.save({'schema':SCHEMA,'inference_policy':INFERENCE_POLICY,'pitch':pitch.state_dict(),'attack':attack.state_dict(),'settings':settings,'epoch':epoch,'data_manifest_sha256':digest(out/'manifest.json'),'training_ids':[r.identifier for r in train],'inference_inputs':['audio','frames','automatic_notes'],'annotation_policy':'A1/A2 consensus only; disagreement masked','source_license':'CC-BY-4.0'},temp);temp.replace(out/'candidate.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    refiner=Refiner(out/'candidate.pt');settings=refiner.payload['settings']
    before=evaluate(test);after=evaluate(test,refiner.pitch,refiner.attack,settings)
    public_regression=[r for r in records if r.split=='regression']
    public_before=evaluate(public_regression);public_after=evaluate(public_regression,refiner.pitch,refiner.attack,settings)
    personal=[]
    manifest=json.loads((args.data_root/'local-tests/automated-training/expanded-manifest.json').read_text())
    for r in read_recordings(manifest,args.data_root):
        strong,possible=m._articulation_cues(r.audio,r.sample_rate)
        raw=m.decode_frames(r.frames,m.attack_times(r.audio,r.sample_rate),len(r.audio)/r.sample_rate,strong,possible)
        notes,_=replay(r,raw);candidate=refiner.refine(r.audio,r.sample_rate,r.frames,notes)
        personal.append({'id':r.identifier,'before':measures(r.reference,notes),'after':measures(r.reference,candidate)})
    # Untimed latest reference cannot supervise timing; retain ordered-pitch regression.
    folder=args.data_root/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e'
    audio,sr=librosa.load(folder/'normalized.wav',sr=16000);frames=[PitchFrame(**f) for f in json.loads((folder/'pitch-frames.json').read_text())]
    strong,possible=m._articulation_cues(audio,sr);raw=m.decode_frames(frames,m.attack_times(audio,sr),len(audio)/sr,strong,possible);notes,_=replay(SimpleNamespace(audio=audio,sample_rate=sr,frames=frames),raw)
    guide=json.loads((args.data_root/'local-tests/original-melody/b-c-four-lines-notes.json').read_text())['notes']
    from app.hum_training import edit_distance
    c=refiner.refine(audio,sr,frames,notes);untimed={'before_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in notes]),'after_errors':edit_distance([n['pitch'] for n in guide],[n.pitch for n in c]),'before_count':len(notes),'after_count':len(c)}
    regressions=[b['id'] for a,b in zip(before+public_before,after+public_after) if b['errors']>a['errors'] or b['recovered']<a['recovered'] or b['onset_f1']+1e-9<a['onset_f1']]
    regressions +=[r['id'] for r in personal if r['after']['errors']>r['before']['errors'] or r['after']['recovered']<r['before']['recovered'] or r['after']['onset_f1']+1e-9<r['before']['onset_f1']]
    if untimed['after_errors']>untimed['before_errors']:regressions.append('personal-bc52')
    eligible=best[0]<base_score[0] and total(after)[0]<total(before)[0] and not regressions
    report={'schema':SCHEMA,'counts':{s:sum(r.split==s for r in records) for s in ['train','dev','test','regression']},'selected_epoch':refiner.payload['epoch'],'settings':settings,'public_regression_before':public_before,'public_regression_after':public_after,'test_before':before,'test_after':after,'personal':personal,'personal_bc52':untimed,'regressions':regressions,'promotion_eligible':eligible,'requires_sustained_and_chromatic_controls_before_release':True,'app_changed':False,'checkpoint_sha256':digest(out/'candidate.pt'),'limitations':['Vocadito is real singing, not closed-mouth humming.','Small corpus; singer-held-out does not prove song-family holdout.','Prior project exposure limits independent evaluation.','No model is installed by this trainer, even if its initial gates pass.']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for name in ['hum_refiner.py','hum_refiner_training.py']:shutil.copy2(Path(__file__).with_name(name),out/name)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--workers',type=int,default=2);run(p.parse_args())
