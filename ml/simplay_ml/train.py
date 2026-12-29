"""Audited, repeatable raw-audio model training and acceptance cycle."""
from dataclasses import asdict
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
from .data import prepare_features,digest,load_manifest
from .model import AudioMelodyModel,Features,decode,save_bundle,Predictor
from .metrics import note_metrics,aggregate


def batch(items,indices):
    arrays=[np.load(items[i]['cache']) for i in indices];lengths=[len(x['features']) for x in arrays];width=max(lengths)
    x=np.zeros((len(arrays),width,Features().mels),dtype=np.float32);pitch=np.full((len(arrays),width),-100,dtype=np.int64);onset=np.zeros((len(arrays),width),dtype=np.float32);mask=np.zeros((len(arrays),width),dtype=bool)
    for i,a in enumerate(arrays):
        n=lengths[i];x[i,:n]=a['features'];pitch[i,:n]=a['pitch'];onset[i,:n]=a['onset'];mask[i,:n]=a['valid']
    return tuple(torch.from_numpy(a) for a in [x,pitch,onset,mask,np.array(lengths)])


def predictions(model,items):
    result=[];model.eval()
    with torch.inference_mode():
        for item in items:
            a=np.load(item['cache']);p,o=model(torch.from_numpy(a['features'])[None])
            result.append((item,p[0],o[0],a))
    return result


def score_predictions(predictions,decoder):
    rows=[]
    for item,pitch,onset,a in predictions:
        notes=decode(pitch,onset,float(a['duration']),**decoder)
        row={'id':item['id'],'source':item['source'],'singer':item['singer'],'melody':item['melody'],
             'reference_quality':item['reference_quality'],'control':item.get('control'),**note_metrics(item['reference'],notes),'notes':notes}
        voiced=a['pitch']>0
        if voiced.any() and item['split']!='diagnostic':row['voiced_frame_accuracy']=float(np.mean(pitch.argmax(-1).numpy()[voiced]==a['pitch'][voiced]))
        if item.get('incumbent_notes') is not None:row['incumbent_errors']=note_metrics(item['reference'],item['incumbent_notes'])['pitch_class_edit_errors']
        rows.append(row)
    return rows


def acceptance(test,diagnostic,limits):
    synthetic=aggregate(test);failures=[]
    for key in ['ordered_note_accuracy','exact_note_accuracy','onset_f1','voiced_frame_accuracy','repeated_recall']:
        if synthetic[key]<limits.get(key,.85):failures.append('test_'+key+'_below_threshold')
    for row in test:
        if row.get('control')=='sustain' and row['predicted_notes']!=1:failures.append('sustained_note_fragmented')
        if row.get('control')=='chromatic' and row['pitch_class_edit_errors']:failures.append('chromatic_control_changed')
    real=[r for r in test if r['source']!='synthetic-phonation' and r['reference_quality']=='verified']
    if len({r['singer'] for r in real})<limits['minimum_real_singers']:failures.append('insufficient_verified_real_singers')
    if len({r['melody'] for r in real})<limits['minimum_real_melodies']:failures.append('insufficient_verified_real_melodies')
    if real and min(aggregate(real)['ordered_note_accuracy'],aggregate(real)['exact_note_accuracy'])<limits['ordered_note_accuracy']:failures.append('real_note_accuracy_below_threshold')
    if any(r.get('incumbent_errors',float('inf'))<r['pitch_class_edit_errors'] for r in diagnostic):failures.append('recording_regression_vs_incumbent')
    return {'accepted':not failures,'failures':sorted(set(failures)),'test_summary':synthetic,'verified_real_singers':len({r['singer'] for r in real}),'verified_real_melodies':len({r['melody'] for r in real})}


def fingerprint(manifest,config):
    source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    return hashlib.sha256(json.dumps({'manifest':digest(manifest),'config':config,'source':source},sort_keys=True).encode()).hexdigest()


def resolve_registry(registry):
    registry=Path(registry);pointer=registry/'champion.json'
    if not pointer.exists():raise ValueError('No accepted standalone model. Use an explicit candidate checkpoint for research.')
    info=json.loads(pointer.read_text());path=registry/info['checkpoint']
    if digest(path)!=info['checkpoint_sha256']:raise ValueError('Champion checkpoint fingerprint changed')
    report=json.loads((registry/info['report']).read_text())
    if Predictor(path).provenance.get('research_only'):raise ValueError('Research weights cannot serve as champion')
    if not report['acceptance']['accepted']:raise ValueError('Registry model did not pass acceptance')
    return path


def cycle(manifest,registry,config,force=False):
    registry=Path(registry);registry.mkdir(parents=True,exist_ok=True)
    with (registry/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _cycle(manifest,registry,config,force)


def _cycle(manifest,registry,config,force=False):
    manifest=Path(manifest).resolve();registry=Path(registry).resolve();registry.mkdir(parents=True,exist_ok=True)
    payload,_=load_manifest(manifest)
    if config.get('initial_checkpoint') and digest(config['initial_checkpoint'])!=config['initial_checkpoint_sha256']:raise ValueError('Initial checkpoint hash changed')
    key=fingerprint(manifest,config);completed=registry/'completed'/f'{key}.json'
    # Re-audit files before deciding to skip: a stale manifest cannot hide changed audio.
    items,audit=prepare_features(manifest,registry/'features')
    if completed.exists() and not force:return {'status':'unchanged','report':json.loads(completed.read_text())['report']}
    run=registry/'runs'/(key[:16]+('-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') if force else ''));run.mkdir(parents=True,exist_ok=True)
    shutil.copy2(manifest,run/'manifest.json');(run/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(run/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    torch.set_num_threads(config.get('threads',2));torch.manual_seed(config['seed']);rng=np.random.default_rng(config['seed'])
    model=AudioMelodyModel(hidden=config['hidden'])
    if config.get('initial_checkpoint'):
        initial=Predictor(config['initial_checkpoint'])
        if initial.provenance.get('research_only') and not payload.get('research_only'):raise ValueError('Research weights cannot initialize a deployable run')
        model.load_state_dict(initial.model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=.01)
    train=[i for i,x in enumerate(items) if x['split']=='train'];dev=[x for x in items if x['split']=='dev'];history=[];best=-1.;stale=0
    if not train or not dev:raise ValueError('Both training and development data are required')
    provenance={'data_manifest_sha256':audit['manifest_sha256'],'config':config,'training_ids':[items[i]['id'] for i in train],'training_rights':sorted({items[i]['rights'] for i in train}),'research_only':bool(payload.get('research_only')),'initial_checkpoint_sha256':config.get('initial_checkpoint_sha256'),'label_source':'paired audio and explicit note annotations','inference_inputs':['audio','checkpoint']}
    first_epoch=1
    latest=run/'latest.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];stale=state['stale'];first_epoch=state['epoch']+1
        torch.set_rng_state(state['torch_rng']);rng.bit_generator.state=state['numpy_rng']
        print(json.dumps({'status':'resumed','epoch':state['epoch'],'run':str(run)}),flush=True)
    for epoch in range(first_epoch,config['epochs']+1):
        if stale>=config['patience']:break
        model.train();order=rng.permutation(train);losses=[]
        for start in range(0,len(order),config['batch_size']):
            x,y,o,valid,lengths=batch(items,order[start:start+config['batch_size']]);x=x+torch.randn_like(x)*.025
            optimizer.zero_grad();pitch,onset=model(x,lengths)
            weights=torch.ones(Features().classes);weights[0]=.4
            pitch_loss=nn.functional.cross_entropy(pitch.transpose(1,2),y,ignore_index=-100,weight=weights)
            onset_loss=nn.functional.binary_cross_entropy_with_logits(onset[valid],o[valid],pos_weight=torch.tensor(6.))
            loss=pitch_loss+onset_loss;loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        outputs=predictions(model,dev);options=[]
        for onset_threshold in (.3,.5,.7):
            decoder={'onset_threshold':onset_threshold,'pitch_threshold':.3};rows=score_predictions(outputs,decoder);summary=aggregate(rows)
            selection=.5*summary['voiced_frame_accuracy']+.5*summary['ordered_note_accuracy']
            options.append((selection,summary['onset_f1'],decoder,summary))
        selection,onset_score,decoder,summary=max(options,key=lambda x:(x[0],x[1]))
        row={'epoch':epoch,'loss':float(np.mean(losses)),'development':summary,'decoder':decoder};history.append(row)
        print(json.dumps(row),flush=True)
        if selection>best+1e-6:
            best=selection;stale=0;save_bundle(run/'candidate.pt',model,decoder,{**provenance,'epoch':epoch})
        else:stale+=1
        (run/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        temporary=run/'latest.pt.tmp'
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'history':history,
                    'best':best,'stale':stale,'epoch':epoch,'torch_rng':torch.get_rng_state(),
                    'numpy_rng':rng.bit_generator.state},temporary)
        os.replace(temporary,latest)
        if stale>=config['patience']:break
    predictor=Predictor(run/'candidate.pt')
    test=score_predictions(predictions(predictor.model,[x for x in items if x['split']=='test']),predictor.decoder)
    diagnostic=score_predictions(predictions(predictor.model,[x for x in items if x['split']=='diagnostic']),predictor.decoder)
    gate=acceptance(test,diagnostic,config['acceptance']);report={'schema':'simplay-standalone-cycle/1','status':'complete','fingerprint':key,'audit':audit,'history':history,'checkpoint':str(run/'candidate.pt'),'checkpoint_sha256':digest(run/'candidate.pt'),'acceptance':gate,'test':test,'diagnostic':diagnostic,'limitations':['Synthetic voices are not additional human singers.','Assisted or untimed user references are diagnostic and cannot satisfy release validation.','The model is a prototype until real-singer acceptance passes.']}
    if payload.get('research_only'):
        gate['accepted']=False;gate['failures'].append('research_dataset_not_deployable')
    # An incumbent must also pass on the same frozen evaluation before replacement.
    if gate['accepted'] and (registry/'champion.json').exists():
        incumbent=Predictor(resolve_registry(registry));old=score_predictions(predictions(incumbent.model,[x for x in items if x['split']=='test']),incumbent.decoder)
        if any(a['exact_pitch_edit_errors']>b['exact_pitch_edit_errors'] or a['pitch_class_edit_errors']>b['pitch_class_edit_errors'] or a.get('onset_f1',0)<b.get('onset_f1',0) for a,b in zip(test,old)):
            gate['accepted']=False;gate['failures'].append('candidate_regresses_incumbent')
    (run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    snapshot=run/'source';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,snapshot/p.name)
    if gate['accepted']:
        pointer={'checkpoint':str((run/'candidate.pt').relative_to(registry)),'checkpoint_sha256':report['checkpoint_sha256'],'report':str((run/'report.json').relative_to(registry))}
        temp=registry/'champion.json.tmp';temp.write_text(json.dumps(pointer,indent=2)+'\n');os.replace(temp,registry/'champion.json')
    completed.parent.mkdir(exist_ok=True);completed.write_text(json.dumps({'report':str(run/'report.json')})+'\n')
    return {'status':'complete','report':str(run/'report.json'),'checkpoint':str(run/'candidate.pt'),'acceptance':gate}
