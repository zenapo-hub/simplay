"""One-command real-vocal training, head selection and release-gate evaluation.

Completed stages are reused after frozen-data checks. This command never
installs a model or changes the web app, including when all initial gates pass.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from app import hum_melody,hum_neural
from app.hum_training import digest
from app.hum_refiner import INFERENCE_POLICY
from app.hum_refiner_training import run as train_joint,split_for
from app.hum_refiner_pitch_training import run as train_pitch
from app.hum_refiner_validation import run as validate


def assert_frozen_data(root,run):
    manifest=json.loads((run/'manifest.json').read_text());source=root/'benchmarks/vocadito/source'
    if manifest['baseline_version']!=hum_melody.MODEL_VERSION:raise ValueError('Baseline changed; use a fresh work folder')
    for name in ['hum_melody.py','hum_neural.py']:
        if digest(Path(__file__).with_name(name))!=manifest['baseline_source'][name]:raise ValueError('Backbone source changed; use a fresh work folder')
    metadata={f"vocadito_{r['track_id']}":r for r in csv.DictReader((source/'vocadito_metadata.csv').open())}
    if set(metadata)!={r['id'] for r in manifest['records']}:raise ValueError('Dataset membership changed; use a fresh work folder')
    for row in manifest['records']:
        if row['singer']!=metadata[row['id']]['singer_id'] or row['split']!=split_for(row['singer']):raise ValueError('Dataset identity or split changed')
        for file,key in [(source/'Audio'/f"{row['id']}.wav",'audio_sha256'),*[(source/'Annotations/Notes'/f"{row['id']}_notes{a}.csv",a+'_sha256') for a in ['A1','A2']]]:
            if digest(file)!=row[key]:raise ValueError('Dataset bytes changed; use a fresh work folder')
    for name,sha in manifest['baseline_assets'].items():
        if digest(hum_neural.ASSETS/name)!=sha:raise ValueError('Baseline assets changed')
    return manifest


def run(args):
    work=args.work;work.mkdir(parents=True,exist_ok=True)
    config={'joint_epochs':args.epochs,'pitch_epochs':args.pitch_epochs,'policy':INFERENCE_POLICY}
    config_path=work/'cycle-config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Cycle settings changed; use a fresh work folder')
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    joint=work/'run-1'
    if not (joint/'report.json').exists():train_joint(SimpleNamespace(data_root=args.data_root,output=joint,epochs=args.epochs,workers=args.workers))
    manifest=assert_frozen_data(args.data_root,joint)
    pitch=work/'pitch-stage'
    if not (pitch/'report.json').exists():train_pitch(SimpleNamespace(data_root=args.data_root,run=joint,output=pitch,epochs=args.pitch_epochs))
    pitch_check=work/'pitch-validated'
    if not (pitch_check/'report.json').exists():validate(SimpleNamespace(data_root=args.data_root,run=joint,checkpoint=pitch/'candidate.pt',output=pitch_check,initial_only=True))
    assessed=json.loads((pitch_check/'report.json').read_text())
    # An otherwise successful pitch fit is excluded when actual recordings regress.
    use_pitch=not assessed['initial_regressions'] and assessed['groups']['dev']['errors_after']<assessed['groups']['dev']['errors_before']
    if use_pitch:
        selected=pitch/'candidate.pt';final=work/'pitch-final';kind='pitch_and_attacks'
    else:
        selected=work/'attack-only.pt';final=work/'attack-validated';kind='attacks_only'
        if not selected.exists():
            payload=torch.load(joint/'candidate.pt',map_location='cpu',weights_only=True)
            payload.update(inference_policy=INFERENCE_POLICY,parent_checkpoint_sha256=digest(joint/'candidate.pt'),pitch_stage_enabled=False,pitch_stage_status='independent_pitch_candidate_failed_regression')
            payload['settings']['pitch_threshold']=1.1;torch.save(payload,selected)
    if not (final/'report.json').exists():validate(SimpleNamespace(data_root=args.data_root,run=joint,checkpoint=selected,output=final,initial_only=False))
    report=json.loads((final/'report.json').read_text())
    if digest(final/'candidate.pt')!=report['checkpoint_sha256']:raise ValueError('Final checkpoint changed')
    final_bundle=torch.load(final/'candidate.pt',map_location='cpu',weights_only=True)
    if final_bundle['inference_source_sha256']!=digest(Path(__file__).with_name('hum_refiner.py')):raise ValueError('Acoustic policy source changed; re-evaluation is required')
    if report['policy']!=INFERENCE_POLICY:raise ValueError('Inference policy changed')
    failures=list(report['initial_regressions'])+report.get('continuation',{}).get('regressions',[])
    summary={'status':'candidate_qualified_for_review' if report['promotion_eligible'] else 'candidate_rejected','selected_stage':kind,'trained_records':sum(r['split']=='train' for r in manifest['records']),
             'pitch_stage_regressions':assessed['initial_regressions'],'final_regressions':failures,'final_report':str(final/'report.json'),
             'checkpoint':str(final/'candidate.pt'),'checkpoint_sha256':report['checkpoint_sha256'],'app_changed':False,
             'limitations':['Singing data, not a broad closed-mouth-humming corpus.','No automatic deployment.','First-window tests informed policy corrections; continuation windows are additional regions, not new recordings.']}
    temporary=work/'cycle-report.tmp';temporary.write_text(json.dumps(summary,indent=2)+'\n');temporary.replace(work/'cycle-report.json')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--pitch-epochs',type=int,default=160);p.add_argument('--workers',type=int,default=2);run(p.parse_args())
