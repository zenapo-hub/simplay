"""Automatic bootstrap and import of existing authorized diagnostic pairs."""
import json
from pathlib import Path
import shutil
from .data import digest
from .generate import generate_dataset


def add_personal_diagnostics(manifest,project_data):
    manifest=Path(manifest);root=manifest.parent;project_data=Path(project_data)
    payload=json.loads(manifest.read_text());original=project_data/'local-tests/automated-training/expanded-manifest.json'
    if not original.exists():return manifest
    previous=project_data/'local-tests/automated-cleanup/run-1/baseline.json'
    baselines={r['id']:r['notes'] for r in json.loads(previous.read_text())} if previous.exists() else {}
    known={e['id'] for e in payload['records']}
    for entry in json.loads(original.read_text())['records']:
        identifier='personal-'+entry['id']
        if identifier in known:continue
        source=project_data/entry['recording']
        if digest(source/'normalized.wav')!=entry['audio_sha256'] or digest(project_data/entry['labels'])!=entry['labels_sha256']:
            raise ValueError('Personal diagnostic source changed: '+entry['id'])
        folder=root/identifier;folder.mkdir(exist_ok=True)
        shutil.copy2(source/'normalized.wav',folder/'audio.wav')
        labels=json.loads((project_data/entry['labels']).read_text());trusted=[n for n in labels if n.get('training_valid',True)]
        (folder/'notes.json').write_text(json.dumps(trusted,indent=2)+'\n')
        baseline=baselines.get(entry['id'])
        baseline=None if baseline is None else [{'pitch':n['pitch'],'start':n['start_seconds'],'end':n['end_seconds']} for n in baseline]
        payload['records'].append({'id':identifier,'split':'diagnostic','singer':'personal-owner','melody':identifier,
            'audio':f'{identifier}/audio.wav','labels':f'{identifier}/notes.json','audio_sha256':digest(folder/'audio.wav'),
            'labels_sha256':digest(folder/'notes.json'),'source':'user-recording','rights':'user-authorized',
            'reference_quality':'assisted','incumbent_notes':baseline,
            'ignored_regions':[[n['start'],n['end']] for n in labels if not n.get('training_valid',True)]})
    identifier='personal-bc52';source=project_data/'local-tests/web/c887bf25-8748-4ea8-a48e-26648f60803e';guide=project_data/'local-tests/original-melody/b-c-four-lines-notes.json'
    if identifier not in known and source.exists() and guide.exists():
        folder=root/identifier;folder.mkdir(exist_ok=True);shutil.copy2(source/'normalized.wav',folder/'audio.wav')
        notes=[{'pitch':n['pitch'],'start':None,'end':None} for n in json.loads(guide.read_text())['notes']]
        (folder/'notes.json').write_text(json.dumps(notes,indent=2)+'\n')
        baseline_file=project_data/'local-tests/pitch-evidence-v26/live-api-result.json';baseline=None
        if baseline_file.exists():baseline=[{'pitch':n['pitch'],'start':n['start_seconds'],'end':n['end_seconds']} for n in json.loads(baseline_file.read_text())['clean_melody']['notes']]
        payload['records'].append({'id':identifier,'split':'diagnostic','singer':'personal-owner','melody':identifier,
            'audio':f'{identifier}/audio.wav','labels':f'{identifier}/notes.json','audio_sha256':digest(folder/'audio.wav'),
            'labels_sha256':digest(folder/'notes.json'),'source':'user-recording','rights':'user-authorized',
            'reference_quality':'untimed-intended','incumbent_notes':baseline})
    manifest.write_text(json.dumps(payload,indent=2)+'\n');return manifest


def bootstrap(work,config,project_data=None):
    work=Path(work);path=work/'dataset/manifest.json'
    if not path.exists():
        building=work/'.dataset-building'
        if building.exists():shutil.rmtree(building)
        generate_dataset(building,**config['generation'])
        building.rename(path.parent)
    if json.loads(path.read_text()).get('generation_config')!=config['generation']:
        raise ValueError('Generation settings changed; use a new work directory to preserve frozen evaluation data')
    if project_data is not None:add_personal_diagnostics(path,project_data)
    return path
