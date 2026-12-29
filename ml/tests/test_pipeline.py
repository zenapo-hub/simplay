import json
from pathlib import Path

import numpy as np
import pytest
import torch

from simplay_ml.data import audit_manifest,frame_targets,prepare_features
from simplay_ml.generate import generate_dataset
from simplay_ml.model import AudioMelodyModel,Features,Predictor,decode,save_bundle
from simplay_ml.train import acceptance,cycle,resolve_registry


def configuration():
    return {'seed':7,'epochs':1,'patience':2,'learning_rate':.001,'hidden':8,'batch_size':2,'threads':1,
            'acceptance':{'ordered_note_accuracy':.85,'onset_f1':.85,'voiced_frame_accuracy':.85,
                          'repeated_recall':.9,'minimum_real_singers':2,'minimum_real_melodies':4}}


def dataset(tmp_path):
    return generate_dataset(tmp_path/'data',train=2,dev=1,test=3,takes=1,seed=19)


def test_split_and_hash_audit(tmp_path):
    manifest=dataset(tmp_path)
    assert audit_manifest(manifest)['ok']
    data=json.loads(manifest.read_text());data['records'][2]['singer']=data['records'][0]['singer']
    data['records'][2]['melody']=data['records'][0]['melody'];manifest.write_text(json.dumps(data))
    reasons={e['reason'] for e in audit_manifest(manifest)['errors']}
    assert {'singer_crosses_split','melody_crosses_split'}<=reasons
    audio=manifest.parent/data['records'][0]['audio'];audio.write_bytes(audio.read_bytes()+b'changed')
    assert 'audio_hash_changed' in {e['reason'] for e in audit_manifest(manifest)['errors']}


def test_targets_keep_repeated_attacks_and_mask_uncertain_regions():
    notes=[{'pitch':60,'start':.1,'end':.3},{'pitch':60,'start':.3,'end':.5}]
    pitch,onset,valid=frame_targets(notes,60,ignored=[(.4,.45)])
    assert onset[10]==1 and onset[30]==1
    assert pitch[29]==pitch[30]==25
    assert np.all(pitch[40:45]==-100) and not valid[40:45].any()
    assert pitch[0]==0 and pitch[50]==0


def test_decoder_preserves_repeats_sustain_and_chromatic_changes():
    p=torch.full((100,Features().classes),-15.);p[:,25]=15.
    o=torch.full((100,),-15.);o[50]=15.
    assert len(decode(p,o,1.))==2
    assert len(decode(p,torch.full_like(o,-15),1.))==1
    for i in range(10):p[i*10:(i+1)*10]=-15.;p[i*10:(i+1)*10,20+i]=15.
    assert [n['pitch'] for n in decode(p,torch.full_like(o,-15),1.)]==list(range(55,65))


def test_candidate_bundle_roundtrip(tmp_path):
    torch.manual_seed(3);model=AudioMelodyModel(hidden=8).eval();checkpoint=tmp_path/'model.pt'
    save_bundle(checkpoint,model,{'onset_threshold':.5,'pitch_threshold':.3},{'test':True})
    predictor=Predictor(checkpoint);audio=np.sin(2*np.pi*220*np.arange(8000)/16000).astype(np.float32)
    assert predictor.transcribe(audio,16000)==Predictor(checkpoint).transcribe(audio,16000)
    assert predictor.provenance=={'test':True}
    with pytest.raises(ValueError):predictor.transcribe(np.array([np.nan]),16000)


def test_synthetic_perfection_cannot_authorize_real_release():
    row={'source':'synthetic-phonation','reference_quality':'known-generation','singer':'voice',
         'melody':'song','ordered_note_accuracy':1.,'exact_note_accuracy':1.,'onset_f1':1.,'voiced_frame_accuracy':1.,
         'pitch_class_edit_errors':0,'repeated_reference':2,'repeated_recovered':2}
    gate=acceptance([row],[],configuration()['acceptance'])
    assert not gate['accepted']
    assert 'insufficient_verified_real_singers' in gate['failures']


def test_resume_and_unchanged_cycle_and_closed_registry(tmp_path,capsys):
    manifest=dataset(tmp_path);config=configuration();registry=tmp_path/'registry'
    result=cycle(manifest,registry,config)
    report=json.loads(Path(result['report']).read_text())
    assert not report['acceptance']['accepted']
    with pytest.raises(ValueError,match='No accepted'):resolve_registry(registry)
    assert cycle(manifest,registry,config)['status']=='unchanged'
    # Simulate interruption after the atomic epoch checkpoint but before report completion.
    for marker in (registry/'completed').glob('*.json'):marker.unlink()
    resumed=cycle(manifest,registry,config)
    assert resumed['checkpoint']==result['checkpoint']
    assert 'resumed' in capsys.readouterr().out
    assert len(json.loads(Path(resumed['report']).read_text())['history'])==1


def test_service_closed_without_accepted_model(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from simplay_ml.service import app
    monkeypatch.delenv('SIMPLAY_ML_CANDIDATE',raising=False)
    monkeypatch.setenv('SIMPLAY_ML_REGISTRY',str(tmp_path))
    assert TestClient(app).get('/health').status_code==503


def test_melody_leak_detected_despite_new_family_id(tmp_path):
    manifest=dataset(tmp_path);data=json.loads(manifest.read_text())
    original=data['records'][0];leak=data['records'][2]
    leak['labels']=original['labels'];leak['labels_sha256']=original['labels_sha256']
    manifest.write_text(json.dumps(data))
    assert 'note_signature_crosses_split' in {e['reason'] for e in audit_manifest(manifest)['errors']}


def test_octave_errors_are_not_hidden_by_pitch_class_score():
    from simplay_ml.metrics import note_metrics
    row=note_metrics([{'pitch':60,'start':0,'end':1}],[{'pitch':72,'start':0,'end':1}])
    assert row['ordered_note_accuracy']==1 and row['exact_note_accuracy']==0


def test_bootstrap_recovers_interrupted_generation(tmp_path):
    from simplay_ml.prepare import bootstrap
    partial=tmp_path/'.dataset-building';partial.mkdir();(partial/'partial.wav').write_bytes(b'interrupted')
    config={'generation':{'train':2,'dev':1,'test':3,'takes':1,'seed':19}}
    manifest=bootstrap(tmp_path,config)
    assert audit_manifest(manifest)['ok']
    assert not partial.exists() and not (manifest.parent/'partial.wav').exists()
    assert bootstrap(tmp_path,config)==manifest


def test_restricted_dataset_requires_research_profile_and_cannot_promote(tmp_path):
    manifest=dataset(tmp_path);data=json.loads(manifest.read_text())
    for row in data['records']:row['rights']='CC-BY-NC-4.0';row['reference_quality']='dataset-annotated'
    manifest.write_text(json.dumps(data))
    assert not audit_manifest(manifest)['ok']
    data['research_only']=True;manifest.write_text(json.dumps(data))
    assert audit_manifest(manifest)['ok']
    result=cycle(manifest,tmp_path/'registry',configuration())
    assert not result['acceptance']['accepted']
    assert 'research_dataset_not_deployable' in result['acceptance']['failures']
    assert Predictor(result['checkpoint']).provenance['research_only']


def test_real_data_partition_separates_singers_and_whole_songs():
    from simplay_ml.real_data import assignment
    singers={s:set() for s in ['train','dev','test']};songs={s:set() for s in singers}
    for singer in ['F01','F02','F03','F04','F05','M01','M02','M03','M04','M05']:
        for song in range(1,501):
            key=f'{singer}_{song:04d}_0001_1_D';split=assignment(key)
            if split:singers[split].add(singer);songs[split].add(song)
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        assert not singers[a]&singers[b] and not songs[a]&songs[b]
