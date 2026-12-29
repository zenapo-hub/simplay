import json

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from app.alignment_confidence import assess, audit, require_alignment_confidence
from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import prepare_alignment, train, TrainingConfig


@pytest.fixture
def corpus(tmp_path):
    (tmp_path/'train_valid_test_keys.json').write_text(json.dumps({'TRAIN':['clip'],'VALID':[],'TEST':[]}))
    audio_path=tmp_path/'audio/wav_data_sync_with_midi/clip.wav'
    midi_path=tmp_path/'midi/midi_data/clip.mid'
    audio_path.parent.mkdir(parents=True); midi_path.parent.mkdir(parents=True)
    audio=np.zeros(32000)
    midi=pretty_midi.PrettyMIDI(); instrument=pretty_midi.Instrument(0)
    for pitch,start,end in [(60,.3,.6),(64,1.2,1.6)]:
        a,b=round(start*16000),round(end*16000)
        audio[a:b]=.4*np.sin(2*np.pi*260*np.arange(b-a)/16000)
        instrument.notes.append(pretty_midi.Note(100,pitch,start,end))
    midi.instruments.append(instrument);midi.write(str(midi_path));sf.write(audio_path,audio,16000)
    prepare_alignment(data_root=tmp_path,artifact_root=tmp_path)
    manifest={'fit_keys':['clip'],'train_dev_keys':[]}
    (tmp_path/'experiment_manifest.json').write_text(json.dumps(manifest))
    return tmp_path,manifest,list(HumTransDataset(tmp_path).iter_items('TRAIN'))


@pytest.mark.parametrize("changed_input", ["alignment", "audio", "midi"])
def test_audit_preserves_labels_and_gate_detects_changed_inputs(corpus, changed_input):
    root,manifest,items=corpus
    metadata=root/'train_alignment/clip.json'
    before=metadata.read_bytes();midi_before=items[0].midi_path.read_bytes()
    with pytest.raises(ValueError,match='report is missing'):
        require_alignment_confidence(root,items)
    report=audit(root,root,manifest,root/'alignment-confidence.json')
    assert report['recordings']['clip']['status']=='screen_pass'
    assert metadata.read_bytes()==before and items[0].midi_path.read_bytes()==midi_before
    require_alignment_confidence(root,items)
    changed = {'alignment':metadata,'audio':items[0].audio_path,'midi':items[0].midi_path}[changed_input]
    changed.write_bytes(changed.read_bytes()+b' ')
    with pytest.raises(ValueError,match='stale evidence'):
        require_alignment_confidence(root,items)


def test_training_refuses_missing_or_flagged_report_before_model_training(corpus):
    root,manifest,items=corpus
    config=TrainingConfig(onset_pos_weight=10.,epochs=1)
    with pytest.raises(ValueError,match='report is missing'):
        train(data_root=root,artifact_root=root,config=config,evaluate_valid=False)
    path=root/'train_alignment/clip.json'
    meta=json.loads(path.read_text());meta['activity_alignment']['reference_shift_seconds']=.75
    path.write_text(json.dumps(meta))
    report=audit(root,root,manifest,root/'alignment-confidence.json')
    assert 'shift_at_search_limit' in report['recordings']['clip']['reasons']
    with pytest.raises(ValueError,match='confidence gate blocked training'):
        train(data_root=root,artifact_root=root,config=config,evaluate_valid=False)


def test_continuously_voiced_repeats_without_attacks_are_not_confident():
    # Whole-recording energy cannot identify internal attacks; flat spectra
    # supply no independent local onset evidence either.
    notes=[(60,.2,.6),(60,.6,1.),(60,1.,1.4)]
    rms=np.ones(200);mel=np.ones((200,80))
    metadata={'split':'TRAIN','status':'usable','activity_alignment':{
        'reference_shift_seconds':0.,'activity_correlation':.8}}
    result=assess(notes,rms,mel,metadata)
    assert result['status']=='review_required'
    assert 'unidentifiable_global_shift' in result['reasons']
    assert 'weak_repeated_acoustic_support' in result['reasons']


def test_flagged_evaluation_is_retained_but_must_have_fresh_evidence(corpus):
    root,manifest,items=corpus
    path=root/'train_alignment/clip.json'
    meta=json.loads(path.read_text());meta['activity_alignment']['reference_shift_seconds']=.75
    path.write_text(json.dumps(meta))
    report=audit(root,root,manifest,root/'alignment-confidence.json')
    assert report['recordings']['clip']['status']=='review_required'
    require_alignment_confidence(root,[],evaluation_items=items)
    with pytest.raises(ValueError,match='flagged evidence'):
        require_alignment_confidence(root,items)
    items[0].midi_path.write_bytes(items[0].midi_path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='stale evidence'):
        require_alignment_confidence(root,[],evaluation_items=items)
