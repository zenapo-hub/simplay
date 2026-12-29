"""Frozen paired-data manifests, label checks and leakage prevention."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from .model import Features,audio_features

ALLOWED_RIGHTS={'generated','user-authorized','CC0','CC-BY-4.0','public-domain'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_manifest(path):
    path=Path(path);payload=json.loads(path.read_text());root=path.parent
    return payload,root


def labels_for(entry,root):
    payload=json.loads((root/entry['labels']).read_text())
    return payload if isinstance(payload,list) else payload['notes']


def audit_manifest(path):
    payload,root=load_manifest(path);seen={k:{} for k in ['id','audio_sha256','melody','singer','note_signature']};errors=[];rows=[]
    for entry in payload['records']:
        reasons=[];split=entry['split'];training=split in ('train','dev','test')
        if split not in ('train','dev','test','diagnostic'):reasons.append('unknown_split')
        if training and entry.get('rights') not in ALLOWED_RIGHTS and not (payload.get('research_only') is True and entry.get('rights')=='CC-BY-NC-4.0'):reasons.append('training_rights_not_allowed')
        if training and entry.get('reference_quality') not in (('known-generation','verified','dataset-annotated') if payload.get('research_only') is True else ('known-generation','verified')):reasons.append('unverified_training_reference')
        for field in ['audio','labels']:
            file=(root/entry[field]).resolve()
            if not file.is_file() or digest(file)!=entry.get(field+'_sha256'):reasons.append(field+'_hash_changed')
        try:
            info=sf.info(root/entry['audio']);duration=info.duration
            if info.channels!=1 or info.samplerate!=16000 or duration<=0 or duration>60:reasons.append('invalid_audio_format_or_duration')
            notes=labels_for(entry,root)
            if not notes and not entry.get('silence_control'):reasons.append('no_note_targets')
            signature=[(n['pitch']-notes[0]['pitch'],round(n['start']-notes[0]['start'],3),round(n['end']-n['start'],3)) for n in notes] if training and notes and all(n.get('start') is not None for n in notes) else None
            entry={**entry,'note_signature':hashlib.sha256(json.dumps(signature).encode()).hexdigest() if signature else 'diagnostic-'+entry['id']}
            prior=0.
            for note in notes:
                if not (isinstance(note['pitch'],int) and 36<=note['pitch']<=84):reasons.append('pitch_outside_model_range')
                if note.get('start') is not None:
                    if not (0<=note['start']<note['end']<=duration+.011 and note['start']>=prior-.0001):reasons.append('invalid_or_overlapping_target_times')
                    prior=note['end']
                elif training:reasons.append('untimed_training_reference')
            for region in entry.get('ignored_regions',[]):
                if not 0<=region[0]<region[1]<=duration+.011:reasons.append('invalid_ignored_region')
        except (OSError,ValueError,KeyError,TypeError) as exc:reasons.append('unreadable_audio_or_labels:'+str(exc))
        for field in seen:
            value=entry.get(field)
            if not value:reasons.append('missing_'+field);continue
            existing=seen[field].get(value)
            if field=='id' and existing is not None:reasons.append('duplicate_id')
            if field=='audio_sha256' and existing is not None and existing!=split:reasons.append('audio_crosses_split')
            if training and field in ('melody','singer','note_signature') and existing is not None and existing not in (split,'diagnostic'):reasons.append(field+'_crosses_split')
            if existing is None or training:seen[field][value]=split
        rows.append({'id':entry.get('id'),'split':split,'reasons':sorted(set(reasons))})
        errors.extend({'id':entry.get('id'),'reason':reason} for reason in set(reasons))
    splits={r['split'] for r in payload['records']}
    if not {'train','dev','test'}<=splits:errors.append({'reason':'missing_required_split'})
    return {'ok':not errors,'records':rows,'errors':errors,'manifest_sha256':digest(path),'counts':{s:sum(e['split']==s for e in payload['records']) for s in splits}}


def frame_targets(notes,frames,config=Features(),ignored=()):
    clock=np.arange(frames)*config.hop/config.sample_rate
    pitch=np.zeros(frames,dtype=np.int64);onset=np.zeros(frames,dtype=np.float32);valid=np.ones(frames,dtype=bool)
    for n in notes:
        if n.get('start') is None:raise ValueError('Untimed reference cannot supervise audio')
        pitch[(clock>=n['start'])&(clock<n['end'])]=n['pitch']-config.low_midi+1
        onset=np.maximum(onset,np.exp(-.5*((clock-n['start'])/.012)**2).astype(np.float32))
    for start,end in ignored:valid[(clock>=start)&(clock<end)]=False
    pitch[~valid]=-100
    return pitch,onset,valid


def prepare_features(manifest_path,cache):
    audit=audit_manifest(manifest_path)
    if not audit['ok']:raise ValueError('Dataset audit failed: '+json.dumps(audit['errors'][:5]))
    payload,root=load_manifest(manifest_path);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);items=[]
    for e in payload['records']:
        key=hashlib.sha256((e['audio_sha256']+e['labels_sha256']+json.dumps(e.get('ignored_regions',[]))+str(Features())+str(e['split']=='diagnostic')).encode()).hexdigest()
        file=cache/(key+'.npz')
        if not file.exists():
            audio,sr=sf.read(root/e['audio'],dtype='float32');x=audio_features(audio)
            labels=labels_for(e,root)
            if e['split']=='diagnostic':
                y=np.zeros(len(x),dtype=np.int64);onset=np.zeros(len(x),dtype=np.float32);valid=np.zeros(len(x),dtype=bool)
            else:y,onset,valid=frame_targets(labels,len(x),ignored=e.get('ignored_regions',[]))
            np.savez_compressed(file,features=x,pitch=y,onset=onset,valid=valid,duration=np.array(len(audio)/sr))
        items.append({**e,'cache':str(file),'reference':labels_for(e,root)})
    return items,audit
