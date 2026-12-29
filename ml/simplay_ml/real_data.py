"""Prepare a frozen, research-only HumTrans experiment without relabeling audio."""
import argparse
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from .data import digest,audit_manifest
from .prepare import add_personal_diagnostics

LICENSE='CC-BY-NC-4.0'
REVISION='c3c8504280cbdef0f00bb8119f16f034bea2bd9f'


def assignment(key):
    singer,song,*_=key.split('_')
    speaker_split='train' if singer in {'F01','F02','F03','M01','M02','M03'} else ('dev' if singer in {'F04','M04'} else 'test')
    bucket=int(hashlib.sha256(song.encode()).hexdigest(),16)%10
    song_split='train' if bucket<8 else ('dev' if bucket==8 else 'test')
    return speaker_split if speaker_split==song_split else None


def prepare(source,output,counts,seconds=6.,project_data=None):
    source=Path(source);output=Path(output);manifest=output/'manifest.json'
    if manifest.exists():
        payload=json.loads(manifest.read_text())
        if payload['preparation']!={'counts':counts,'seconds':seconds}:raise ValueError('Use a new output for changed preparation settings')
        if not audit_manifest(manifest)['ok']:raise ValueError('Existing real-data manifest failed audit')
        return manifest
    output.mkdir(parents=True,exist_ok=True)
    splits=source/'train_valid_test_keys.json'
    if digest(splits)!='dc3b3733fd5aeba16b935230036b9356c774d0ccb3fe12aa04ab91aa19855ab5':raise ValueError('Unexpected HumTrans split revision')
    # Never open official TEST or VALID audio/labels. Our held-outs come only from TRAIN.
    keys=json.loads(splits.read_text())['TRAIN'];keys=sorted(keys,key=lambda k:hashlib.sha256(('real-v1:'+k).encode()).hexdigest())
    rows=[];skipped=[];families={s:set() for s in counts};singers={};selected={s:0 for s in counts}
    for key in keys:
        split=assignment(key)
        if split is None or selected[split]>=counts[split]:continue
        singer,song,*_=key.split('_')
        cap=(counts[split]+(5 if split=='train' else 1))//(6 if split=='train' else 2)
        if song in families[split] or singers.get(singer,0)>=cap:continue
        audio_path=source/'audio/wav_data_sync_with_midi'/f'{key}.wav';midi_path=source/'midi/midi_data'/f'{key}.mid'
        try:
            raw,sr=sf.read(audio_path,dtype='float32',always_2d=True);raw=raw[:round(seconds*sr)].mean(axis=1)
            audio=librosa.resample(raw,orig_sr=sr,target_sr=16000);duration=len(audio)/16000
            notes=sorted([{'pitch':int(n.pitch),'start':float(n.start),'end':min(float(n.end),duration)} for instrument in pretty_midi.PrettyMIDI(str(midi_path)).instruments for n in instrument.notes if n.start<duration and min(n.end,duration)-n.start>=.06],key=lambda n:n['start'])
            if len(notes)<3 or any(not 36<=n['pitch']<=84 for n in notes):raise ValueError('too_few_or_outside_pitch_range')
            if any(a['end']>b['start']+.0001 for a,b in zip(notes,notes[1:])):raise ValueError('overlapping_notes')
            rms=librosa.feature.rms(y=audio,frame_length=1024,hop_length=160)[0];clock=np.arange(len(rms))*.01
            voiced=np.zeros(len(clock),dtype=bool)
            for n in notes:voiced|=(clock>=n['start'])&(clock<n['end'])
            support=float(np.mean(rms[voiced] > max(.002,float(np.percentile(rms,90))*.08))) if voiced.any() else 0.
            if support<.65:raise ValueError('low_annotated_activity_support')
            folder=output/key;folder.mkdir(exist_ok=True);sf.write(folder/'audio.wav',audio,16000,subtype='PCM_16')
            (folder/'notes.json').write_text(json.dumps(notes,indent=2)+'\n')
            rows.append({'id':'humtrans-'+key,'split':split,'singer':singer,'melody':'humtrans-song-'+song,'audio':f'{key}/audio.wav','labels':f'{key}/notes.json','audio_sha256':digest(folder/'audio.wav'),'labels_sha256':digest(folder/'notes.json'),'source':'HumTrans','rights':LICENSE,'reference_quality':'dataset-annotated','annotated_activity_support':support,'original_audio_sha256':digest(audio_path),'original_midi_sha256':digest(midi_path)})
            families[split].add(song);selected[split]+=1;singers[singer]=singers.get(singer,0)+1
            print(json.dumps({'prepared':len(rows),'counts':selected}),flush=True)
        except (ValueError,OSError) as exc:skipped.append({'id':key,'reason':str(exc)})
    if selected!=counts:raise ValueError('Insufficient suitable data: '+str(selected))
    payload={'schema':'simplay-paired-audio/1','research_only':True,'source_revision':REVISION,'source_url':'https://huggingface.co/datasets/dadinghh2/HumTrans','license':LICENSE,'preparation':{'counts':counts,'seconds':seconds},'records':rows,'skipped':skipped,'limitations':['Guide-score timing is not independently verified acoustic annotation.','Activity support is a coarse screen, not an alignment guarantee.','No timing or pitch corrections were applied.','Research weights must not be promoted for commercial app use.','Only official TRAIN was sampled; internal dev/test are new singer/song-disjoint partitions.']}
    manifest.write_text(json.dumps(payload,indent=2)+'\n')
    if project_data:add_personal_diagnostics(manifest,project_data)
    audit=audit_manifest(manifest);(output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    if not audit['ok']:raise ValueError(str(audit['errors'][:5]))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--project-data',type=Path)
    args=parser.parse_args();print(prepare(args.source,args.output,{'train':96,'dev':16,'test':16},project_data=args.project_data))
