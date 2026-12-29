"""Conservative acoustic cleanup when adaptive pitch decoding abstains."""
import numpy as np


def _held_pitch(frames, note):
    values=[f for f in frames if note.start_seconds <= f.time_seconds < note.end_seconds]
    for i in range(len(values)-7):
        window=values[i:i+8]
        if any(f.midi is None or not f.voiced or f.voiced_probability<.85 for f in window):continue
        pitches=np.array([f.midi for f in window])
        if np.ptp(pitches)<=.4 and abs(np.median(pitches)-note.pitch)<=.3:return True
    return False


def clean_unresolved_notes(notes, frames, cues):
    """Preserve measured pitches, independently supported attacks and settled holds."""
    result=[]
    cues=np.asarray(cues,dtype=float)
    for i,note in enumerate(notes):
        previous=result[-1] if result else None
        following=notes[i+1] if i+1<len(notes) else None
        supported=bool(len(cues) and np.min(abs(cues-note.start_seconds))<=.08)
        contiguous=previous is not None and abs(previous.end_seconds-note.start_seconds)<=.02
        if contiguous and not supported and previous.pitch==note.pitch:
            result[-1]=previous.model_copy(update={'end_seconds':note.end_seconds,
                          'duration_seconds':round(note.end_seconds-previous.start_seconds,4)})
            continue
        if contiguous and following is not None and not supported and not _held_pitch(frames,note):
            connects=abs(note.end_seconds-following.start_seconds)<=.02
            passing=(note.duration_seconds<=.26 and
                     0<abs(note.pitch-previous.pitch)<=2 and
                     min(previous.pitch,following.pitch)<=note.pitch<=max(previous.pitch,following.pitch))
            dip=(note.duration_seconds<=.20 and previous.pitch-note.pitch>=9
                 and 2<=following.pitch-note.pitch<=7 and following.pitch<previous.pitch)
            if connects and (passing or dip):
                if passing:
                    result[-1]=previous.model_copy(update={'end_seconds':note.end_seconds,
                                  'duration_seconds':round(note.end_seconds-previous.start_seconds,4)})
                # Leave an unsupported deep scoop quiet until the next measured note.
                continue
        result.append(note)
    return result


def tune_cleaned_fallback(notes, frames):
    """Use agreement between scale fits after transient boundaries are removed."""
    from app.hum_neural import note_centers
    from app.hum_score import _fit_major
    if len(notes)<12:return notes
    times=np.array([f.time_seconds for f in frames])
    pitches=np.array([f.midi if f.midi is not None and f.voiced_probability>=.75 else np.nan for f in frames])
    centers=note_centers([(n.start_seconds,n.end_seconds) for n in notes],times,pitches)
    if centers is None:return notes
    nearest=np.rint(centers).astype(int)
    signatures={}
    for tonic in range(12):
        keys,error=_fit_major(centers,tonic)
        if (np.sqrt(np.mean(error**2))>.30 or max(error)>.75 or
                np.max(abs(keys-nearest))>1 or len(set(keys%12))<5):continue
        signature=tuple(keys)
        score=float(np.mean(error**2)+.05*np.mean(abs(keys-nearest)))
        if signature not in signatures:signatures[signature]={'score':score,'tonics':[],'keys':keys}
        signatures[signature]['tonics'].append(tonic)
    ranked=sorted(signatures.values(),key=lambda x:x['score'])
    if not ranked or len(ranked[0]['tonics'])<2:return notes
    if len(ranked)>1 and ranked[1]['score']-ranked[0]['score']<.02:return notes
    keys=ranked[0]['keys'].copy()
    for i,note in enumerate(notes):
        if keys[i]==nearest[i]:continue
        # A clearly held chromatic pitch outweighs a diatonic hypothesis.
        region=[f for f in frames if note.start_seconds<=f.time_seconds<note.end_seconds]
        for j in range(len(region)-9):
            window=region[j:j+10]
            if any(f.midi is None or not f.voiced or f.voiced_probability<.9 for f in window):continue
            values=np.array([f.midi for f in window])
            if np.ptp(values)<=.25 and abs(np.median(values)-nearest[i])<=.15:
                keys[i]=nearest[i]
                break
    import librosa
    return [note.model_copy(update={'pitch':int(key),'name':librosa.midi_to_note(int(key),unicode=False)})
            for note,key in zip(notes,keys)]


def refine_recovered_pitches(notes, frames, recovered_starts):
    """Resolve attack approaches and repeated-note measurements using local evidence."""
    import librosa
    result=[]
    for i,note in enumerate(notes):
        region=[f for f in frames if note.start_seconds<=f.time_seconds<note.end_seconds
                and f.voiced and f.midi is not None and f.voiced_probability>=.75]
        key=note.pitch
        if len(region)>=4:
            body=float(np.median([f.midi for f in region]))
            measured=int(np.rint(body))
            recovered=any(abs(note.start_seconds-start)<.0001 for start in recovered_starts)
            if recovered and abs(measured-key)<=1:
                # A missing core has no privileged modal subset. Use all
                # confident evidence from this interval rather than one cluster.
                key=measured
            elif 0<i<len(notes)-1:
                previous,following=notes[i-1],notes[i+1]
                if (previous.pitch==following.pitch and abs(previous.pitch-key)==1
                        and abs(previous.end_seconds-note.start_seconds)<=.02
                        and abs(note.end_seconds-following.start_seconds)<=.02
                        and measured==previous.pitch and abs(body-measured)<=.4):
                    key=measured
            phrase_start=i==0 or note.start_seconds-notes[i-1].end_seconds>.11
            if phrase_start and note.duration_seconds>=.25:
                tail=region[-8:]
                values=np.array([f.midi for f in tail])
                settled=float(np.median(values));target=int(np.rint(settled))
                prefix=region[:max(4,min(10,len(region)//3))]
                approach=float(np.median([f.midi for f in prefix]))
                if (len(tail)==8 and tail[-1].time_seconds-tail[0].time_seconds<=.075
                        and tail[-1].time_seconds>=note.end_seconds-.025
                        and all(f.voiced_probability>=.85 for f in tail)
                        and np.ptp(values)<=.25 and abs(settled-target)<=.15
                        and target-key==1 and .6<=settled-approach<=1.5):
                    key=target
        result.append(note.model_copy(update={'pitch':key,'name':librosa.midi_to_note(key,unicode=False)}))
    return result
