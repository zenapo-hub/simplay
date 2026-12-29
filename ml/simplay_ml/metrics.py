"""Explicit note-sequence, attack and repeat measures, without reference correction."""
import numpy as np


def edit_distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):row.append(min(previous[j]+1,row[-1]+1,previous[j-1]+(x!=y)))
        previous=row
    return previous[-1]


def matches(reference,notes,tolerance=.08):
    candidates={i:sorted((abs(r['start']-n['start']),j) for j,n in enumerate(notes) if abs(r['start']-n['start'])<=tolerance) for i,r in enumerate(reference)}
    owner={}
    def visit(i,seen):
        for _,j in candidates[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):owner[j]=i;return True
        return False
    for i in candidates:visit(i,set())
    return {i:j for j,i in owner.items()}


def note_metrics(reference,notes):
    expected=[n['pitch']%12 for n in reference];actual=[n['pitch']%12 for n in notes]
    errors=edit_distance(expected,actual)
    exact_errors=edit_distance([n['pitch'] for n in reference],[n['pitch'] for n in notes])
    result={'exact_pitch_edit_errors':exact_errors,'exact_note_accuracy':max(0.,1-exact_errors/max(1,len(reference),len(notes))),'reference_notes':len(reference),'predicted_notes':len(notes),'pitch_class_edit_errors':errors,
            'ordered_note_accuracy':max(0.,1-errors/max(1,len(reference),len(notes)))}
    if not reference or any(n.get('start') is None for n in reference):return result
    paired=matches(reference,notes);matched=len(paired)
    repeats=[i for i in range(1,len(reference)) if reference[i]['pitch']==reference[i-1]['pitch']]
    recovered=sum(i in paired and notes[paired[i]]['pitch']%12==reference[i]['pitch']%12 for i in repeats)
    result.update(onset_f1=2*matched/max(1,len(reference)+len(notes)),repeated_reference=len(repeats),
                  repeated_recovered=recovered,repeated_recall=recovered/max(1,len(repeats)))
    return result


def aggregate(rows):
    result={}
    for key in ['ordered_note_accuracy','exact_note_accuracy','onset_f1','voiced_frame_accuracy']:
        values=[r[key] for r in rows if key in r]
        result[key]=float(np.mean(values)) if values else 0.
    repeated=sum(r.get('repeated_reference',0) for r in rows)
    result['repeated_recall']=sum(r.get('repeated_recovered',0) for r in rows)/max(1,repeated)
    result['pitch_class_edit_errors']=sum(r['pitch_class_edit_errors'] for r in rows)
    return result
