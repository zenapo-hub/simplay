"""Read-only POC 1.18 timing attribution for frozen-onset peaks."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import MelodyTranscriber,_features,_normalize_recording,canonical_effective_events
from app.onset_timing_audit import _match_events
def peaks(p,t):
 o=[]
 for i,x in enumerate(p):
  if x>=t and x>=p[max(0,i-3):i+4].max() and(not o or i-o[-1]>=3):o.append(i)
 return o
def q(v):
 if not v:return {'count':0}
 a=np.asarray(v);return {'count':len(v),'mean':float(a.mean()),'median':float(np.median(a)),'p10':float(np.quantile(a,.1)),'p25':float(np.quantile(a,.25)),'p75':float(np.quantile(a,.75)),'p90':float(np.quantile(a,.9))}
def analyze(rec,name,t):
 cats={};signed=[];shape={};b=[];early=late=0; details=[]
 for key,n,refs,ps in rec:
  rf=[e['frame'] for e in refs];pr=peaks(ps[name],t);matches,_,fps=_match_events(rf,pr,10);matched=dict(matches)
  for x in fps:
   near=sorted(rf,key=lambda r:(abs(x-r),r)); r=near[0]
   if abs(x-r)>20:continue
   err=(x-r)*10;signed.append(err);early+=err<-100;late+=err>100
   around=any(abs(x-y)<=10 and y in matched for y in rf)
   straddles=len(near)>1 and min(near[:2])<x<max(near[:2])
   cat='SECOND_PEAK_AROUND_ALREADY_MATCHED_EVENT' if around else 'PEAK_BETWEEN_TWO_REFERENCE_EVENTS' if straddles else 'ONLY_PEAK_FOR_REFERENCE_BUT_OUTSIDE_100MS'
   cats[cat]=cats.get(cat,0)+1
   z=ps[name];s={'peak':float(z[x]),'before_30':float(z[max(0,x-3)]),'before_20':float(z[max(0,x-2)]),'before_10':float(z[max(0,x-1)]),'after_10':float(z[min(n-1,x+1)]),'after_20':float(z[min(n-1,x+2)]),'after_30':float(z[min(n-1,x+3)])}
   shape.setdefault(cat,[]).append(s)
   details.append({'recording_id':key,'peak_frame':x,'nearest_reference_frame':r,'signed_error_ms':err,'category':cat,'matched_peak_distance_ms':(x-matched[r])*10 if around else None,'becomes_match_at': [d for d in(125,150,175,200) if abs(err)<=d],'shape':s})
 hist={f'[{a},{b})':sum(a<=x<b for x in signed) for a,b in [(-200,-175),(-175,-150),(-150,-125),(-125,-100),(100,125),(125,150),(150,175),(175,200)]}
 return {'count':len(signed),'signed_error_ms':q(signed),'histogram':hist,'early':early,'late':late,'categories':cats,'shape_means':{k:{z:float(np.mean([x[z] for x in v])) for z in v[0]} for k,v in shape.items()},'details':details}
def run(data:Path,root:Path,out:Path):
 hs={n:json.loads((root/f'fresh-repro-{n}-training-history.json').read_text()) for n in('baseline-v7','frozen-onset-v7')};ds=HumTransDataset(data);by={x.key:x for x in ds.iter_items('TRAIN')};ms={}
 for n,h in hs.items():
  p=Path(h['selected_checkpoints']['joint']['path']);z=torch.load(p,map_location='cpu',weights_only=True);m=MelodyTranscriber();m.load_state_dict(z['state_dict']);m.eval();ms[n]=m
 rec=[]
 with torch.inference_mode():
  for key in hs['baseline-v7']['manifest']['train_dev_keys']:
   it=by[key];f=_normalize_recording(_features(it.audio_path));rec.append((key,len(f),list(canonical_effective_events(ds,it,len(f),root)[0]),{n:torch.sigmoid(m(torch.from_numpy(f).unsqueeze(0))[1][0]).numpy() for n,m in ms.items()}))
 b05=analyze(rec,'baseline-v7',.5);c05=analyze(rec,'frozen-onset-v7',.5);c75=analyze(rec,'frozen-onset-v7',.75)
 # A baseline FP is unpaired only when its nearby candidate peak became a true positive.
 unpaired=[]
 for key,n,refs,ps in rec:
  rf=[e['frame'] for e in refs];bp=peaks(ps['baseline-v7'],.5);cp=peaks(ps['frozen-onset-v7'],.5);_,_,bf=_match_events(rf,bp,10);cm,_,cf=_match_events(rf,cp,10);ct=set(dict(cm).values())
  for x in bf:
   if not any(abs(x-y)<=3 for y in cf) and any(abs(x-y)<=3 for y in ct):unpaired.append({'recording_id':key,'peak_frame':x,'category':'CORRESPONDS_TO_CANDIDATE_TRUE_POSITIVE'})
 r={'schema_version':'frozen-onset-near-reference-timing/1','split':'TRAIN-dev','baseline_threshold_050':b05,'candidate_threshold_050':c05,'candidate_threshold_075':c75,'baseline_unpaired_fp_reconciliation':unpaired,'checkpoint_ids':{n:hs[n]['selected_checkpoints']['joint']['path'] for n in hs}}
 out.write_text(json.dumps(r,sort_keys=True),encoding='utf-8');return r
