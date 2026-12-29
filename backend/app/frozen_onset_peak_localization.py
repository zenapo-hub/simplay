"""Read-only POC 1.19 peak-shape analysis and fixed decoder simulations."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import MelodyTranscriber,_features,_normalize_recording,canonical_effective_events
from app.onset_timing_audit import _match_events,event_metrics
def peaks(p,t=.5):
 o=[]
 for i,x in enumerate(p):
  if x>=t and x>=p[max(0,i-3):i+4].max() and(not o or i-o[-1]>=3):o.append(i)
 return o
def s(v):
 if not v:return {'count':0}
 a=np.asarray(v);return {'count':len(v),'mean':float(a.mean()),'median':float(np.median(a)),'p10':float(np.quantile(a,.1)),'p25':float(np.quantile(a,.25)),'p75':float(np.quantile(a,.75)),'p90':float(np.quantile(a,.9))}
def auc(pos,neg):
 return sum((x>y)+(x==y)*.5 for x in pos for y in neg)/max(len(pos)*len(neg),1)
def feat(p,i):
 def val(k):return p[min(len(p)-1,max(0,i+k))]
 def width(t):
  l=r=i
  while l>0 and p[l-1]>=t:l-=1
  while r<len(p)-1 and p[r+1]>=t:r+=1
  return r-l+1
 def area(k):return float(p[max(0,i-k):min(len(p),i+k+1)].mean())
 local=[j for j in peaks(p,0) if j!=i]; nxt=min(local,key=lambda j:abs(j-i),default=None)
 return {'probability':float(p[i]),'prominence_30':float(p[i]-max(p[max(0,i-3):i+1].min(),p[i:min(len(p),i+4)].min())),'prominence_50':float(p[i]-max(p[max(0,i-5):i+1].min(),p[i:min(len(p),i+6)].min())),'prominence_75':float(p[i]-max(p[max(0,i-8):i+1].min(),p[i:min(len(p),i+9)].min())),'prominence_100':float(p[i]-max(p[max(0,i-10):i+1].min(),p[i:min(len(p),i+11)].min())),'width_50':width(.5),'width_60':width(.6),'width_70':width(.7),'width_80':width(.8),'sharp_10':float(p[i]-(val(-1)+val(1))/2),'sharp_20':float(p[i]-(val(-2)+val(2))/2),'sharp_30':float(p[i]-(val(-3)+val(3))/2),'area_30':area(3),'area_50':area(5),'area_100':area(10),'next_peak_distance':abs(nxt-i) if nxt is not None else None,'next_peak_probability':float(p[nxt]) if nxt is not None else None,'peak_second_ratio':float(p[i]/max(p[nxt],1e-12)) if nxt is not None else None}
def run(data:Path,root:Path,out:Path):
 h=json.loads((root/'fresh-repro-frozen-onset-v7-training-history.json').read_text());z=torch.load(Path(h['selected_checkpoints']['joint']['path']),map_location='cpu',weights_only=True);m=MelodyTranscriber();m.load_state_dict(z['state_dict']);m.eval();ds=HumTransDataset(data);by={x.key:x for x in ds.iter_items('TRAIN')};groups={k:[] for k in ('matched_true','between_reference_false','second_peak_false','rest_false','rescued_true')};allrec=[]
 with torch.inference_mode():
  for key in h['manifest']['train_dev_keys']:
   it=by[key];f=_normalize_recording(_features(it.audio_path));refs=list(canonical_effective_events(ds,it,len(f),root)[0]);p=torch.sigmoid(m(torch.from_numpy(f).unsqueeze(0))[1][0]).numpy();pr=peaks(p);rf=[e['frame'] for e in refs];mat,_,fps=_match_events(rf,pr,10);md=dict(mat);allrec.append((rf,pr,p,refs))
   for r,x in md.items():groups['matched_true'].append(feat(p,x))
   for x in fps:
    near=sorted(rf,key=lambda r:(abs(x-r),r));r=near[0]; around=any(abs(x-y)<=10 and y in md for y in rf);between=len(near)>1 and min(near[:2])<x<max(near[:2]);g='second_peak_false' if around else 'between_reference_false' if between else 'rest_false' if abs(x-r)>20 else 'between_reference_false';groups[g].append(feat(p,x))
 # Frozen-only rescues use stored baseline checkpoint.
 bz=torch.load(root/'checkpoints/fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt',map_location='cpu',weights_only=True);bm=MelodyTranscriber();bm.load_state_dict(bz['state_dict']);bm.eval()
 with torch.inference_mode():
  for key in h['manifest']['train_dev_keys']:
   it=by[key];f=_normalize_recording(_features(it.audio_path));refs=list(canonical_effective_events(ds,it,len(f),root)[0]);p=torch.sigmoid(m(torch.from_numpy(f).unsqueeze(0))[1][0]).numpy();bp=torch.sigmoid(bm(torch.from_numpy(f).unsqueeze(0))[1][0]).numpy();rf=[e['frame'] for e in refs];cm,_,_=_match_events(rf,peaks(p),10);bmch,_,_=_match_events(rf,peaks(bp),10);cr=set(dict(cm));br=set(dict(bmch));groups['rescued_true'] += [feat(p,dict(cm)[r]) for r in cr-br]
 stats={g:{k:s([x[k] for x in v if x[k] is not None]) for k in v[0]} if v else {} for g,v in groups.items()};sep={k:auc([x[k] for x in groups['matched_true']],[x[k] for x in groups['between_reference_false']]) for k in groups['matched_true'][0] if all(x[k] is not None for x in groups['matched_true']+groups['between_reference_false'])}
 rules={'none':lambda x:True,'prominence_30_ge_0.10':lambda x:x['prominence_30']>=.10,'width_50_le_10':lambda x:x['width_50']<=10,'prominence_30_ge_0.10_and_width_50_le_10':lambda x:x['prominence_30']>=.10 and x['width_50']<=10};sim={}
 for name,rule in rules.items():
  c={'matched':0,'missed':0,'false_positives':0}
  for rf,pr,p,_ in allrec:
   keep=[x for x in pr if rule(feat(p,x))];q=event_metrics(rf,keep,100)
   for k in c:c[k]+=int(q[k])
  pp=c['matched']/max(c['matched']+c['false_positives'],1);rr=c['matched']/max(c['matched']+c['missed'],1);c.update({'precision':pp,'recall':rr,'f1':2*pp*rr/max(pp+rr,1e-12)});sim[name]=c
 r={'schema_version':'frozen-onset-peak-localization/1','split':'TRAIN-dev','group_statistics':stats,'separation_auc':sep,'decoder_simulations':sim};out.write_text(json.dumps(r,sort_keys=True),encoding='utf-8');return r
