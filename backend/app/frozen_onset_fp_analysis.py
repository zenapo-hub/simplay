"""Read-only canonical false-positive and threshold analysis for POC 1.17."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import MelodyTranscriber, _features, _normalize_recording, canonical_effective_events
from app.onset_timing_audit import _match_events, event_metrics

THRESHOLDS=(.45,.50,.55,.60,.65,.70,.75)
TOLS=(20,50,75,100,150,200)
def peaks(p: np.ndarray,t:float)->list[int]:
    out=[]
    for i,x in enumerate(p):
        if x>=t and x>=p[max(0,i-3):i+4].max() and (not out or i-out[-1]>=3): out.append(i)
    return out
def summ(v:list[float])->dict[str,Any]:
    if not v:return {'count':0}
    a=np.asarray(v);return {'count':len(v),'mean':float(a.mean()),'median':float(np.median(a)),'p10':float(np.quantile(a,.1)),'p25':float(np.quantile(a,.25)),'p75':float(np.quantile(a,.75)),'p90':float(np.quantile(a,.9))}
def run(data:Path,root:Path,out:Path)->dict[str,Any]:
    histories={n:json.loads((root/f'fresh-repro-{n}-training-history.json').read_text()) for n in ('baseline-v7','frozen-onset-v7')}
    paths={n:Path(histories[n]['selected_checkpoints']['joint']['path']) for n in histories}
    models={};
    for n,p in paths.items():
        z=torch.load(p,map_location='cpu',weights_only=True);m=MelodyTranscriber();m.load_state_dict(z['state_dict']);m.eval();models[n]=m
    ds=HumTransDataset(data);by={x.key:x for x in ds.iter_items('TRAIN')}; keys=histories['baseline-v7']['manifest']['train_dev_keys']
    rec=[]
    with torch.inference_mode():
      for key in keys:
        item=by[key];f=_normalize_recording(_features(item.audio_path));refs=list(canonical_effective_events(ds,item,len(f),root)[0]);ps={n:torch.sigmoid(models[n](torch.from_numpy(f).unsqueeze(0))[1][0]).numpy() for n in models};rec.append((key,len(f),refs,ps))
    def aggregate(name,t):
      c={'matched':0,'missed':0,'false_positives':0};typ={k:{'matched':0,'missed':0,'false_positives':0} for k in ('initial','pitch_change','same_pitch_repeated')}
      for _,_,refs,ps in rec:
        pr=peaks(ps[name],t);rf=[x['frame'] for x in refs]
        q=event_metrics(rf,pr,100)
        for k in c:c[k]+=int(q[k])
        for kind in typ:
          rr=[x['frame'] for x in refs if x['onset_type']==kind]; other=[x['frame'] for x in refs if x['onset_type']!=kind]; pp=[x for x in pr if not any(abs(x-o)<=10 for o in other)];z=event_metrics(rr,pp,100)
          for k in typ[kind]:typ[kind][k]+=int(z[k])
      p=c['matched']/max(c['matched']+c['false_positives'],1);r=c['matched']/max(c['matched']+c['missed'],1);c.update({'precision':p,'recall':r,'f1':2*p*r/max(p+r,1e-12)});return c,typ
    sweep={n:{str(t):aggregate(n,t)[0] for t in THRESHOLDS} for n in models}
    base,cand=aggregate('baseline-v7',.5)[0],aggregate('frozen-onset-v7',.5)[0]
    cats={}; probs={'matched_true_positives':[],'rescued_true_positives':[],'shared_false_positives':[],'new_false_positives':[]}; fpdelta={'baseline':0,'candidate':0,'shared':0,'new':0,'baseline_only':0}; rescued=[];states={'both':0,'baseline_only':0,'frozen_onset_only':0,'neither':0}
    for key,frames,refs,ps in rec:
      rf=[x['frame'] for x in refs];bp=peaks(ps['baseline-v7'],.5);cp=peaks(ps['frozen-onset-v7'],.5);bm,_,bf=_match_events(rf,bp,10);cm,_,cf=_match_events(rf,cp,10);bmap=dict(bm);cmap=dict(cm); br=set(bmap);cr=set(cmap)
      for r in rf:
        states['both' if r in br and r in cr else 'baseline_only' if r in br else 'frozen_onset_only' if r in cr else 'neither']+=1
      for r in cr: probs['matched_true_positives'].append(float(ps['frozen-onset-v7'][cmap[r]]))
      for r in cr-br:
        e=next(x for x in refs if x['frame']==r); rescued.append({'recording_id':key,'reference_frame':r,'timing_error_ms':(cmap[r]-r)*10,'event_type':e['onset_type'],'candidate_probability':float(ps['frozen-onset-v7'][cmap[r]]),'baseline_local_probability':float(ps['baseline-v7'][max(0,r-3):min(frames,r+4)].max())});probs['rescued_true_positives'].append(rescued[-1]['candidate_probability'])
      fpdelta['baseline']+=len(bf);fpdelta['candidate']+=len(cf)
      for x in cf:
        shared=any(abs(x-y)<=3 for y in bf);fpdelta['shared' if shared else 'new']+=1
        near=lambda d:any(abs(x-r)<=d for r in rf); matchednear=any(abs(x-r)<=10 and r in cr for r in rf)
        kind='EXTRA_PEAK_INSIDE_MATCHED_EVENT_WINDOW' if matchednear else 'NEAR_REFERENCE_OUTSIDE_100MS' if near(20) else 'SAME_PITCH_REPEAT_REGION' if any(abs(x-e['frame'])<=20 and e['onset_type']=='same_pitch_repeated' for e in refs) else 'PITCH_TRANSITION_REGION' if any(abs(x-e['frame'])<=20 and e['onset_type']=='pitch_change' for e in refs) else 'INITIAL_OR_FINAL_EDGE' if x<=20 or x>=frames-21 else 'REST_OR_LOW_ACTIVITY_REGION'
        cats[kind]=cats.get(kind,0)+1;probs['shared_false_positives' if shared else 'new_false_positives'].append(float(ps['frozen-onset-v7'][x]))
      fpdelta['baseline_only']+=sum(not any(abs(x-y)<=3 for y in cf) for x in bf)
    frontier=[t for t,v in sweep['frozen-onset-v7'].items() if not any((u['matched']>=v['matched'] and u['false_positives']<=v['false_positives'] and (u['matched']>v['matched'] or u['false_positives']<v['false_positives'])) for u in sweep['frozen-onset-v7'].values())]
    report={'schema_version':'frozen-onset-fp-threshold-analysis/1','split':'TRAIN-dev','checkpoints':{k:str(v) for k,v in paths.items()},'canonical_event_count':sum(len(x[2]) for x in rec),'baseline_threshold_050':base,'candidate_threshold_050':cand,'fp_attribution':{'categories':cats,'delta':fpdelta},'true_match_delta':{'states':states,'frozen_onset_only':rescued},'probability_summaries':{k:summ(v) for k,v in probs.items()},'threshold_sweep':sweep,'non_dominated_frontier':frontier,'answers':{'baseline_matched_and_fp_feasible':any(v['matched']>=base['matched'] and v['false_positives']<=base['false_positives'] for v in sweep['frozen-onset-v7'].values()),'rescues_80pct_and_removes_50pct_fp':any(v['matched']>=base['matched']+120 and v['false_positives']<=cand['false_positives']-127 for v in sweep['frozen-onset-v7'].values())}}
    out.write_text(json.dumps(report,sort_keys=True),encoding='utf-8');return report
