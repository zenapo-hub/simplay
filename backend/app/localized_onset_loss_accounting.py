"""TRAIN-fit-only POC 1.20 accounting; never updates model parameters."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from app.humtrans_dataset import HumTransDataset
from app.learned_transcriber import (MelodyTranscriber,TrainingConfig,_event_windows,_features,_localized_event_window_onset_loss,_normalize_recording,_seed,_target)
def summary(v):
 a=np.asarray(v);return {'min':float(a.min()),'mean':float(a.mean()),'median':float(np.median(a)),'max':float(a.max()),'p10':float(np.quantile(a,.1)),'p90':float(np.quantile(a,.9))}
def run(data:Path,root:Path,out:Path):
 h=json.loads((root/'fresh-repro-baseline-v7-training-history.json').read_text());ds=HumTransDataset(data);by={x.key:x for x in ds.iter_items('TRAIN')};items=[by[x] for x in h['manifest']['fit_keys']];cfg=TrainingConfig(onset_loss='event_window_localized',onset_pos_weight=1.,initialization_checkpoint=str(root/'checkpoints/fresh-repro-baseline-v7-best-joint-min-pitch-accuracy-onset-f1.pt'),freeze_non_onset_parameters=True)
 _seed(1701);m=MelodyTranscriber();m.load_state_dict(torch.load(cfg.initialization_checkpoint,map_location='cpu',weights_only=True)['state_dict']);
 for n,p in m.named_parameters():p.requires_grad=n.startswith('onset.')
 totals={'events':0,'excluded':0,'assigned':0,'frames':0,'edge':0,'neighbor':0,'presence':0.,'negative':0.,'entropy':0.,'pitch':0.};lens=[];ents=[]
 with torch.inference_mode():
  for it in items:
   f=_normalize_recording(_features(it.audio_path));pl,z=m(torch.from_numpy(f).unsqueeze(0));w,meta=_event_windows(ds,it,len(f),root);loss,t=_localized_event_window_onset_loss(z[0],w,cfg);pt,_=_target(ds,it,len(f),root);outside=len(f)-meta['assigned_frame_count'];
   totals['events']+=len(w);totals['excluded']+=meta['excluded_aligned_onset_outside_audio_count'];totals['assigned']+=meta['assigned_frame_count'];totals['frames']+=len(f);totals['edge']+=meta['edge_truncated_window_count'];totals['neighbor']+=meta['neighbor_truncated_window_count'];lens += [len(x) for x in w];totals['presence']+=float(t['positive'])*len(w);totals['negative']+=float(t['negative'])*outside;totals['entropy']+=float(t['localization'])*len(w);totals['pitch']+=float(F.cross_entropy(pl[0],torch.from_numpy(pt)))*len(f)
   for x in w:
    q=torch.softmax(z[0,torch.tensor(x)]/cfg.event_localization_temperature,0);ents.append(float(-(q*q.clamp_min(1e-12).log()).sum()/np.log(len(x))) if len(x)>1 else 0.)
 presence=totals['presence']/totals['events'];negative=totals['negative']/(totals['frames']-totals['assigned']);entropy=totals['entropy']/totals['events'];pitch=totals['pitch']/totals['frames'];onset=presence+negative+.1*entropy
 # deterministic gradient accounting on first fit item
 it=items[0];f=_normalize_recording(_features(it.audio_path));_,z=m(torch.from_numpy(f).unsqueeze(0));w,_=_event_windows(ds,it,len(f),root);_,t=_localized_event_window_onset_loss(z[0],w,cfg);gr={}
 for name,term in [('presence',t['positive']),('outside_negative',t['negative']),('weighted_localization',.1*t['localization']),('combined',t['total'])]:
  m.zero_grad();term.backward(retain_graph=True);gr[name]={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.requires_grad}
 def ent(x):
  q=torch.softmax(torch.tensor(x,dtype=torch.float32),0);return float(-(q*q.log()).sum()/np.log(len(x)))
 syn={'flat':ent([0,0,0,0,0]),'center':ent([0,0,8,0,0]),'edge':ent([8,0,0,0,0]),'two_peaks':ent([8,0,0,0,8]),'short_single':ent([0,8,0]),'long_single':ent([0,0,0,8,0,0,0])}
 r={'schema_version':'localized-onset-loss-accounting/1','split':'TRAIN-fit','canonical_events':totals['events'],'logical_windows':totals['events'],'positive_terms':totals['events'],'entropy_terms':totals['events'],'excluded_end_events':totals['excluded'],'zero_frame_windows':sum(x==0 for x in lens),'duplicate_terms':0,'window_lengths':summary(lens),'full_windows':sum(x==21 for x in lens),'edge_truncated_windows':totals['edge'],'neighbor_truncated_windows':totals['neighbor'],'entropy':summary(ents),'loss':{'presence':presence,'outside_negative':negative,'raw_entropy':entropy,'weighted_entropy':.1*entropy,'onset_total':onset,'pitch':pitch,'onset_outer_weight':.5,'total_objective':pitch+.5*onset,'percentages':{'presence':presence/onset,'outside_negative':negative/onset,'weighted_entropy':.1*entropy/onset}},'gradient_norms':gr,'synthetic_entropy':syn,'trainable_parameter_names':[n for n,p in m.named_parameters() if p.requires_grad],'frozen_parameter_names':[n for n,p in m.named_parameters() if not p.requires_grad],'checks':{'entropy_in_unit_interval':all(-1e-6<=x<=1+1e-6 for x in ents),'canonical_count':totals['events']==13842,'only_onset_trainable':[n for n,p in m.named_parameters() if p.requires_grad]==['onset.weight','onset.bias'],'position_agnostic':abs(syn['center']-syn['edge'])<1e-6,'window_length_normalized':abs(syn['short_single']-syn['long_single'])<.02},'no_valid_or_test_accessed':True}
 out.write_text(json.dumps(r,sort_keys=True),encoding='utf-8');return r
