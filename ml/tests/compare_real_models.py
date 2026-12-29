"""Frozen before/after evaluation; never feeds test results back into training."""
import json
import time
from pathlib import Path
import torch
from simplay_ml.data import prepare_features
from simplay_ml.metrics import aggregate
from simplay_ml.model import Predictor
from simplay_ml.train import predictions,score_predictions

torch.set_num_threads(2)
work=Path('/work/real-hum')
while True:
    reports=sorted((work/'registry/runs').glob('*/report.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    try:
        report_file=reports[0];report=json.loads(report_file.read_text());break
    except (IndexError,json.JSONDecodeError):time.sleep(10)
config=json.loads((report_file.parent/'config.json').read_text())
items,_=prepare_features(work/'dataset/manifest.json',work/'registry/features')
parent=Predictor(config['initial_checkpoint'])
base={split:score_predictions(predictions(parent.model,[x for x in items if x['split']==split]),parent.decoder) for split in ['test','diagnostic']}
result={'candidate_report':str(report_file),'parent_checkpoint_sha256':parent.sha256,'candidate_checkpoint_sha256':report['checkpoint_sha256'],
        'test_before':aggregate(base['test']),'test_after':aggregate(report['test']),
        'diagnostic_before':aggregate(base['diagnostic']),'diagnostic_after':aggregate(report['diagnostic']),
        'personal':[{'id':a['id'],'synthetic_model_errors':a['pitch_class_edit_errors'],'real_hum_model_errors':b['pitch_class_edit_errors'],'current_app_errors':b.get('incumbent_errors')} for a,b in zip(base['diagnostic'],report['diagnostic'])],
        'baseline_rows':base,'limitations':['Held-out HumTrans guide-score labels are not independently verified acoustic note annotations.','No app deployment; research-only dataset.']}
(work/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('baseline_rows','personal')},indent=2))
lines=['# Real-humming training results','','Status: training and before/after evaluation completed. Research-only; app unchanged.','','The comparison uses 16 internally held-out HumTrans recordings from singers and songs excluded from training and development. Labels are guide-score annotations, not independently verified sung-note timing.','','| Measure | Synthetic model before | Real-hum fine-tuned model |','|---|---:|---:|']
for key in ['ordered_note_accuracy','exact_note_accuracy','voiced_frame_accuracy','onset_f1','repeated_recall']:
    lines.append(f"| {key} | {result['test_before'][key]:.3f} | {result['test_after'][key]:.3f} |")
lines+=['','## Existing personal recordings','','| Recording | Before errors | After errors | Current app errors |','|---|---:|---:|---:|']
for row in result['personal']:lines.append(f"| {row['id']} | {row['synthetic_model_errors']} | {row['real_hum_model_errors']} | {row['current_app_errors']} |")
lines+=['','Errors are pitch-class sequence edit distances; smaller is better.','',f"Acceptance: {report['acceptance']}",'','HumTrans source: https://huggingface.co/datasets/dadinghh2/HumTrans . License: CC-BY-NC-4.0. These weights cannot become the production champion.','Detailed provenance, losses, decoder settings and predictions are in the candidate report and comparison.json.']
(work/'RESULTS.md').write_text('\n'.join(lines)+'\n')
