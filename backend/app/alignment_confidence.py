"""Conservative TRAIN alignment screening; never edits annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

from app.humtrans_dataset import HumTransDataset, HUMTRANS_REVISION

VERSION = 'alignment-confidence/1'
POLICY = {'min_activity_correlation': .3, 'min_competing_shift_margin': .02,
          'competing_shift_separation_seconds': .1, 'max_shift_seconds': .75,
          'acoustic_tolerance_seconds': .03, 'min_repeated_support_fraction': .5,
          'max_ambiguous_repeated_fraction': .25}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(item, root):
    return {name: digest(path) for name, path in {
        'audio': item.audio_path, 'midi': item.midi_path,
        'alignment': root/'train_alignment'/f'{item.key}.json'}.items()}


def assess(notes, rms, mel, metadata):
    """Return screening reasons and evidence from raw notes and audio features.

    Legacy activity correlation uses left-edge frame times. Acoustic peaks use
    window centers (+32 ms). Neither convention changes annotation timestamps.
    """
    reasons = []
    alignment = metadata.get('activity_alignment', {})
    shift = alignment.get('reference_shift_seconds')
    correlation = alignment.get('activity_correlation')
    if (metadata.get('split') != 'TRAIN' or metadata.get('status') != 'usable'
            or not isinstance(shift, (int, float)) or not np.isfinite(shift)
            or not isinstance(correlation, (int, float)) or not np.isfinite(correlation)
            or not notes or len(rms) < 3 or len(mel) != len(rms)
            or not np.isfinite(rms).all() or not np.isfinite(mel).all()):
        return {'status': 'review_required', 'reasons': ['invalid_or_missing_evidence']}
    if abs(shift) >= POLICY['max_shift_seconds'] - 1e-9:
        reasons.append('shift_at_search_limit')
    if correlation < POLICY['min_activity_correlation']:
        reasons.append('weak_activity_correlation')
    times = np.arange(len(rms)) * .01
    ordered = np.sort(rms)
    low = ordered[int((len(ordered)-1)*.1)]
    high = ordered[int((len(ordered)-1)*.9)]
    activity = (rms > low + .2*(high-low)).astype(float)
    activity -= activity.mean()
    scores = []
    for step in range(-75, 76):
        delta = step*.01
        ref = np.zeros(len(rms), dtype=bool)
        for _, start, end in notes:
            ref |= (times >= start+delta) & (times < end+delta)
        ref = ref.astype(float); ref -= ref.mean()
        denominator = np.linalg.norm(ref)*np.linalg.norm(activity)
        if denominator:
            scores.append((float(np.dot(ref, activity)/denominator), delta))
    margin = None
    if scores:
        best_score, best_shift = max(scores, key=lambda x: (x[0], -abs(x[1]), -x[1]))
        alternatives = [s for s,d in scores if abs(d-best_shift) >= .1-1e-9]
        margin = best_score-max(alternatives) if alternatives else None
        if margin is None or margin < POLICY['min_competing_shift_margin']:
            reasons.append('ambiguous_global_shift')
        if abs(best_shift-shift) > .010001:
            reasons.append('saved_alignment_disagrees_with_audio')
    else:
        best_shift = best_score = None
        reasons.append('unidentifiable_global_shift')
    flux = np.maximum(np.diff(mel, axis=0, prepend=mel[:1]), 0).mean(-1)
    threshold = np.median(flux)+2*np.median(np.abs(flux-np.median(flux)))
    peaks, _ = find_peaks(flux, height=threshold, distance=3)
    acoustic = peaks*.01+.032
    events = []
    for i,(pitch,start,end) in enumerate(notes):
        if not i or pitch != notes[i-1][0]:
            continue
        onset = start+shift
        distances = acoustic-onset
        nearby = distances[np.abs(distances) <= .03+1e-9]
        events.append({'reference_index': i, 'aligned_onset_seconds': onset,
                       'in_frame_range': bool(0 <= onset < len(rms)*.01),
                       'nearby_peak_count': len(nearby),
                       'nearest_peak_offset_ms': float(distances[np.argmin(abs(distances))]*1000) if len(distances) else None})
    eligible = [e for e in events if e['in_frame_range']]
    support = sum(e['nearby_peak_count'] > 0 for e in eligible)/len(eligible) if eligible else None
    ambiguity = sum(e['nearby_peak_count'] > 1 for e in eligible)/len(eligible) if eligible else None
    if any(not e['in_frame_range'] for e in events):
        reasons.append('repeated_attack_outside_frame_range')
    if support is not None and support < POLICY['min_repeated_support_fraction']:
        reasons.append('weak_repeated_acoustic_support')
    if ambiguity is not None and ambiguity > POLICY['max_ambiguous_repeated_fraction']:
        reasons.append('ambiguous_local_acoustic_peaks')
    return {'status': 'review_required' if reasons else 'screen_pass', 'reasons': reasons,
            'saved_shift_seconds': shift, 'saved_activity_correlation': correlation,
            'recomputed_best_shift_seconds': best_shift, 'recomputed_best_correlation': best_score,
            'competing_shift_margin': margin, 'repeated_support_fraction': support,
            'ambiguous_repeated_fraction': ambiguity, 'repeated_attacks': events}


def audit(data_root, artifact_root, manifest, output, fit_limit=None, dev_limit=None):
    dataset = HumTransDataset(data_root)
    items = {item.key: item for item in dataset.iter_items('TRAIN')}
    groups = {'fit': manifest['fit_keys'][:fit_limit], 'dev': manifest['train_dev_keys'][:dev_limit]}
    if set(groups['fit']) & set(groups['dev']):
        raise ValueError('fit/development keys overlap')
    report = {'version': VERSION, 'dataset_revision': HUMTRANS_REVISION, 'policy': POLICY,
              'meaning': 'conservative screening, not calibrated probability or relabeling authorization',
              'groups': groups, 'recordings': {}}
    for key in groups['fit']+groups['dev']:
        item = items[key]
        try:
            before = fingerprint(item, artifact_root)
            metadata = json.loads((artifact_root/'train_alignment'/f'{key}.json').read_text())
            reference = dataset.load_reference(item)
            if reference.issues or metadata.get('key') != key:
                raise ValueError('reference issues or mismatched alignment key')
            audio, _ = librosa.load(item.audio_path, sr=16000, mono=True)
            rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=160, center=False)[0]
            mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=16000, n_fft=1024, hop_length=160, n_mels=80, center=False), ref=np.max).T
            result = assess([(n.pitch,n.onset_seconds,n.offset_seconds) for n in reference.notes], rms, mel, metadata)
            after = fingerprint(item, artifact_root)
            if before != after:
                raise ValueError('inputs changed during audit')
            result['fingerprint'] = after
        except Exception as error:
            result = {'status': 'review_required', 'reasons': ['unreadable_or_invalid_evidence'], 'error': str(error)}
        report['recordings'][key] = result
        print(key, result['status'], ','.join(result['reasons']), flush=True)
    report['counts'] = {status: sum(r['status']==status for r in report['recordings'].values()) for status in ['screen_pass','review_required']}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def require_alignment_confidence(artifact_root, items, *, evaluation_items=()):
    """Require clean fit labels and fresh evaluation evidence; retain dev flags."""
    path = artifact_root/'alignment-confidence.json'
    if not path.exists():
        raise ValueError('Run python -m app.alignment_confidence before training: confidence report is missing')
    report = json.loads(path.read_text())
    if report.get('version') != VERSION or report.get('policy') != POLICY or report.get('dataset_revision') != HUMTRANS_REVISION:
        raise ValueError('Alignment confidence policy is stale; regenerate the report')
    problems = []
    fit_keys = {item.key for item in items}
    if fit_keys & {item.key for item in evaluation_items}:
        raise ValueError("fit/evaluation recordings overlap")
    for item in [*items, *evaluation_items]:
        row = report.get('recordings', {}).get(item.key, {})
        if (row.get('status') not in {'screen_pass', 'review_required'}
                or (item.key in fit_keys and (row.get('status') != 'screen_pass' or row.get('reasons') != []))):
            problems.append(item.key+': missing or flagged evidence')
            continue
        if row.get('fingerprint') != fingerprint(item, artifact_root):
            problems.append(item.key+': stale evidence')
    if problems:
        raise ValueError('Alignment confidence gate blocked training: '+ '; '.join(problems[:10]) + f' ({len(problems)} recordings)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fit-limit', type=int)
    parser.add_argument('--dev-limit', type=int)
    args = parser.parse_args()
    for limit in [args.fit_limit, args.dev_limit]:
        if limit is not None and limit < 1:
            parser.error('limits must be positive')
    result = audit(args.data_root, args.artifact_root, json.loads(args.manifest.read_text()), args.output or args.artifact_root/'alignment-confidence.json', args.fit_limit, args.dev_limit)
    print(json.dumps(result['counts']))
    return 2 if result['counts']['review_required'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
