"""Read-only label audit and full-decoder replay of a frozen training cycle."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from app import hum_melody, hum_neural
from app.hum_training import (digest, read_recordings, read_external, use_assets,
                              onset_metrics, edit_distance)
from app.humtrans_metrics import NoteEvent, _one_to_one_matches


def boundary_matches(reference, notes):
    expected = [NoteEvent(n['pitch'], n['start'], n['end']) for n in reference]
    actual = [NoteEvent(n.pitch, n.start_seconds, n.end_seconds) for n in notes]
    return _one_to_one_matches(expected, actual, lambda a, b: abs(a.start-b.start) <= .08)


def result_metrics(record, notes):
    pairs = boundary_matches(record.reference, notes)
    matched = dict(pairs)
    repeats = [i for i, n in enumerate(record.reference) if i and
               n['pitch'] == record.reference[i-1]['pitch']]
    repeated_matched = sum(i in matched and notes[matched[i]].pitch % 12 ==
                           record.reference[i]['pitch'] % 12 for i in repeats)
    return {
        'note_name_edit_errors': edit_distance([n['pitch'] for n in record.reference], [n.pitch for n in notes]),
        'predicted_count': len(notes), 'onsets': onset_metrics(record.reference, [n.start_seconds for n in notes]),
        'repeated_attacks': {'reference': len(repeats), 'onset_and_pitch_matched': repeated_matched},
        'matched_onset_pitch_class_errors': sum(record.reference[i]['pitch'] % 12 != notes[j].pitch % 12 for i,j in pairs),
        'unmatched_reference_onsets': [i for i in range(len(record.reference)) if i not in matched],
        'unmatched_output_onsets': [j for j in range(len(notes)) if j not in dict((j,i) for i,j in pairs)],
        'first_expected_attack_matched': 0 in matched,
        'last_expected_attack_matched': len(record.reference)-1 in matched,
    }


def label_audit(record, cues):
    times = np.array([f.time_seconds for f in record.frames])
    pitches = np.array([f.midi if f.voiced and f.midi is not None and f.voiced_probability >= .75
                        else np.nan for f in record.frames])
    intervals = [(n['start'], n['end']) for n in record.notes]
    centers = hum_neural.note_centers(intervals, times, pitches)
    rows = []
    for i, (n, center) in enumerate(zip(record.notes, centers)):
        nearest = {key: float(np.min(abs(np.asarray(values)-n['start']))) if len(values) else None
                   for key, values in cues.items()}
        target = n['pitch'] + 12*round((center-n['pitch'])/12)
        flags = []
        if not record.pitch_mask[i]: flags.append('excluded_from_pitch_training')
        if not n.get('training_valid', True): flags.append('excluded_from_reference_and_onset_targets')
        if abs(target-center) > 1.5: flags.append('written_pitch_far_from_sung_core')
        if all(v is None or v > .08 for v in nearest.values()): flags.append('no_nearby_decoder_acoustic_cue')
        if i == 0: flags.append('phrase_start_of_recording')
        if i == len(record.notes)-1: flags.append('phrase_end_of_recording')
        if i and n['start']-record.notes[i-1]['end'] > .11: flags.append('phrase_start_after_gap')
        if i and n['pitch'] == record.notes[i-1]['pitch']: flags.append('same_pitch_repeat')
        rows.append({'index': i, **n, 'sung_core_midi': float(center),
                     'target_minus_core_semitones': float(target-center),
                     'nearest_cue_distance_seconds': nearest, 'flags': flags})
    return {'id': record.identifier, 'split': record.split, 'labels': rows,
            'pitch_training_eligible': int(record.pitch_mask.sum()), 'label_count': len(rows)}


def replay(record, detected):
    """Trace the actual adaptive call without modifying production model logic."""
    original = hum_neural.automatic_notes
    calls = []
    adaptive_returned = []
    def trace(*args, **kwargs):
        calls.append(bool(kwargs.get('adaptive', False)))
        result = original(*args, **kwargs)
        if kwargs.get("adaptive", False): adaptive_returned.append(result is not None)
        return result
    hum_neural.automatic_notes = trace
    try:
        notes = trace(record.audio, record.sample_rate, record.frames, detected)
    finally:
        hum_neural.automatic_notes = original
    learned = notes is not None
    if notes is None:
        notes, arrangement = hum_melody.automatic_piano(detected, record.frames)
        if arrangement is None:
            calibrated = hum_melody.calibrate_piano_tuning(detected, record.frames)
            if calibrated is not None: notes = calibrated
    return notes, {'learned_output_used': learned, 'adaptive_attempted': any(calls), 'adaptive_output_used': any(adaptive_returned)}


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.run / 'report.json').read_text())
    baseline_assets = hum_neural.ASSETS
    if any(digest(baseline_assets / name) != sha for name, sha in source['baseline_assets_sha256'].items()):
        raise ValueError('Deployed baseline differs from training-cycle baseline')
    records = read_recordings(source['manifest'], args.data_root)
    external = read_external(source['manifest'], args.data_root)
    all_records = records + external
    decoded, audits = {}, []
    for r in all_records:
        strong, possible = hum_melody._articulation_cues(r.audio, r.sample_rate)
        attacks = hum_melody.attack_times(r.audio, r.sample_rate)
        decoded[r.identifier] = hum_melody.decode_frames(r.frames, attacks, len(r.audio)/r.sample_rate, strong, possible)
        if r.split != 'external-regression':
            audits.append(label_audit(r, {'energy': attacks, 'strong_harmonic': strong, 'possible_harmonic': possible}))
    (output / 'label-audit.json').write_text(json.dumps(audits, indent=2)+'\n')
    variants = [('baseline', baseline_assets)]
    for candidate in source['runs']:
        name = f"{candidate['profile']}-seed-{candidate['seed']}"
        variants.append((name, args.run / name))
    selected = args.run / f"{source['selected_profile_by_dev_only']}-seed-{source['selected_seed_by_dev_only']}"
    for name, replace in [('selected-onset-only', ['hum-onset-v2.pt']), ('selected-pitch-only', ['hum-pitch-v3.pt'])]:
        folder = output / name
        folder.mkdir()
        for asset in baseline_assets.glob('hum-*'): shutil.copy2(asset, folder / asset.name)
        for asset in replace: shutil.copy2(selected / asset, folder / asset)
        variants.append((name, folder))
    results = []
    try:
        for name, assets in variants:
            use_assets(assets)
            rows = []
            for r in all_records:
                notes, route = replay(r, decoded[r.identifier])
                rows.append({'id': r.identifier, 'split': r.split, **route, **result_metrics(r, notes),
                             'notes': [n.model_dump() for n in notes]})
            totals = {split: sum(row['note_name_edit_errors'] for row in rows if row['split']==split)
                      for split in ('train', 'dev', 'regression', 'external-regression')}
            result = {'variant': name, 'error_totals': totals, 'records': rows}
            results.append(result)
            (output / (name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps({'variant': name, 'error_totals': totals,
                              'adaptive_used': [row['id'] for row in rows if row['adaptive_output_used']]}), flush=True)
    finally:
        use_assets(baseline_assets)
    report = {'schema_version': 'hum-training-audit/1', 'source_report_sha256': digest(args.run/'report.json'),
              'label_audit': audits, 'variants': results,
              'limitations': ['Diagnostic replay of prior development material, not a new holdout.',
                              'Acoustic cue absence flags uncertainty; it does not prove a label is wrong.',
                              'Pitch comparisons use nearest sung octave; absolute octave agreement is not a promotion metric.',
                              'Post-hoc candidate and ablation comparisons must not be treated as independent validation.'],
              'input_manifest': source['manifest']}
    (output / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    shutil.copy2(Path(__file__), output/'audit-source.py')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == '__main__':
    main()
