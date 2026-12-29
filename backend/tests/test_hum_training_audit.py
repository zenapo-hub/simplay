from types import SimpleNamespace

from app.hum_training_audit import result_metrics


def test_one_output_attack_cannot_satisfy_two_repeated_reference_notes():
    record = SimpleNamespace(reference=[{'pitch':60,'start':.1,'end':.15},
                                        {'pitch':60,'start':.16,'end':.3}])
    notes = [SimpleNamespace(pitch=60,start_seconds=.14,end_seconds=.3)]
    result = result_metrics(record, notes)
    assert result['onsets']['matched'] == 1
    assert len(result['unmatched_reference_onsets']) == 1
    assert result['note_name_edit_errors'] == 1


def test_correct_timing_with_wrong_pitch_is_not_a_recovered_repeat():
    record = SimpleNamespace(reference=[{'pitch':60,'start':0.,'end':.4},
                                        {'pitch':60,'start':.5,'end':.9}])
    notes = [SimpleNamespace(pitch=60,start_seconds=0.,end_seconds=.4),
             SimpleNamespace(pitch=61,start_seconds=.5,end_seconds=.9)]
    result = result_metrics(record, notes)
    assert result['onsets']['f1'] == 1.
    assert result['repeated_attacks'] == {'reference':1,'onset_and_pitch_matched':0}
    assert result['matched_onset_pitch_class_errors'] == 1
