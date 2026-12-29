import json
import numpy as np
import pretty_midi
import soundfile as sf

from app.synthetic_alignment_benchmark import SR, estimate, generate, write_fixture


def test_exported_fixtures_preserve_independently_programmed_attack_timing(tmp_path):
    wav,midi,truth=write_fixture(tmp_path,'clean_detached',1701)
    audio,sr=sf.read(wav)
    assert sr==SR
    assert len(truth['physical_attack_samples'])==6
    assert np.max(abs(audio[:truth['physical_attack_samples'][0]]))==0
    exported=pretty_midi.PrettyMIDI(str(midi)).instruments[0].notes
    for event,note in zip(truth['events'],exported):
        start=event['start_sample'];end=event['end_sample']
        assert np.max(abs(audio[start:end]))>.1
        assert np.max(abs(audio[end:end+round(.04*SR)]))==0
        assert abs(note.start-start/SR)<=.0003
        assert abs(note.end-end/SR)<=.0003
    saved=json.loads(wav.with_suffix('.json').read_text())
    assert saved['physical_attack_samples']==truth['physical_attack_samples']


def test_deterministic_audio_and_unobservable_internal_boundaries():
    a,truth=generate('unarticulated_control',1701)
    b,_=generate('unarticulated_control',1701)
    np.testing.assert_array_equal(a,b)
    assert len(truth['events'])==6 and len(truth['physical_attack_samples'])==1
    assert not truth['observable_internal_attacks']
    # No silence/attack envelope is inserted at the five internal MIDI divisions.
    for event in truth['events'][1:]:
        start=event['start_sample']
        assert np.sqrt(np.mean(a[start-160:start+160]**2))>.1


def test_alignment_sign_recovers_known_shift_and_no_evidence_abstains():
    attacks=np.array([.5,1.13,2.07,3.42])
    result=estimate(attacks+.08,attacks)
    assert abs(result['shift_seconds']+.08)<1e-9
    assert result['confident']
    assert not estimate(attacks,np.array([]))['confident']


def test_energy_attacks_recover_repeated_notes_without_confidence_on_continuous_tone():
    from app.synthetic_alignment_benchmark import energy_attack_times

    for seed in [1701,1702]:
        audio,truth=generate('repeated_attacks',seed)
        attacks=energy_attack_times(audio,SR)
        programmed=np.array(truth['physical_attack_samples'])/SR
        assert len(attacks)==len(programmed)==6
        assert np.max(abs(attacks-programmed))<=.02
        recovered=estimate(programmed+.08,attacks)
        assert recovered['confident']
        assert abs(recovered['shift_seconds']+.08)<=.02

        steady,control=generate('unarticulated_control',seed)
        detected=energy_attack_times(steady,SR)
        assert len(detected)==1
        divisions=np.array([e['start_sample']/SR for e in control['events']])
        for shift in [-.12,0.,.12]:
            assert not estimate(divisions+shift,detected)['confident']
