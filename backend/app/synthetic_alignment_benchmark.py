"""Deterministic synthetic audio/MIDI alignment calibration (not real-voice validation)."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import find_peaks
from app.humtrans_metrics import NoteEvent, _one_to_one_matches

SR = 16000
PROFILES = {
    'clean_detached': {'attack': .008, 'gap': .08, 'vibrato': 0., 'snr': None},
    'repeated_attacks': {'attack': .008, 'gap': 0., 'vibrato': 0., 'snr': None},
    'vibrato': {'attack': .02, 'gap': .04, 'vibrato': .3, 'snr': None},
    'breathy_noise': {'attack': .02, 'gap': .06, 'vibrato': 0., 'snr': 20.},
    'soft_attacks': {'attack': .08, 'gap': .04, 'vibrato': 0., 'snr': None},
    'mixed': {'attack': .04, 'gap': .04, 'vibrato': .3, 'snr': 15.},
    'unarticulated_control': {'attack': .008, 'gap': 0., 'vibrato': 0., 'snr': None},
}
SHIFTS_MS = [-120, -80, -40, 0, 40, 80, 120]


def generate(profile: str, seed: int):
    """Generate voiced harmonic proxies; truth is the envelope start sample.

    Unarticulated control has only one physical attack: internal MIDI note
    divisions deliberately have no corresponding sound change.
    """
    cfg = PROFILES[profile]
    rng = np.random.default_rng(seed)
    cursor = SR//2 + int(rng.integers(0,160))
    base = int(rng.integers(48,65))
    pitches = [base]*6 if profile in {'repeated_attacks','unarticulated_control'} else [base,base+2,base+2,base+5,base+3,base]
    events = []
    for pitch in pitches:
        duration = int(rng.choice([.35,.55,.75,1.05])*SR)
        events.append({'pitch':pitch,'start_sample':cursor,'end_sample':cursor+duration})
        cursor += duration+round(cfg['gap']*SR)
    audio = np.zeros(cursor+SR//2,dtype=np.float64)
    audible_events = events if profile!='unarticulated_control' else [dict(events[0],end_sample=events[-1]['end_sample'])]
    for event in audible_events:
        length=event['end_sample']-event['start_sample']; t=np.arange(length)/SR
        f0=440*2**((event['pitch']-69)/12)
        frequency=f0*2**((cfg['vibrato']*np.sin(2*np.pi*5.5*t))/12)
        phase=2*np.pi*np.cumsum(frequency)/SR
        # Low harmonics approximate a closed-mouth voiced timbre, not speech.
        signal=sum(np.sin(h*phase)/(h*h) for h in range(1,9))
        attack=max(1,round(cfg['attack']*SR));release=round(.02*SR)
        envelope=np.ones(length)
        envelope[:attack]=np.sin(np.linspace(0,np.pi/2,attack,endpoint=False))**2
        envelope[-release:]=np.cos(np.linspace(0,np.pi/2,release))**2
        audio[event['start_sample']:event['end_sample']]=.3*signal*envelope
    if cfg['snr'] is not None:
        active=audio[audio!=0]
        sigma=np.sqrt(np.mean(active**2))*10**(-cfg['snr']/20)
        audio += rng.normal(0,sigma,len(audio))
    assert np.max(abs(audio))<1
    return audio.astype(np.float32), {'profile':profile,'seed':seed,'sample_rate':SR,'events':events,
       'physical_attack_samples':[e['start_sample'] for e in audible_events],
       'observable_internal_attacks':profile!='unarticulated_control','parameters':cfg,
       'truth_definition':'sample where programmed amplitude attack envelope begins, not spectral-peak time'}


def estimate(starts, peaks):
    """Same fixed onset-distance estimator as the real-label calibration."""
    if not len(starts) or not len(peaks):
        return {'shift_seconds':0.,'confident':False,'support':0.,'margin':None}
    shifts=np.arange(-25,26)*.01
    scores=[float(np.exp(-.5*(np.min(abs((starts+d)[:,None]-peaks[None,:]),axis=1)/.02)**2).mean()) for d in shifts]
    i=max(range(len(shifts)),key=lambda i:(scores[i],-abs(shifts[i]),-shifts[i]))
    shift=float(shifts[i]);margin=scores[i]-max(s for d,s in zip(shifts,scores) if abs(d-shift)>=.05-1e-9)
    refs=[NoteEvent(60,float(t+shift),float(t+shift+.01)) for t in starts]
    est=[NoteEvent(60,float(t),float(t+.01)) for t in peaks]
    support=len(_one_to_one_matches(refs,est,lambda a,b:abs(a.start-b.start)<=.03+1e-12))/len(starts)
    return {'shift_seconds':shift,'confident':support>=.5 and margin>=.05 and abs(shift)<.25-1e-9,'support':support,'margin':margin}


def energy_attack_times(audio, sample_rate=SR):
    """Waveform-only attack candidates using an absolute energy excursion.

    A low/high hysteresis pair rejects numerical spectral fluctuations in
    steady voiced audio. Candidate timing backtracks to the last low-energy
    sample, with a fixed 5ms adjustment for the smoothed attack edge.
    """
    if sample_rate <= 0:
        raise ValueError('sample_rate must be positive')
    if not len(audio):
        return np.array([], dtype=float)
    width=max(1,round(.005*sample_rate))
    power=np.convolve(np.asarray(audio,dtype=float)**2,np.ones(width)/width,mode='same')
    floor=float(np.quantile(power,.1));ceiling=float(np.quantile(power,.9))
    dynamic=ceiling-floor
    if dynamic <= 1e-10:
        return np.array([], dtype=float)
    low=floor+.03*dynamic;high=floor+.20*dynamic
    armed=False;last_low=0;attacks=[]
    for index,value in enumerate(power):
        if value <= low:
            armed=True;last_low=index
        elif armed and value >= high:
            start=max(0.,last_low/sample_rate-.005)
            if not attacks or start-attacks[-1]>=.03:
                attacks.append(start)
            armed=False
    return np.asarray(attacks)


def write_fixture(root, profile, seed):
    audio,truth=generate(profile,seed)
    name=f'{profile}-{seed}';wav=root/f'{name}.wav';midi_path=root/f'{name}.mid'
    sf.write(wav,audio,SR,subtype='PCM_16')
    midi=pretty_midi.PrettyMIDI(initial_tempo=120,resolution=960);instrument=pretty_midi.Instrument(53)
    for e in truth['events']:
        instrument.notes.append(pretty_midi.Note(90,e['pitch'],e['start_sample']/SR,e['end_sample']/SR))
    midi.instruments.append(instrument);midi.write(str(midi_path))
    truth['audio_sha256']=hashlib.sha256(wav.read_bytes()).hexdigest()
    truth['midi_sha256']=hashlib.sha256(midi_path.read_bytes()).hexdigest()
    (root/f'{name}.json').write_text(json.dumps(truth,indent=2)+'\n')
    return wav,midi_path,truth


def run(output, seeds=6, *, seed_start=1701, method="flux"):
    if seeds<1:raise ValueError('seeds must be positive')
    if method not in {'flux','energy'}:raise ValueError('unknown method')
    fixtures=output/'fixtures';fixtures.mkdir(parents=True,exist_ok=True)
    plan={'seeds_per_profile':seeds,'seed_start':seed_start,'method':method,'profiles':PROFILES,'shifts_ms':SHIFTS_MS,
      'estimator':'20ms Gaussian nearest-attack objective, +/-250ms search, 10ms grid; flux uses center+32ms; energy uses 5ms power window, 3%/20% hysteresis, 5ms edge backtrack',
      'gate':'each observable profile: >=90% absolute recovery within 20ms and >=90% zero-shift stability; observable confidence coverage >=50%; controls: <=5% confident proposals',
      'truth':'programmed envelope start sample; MIDI is a quantized export; no real data or trained model involved'}
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    report={'plan':plan,'records':[]}
    for profile in PROFILES:
        for seed in range(seed_start,seed_start+seeds):
            wav,midi_path,truth=write_fixture(fixtures,profile,seed)
            # Reload persisted audio, so benchmark includes the actual artifact.
            audio,sr=sf.read(wav,dtype='float32');assert sr==SR
            notes=pretty_midi.PrettyMIDI(str(midi_path)).instruments[0].notes
            assert len(notes)==len(truth['events'])
            assert all(abs(n.start-e['start_sample']/SR)<=.0003 and abs(n.end-e['end_sample']/SR)<=.0003 for n,e in zip(notes,truth['events']))
            if method == 'energy':
                peak_times=energy_attack_times(audio,SR)
            else:
                mel=librosa.power_to_db(librosa.feature.melspectrogram(y=audio,sr=SR,n_fft=1024,hop_length=160,n_mels=80,center=False),ref=np.max).T
                flux=np.maximum(np.diff(mel,axis=0,prepend=mel[:1]),0).mean(-1)
                threshold=np.median(flux)+2*np.median(abs(flux-np.median(flux)))
                peaks,_=find_peaks(flux,height=threshold,distance=3);peak_times=peaks*.01+.032
            starts=np.array([e['start_sample']/SR for e in truth['events']])
            trials=[]
            for ms in SHIFTS_MS:
                result=estimate(starts+ms/1000,peak_times)
                trials.append({'injected_ms':ms,**result,'absolute_error_ms':(ms/1000+result['shift_seconds'])*1000})
            report['records'].append({'profile':profile,'seed':seed,'audio_sha256':truth['audio_sha256'],'midi_sha256':truth['midi_sha256'],
               'observable_internal_attacks':truth['observable_internal_attacks'],'trials':trials})
        print('completed',profile,flush=True)
    report['summary']={}
    for profile in PROFILES:
        trials=[t for r in report['records'] if r['profile']==profile for t in r['trials']]
        zero=[t for t in trials if t['injected_ms']==0]
        success=sum(abs(t['absolute_error_ms'])<=20+1e-9 for t in trials)
        stable=sum(abs(t['absolute_error_ms'])<=20+1e-9 for t in zero)
        confident=sum(t['confident'] for t in trials)
        negative=profile=='unarticulated_control'
        report['summary'][profile]={'cases':len(trials),'within_20ms':success,'zero_cases':len(zero),'zero_within_20ms':stable,
          'median_absolute_error_ms':float(np.median([abs(t['absolute_error_ms']) for t in trials])),
          'median_signed_zero_shift_error_ms':float(np.median([t['absolute_error_ms'] for t in zero])),
          'confidence_coverage':confident/len(trials),'confident_cases':confident,'confident_within_20ms':sum(t['confident'] and abs(t['absolute_error_ms'])<=20+1e-9 for t in trials),
          'passes':confident/len(trials)<=.05 if negative else success/len(trials)>=.9 and stable/len(zero)>=.9 and confident/len(trials)>=.5}
    report['passes']=all(r['passes'] for r in report['summary'].values())
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'summary':report['summary'],'passes':report['passes']},indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,default=6)
    parser.add_argument('--seed-start',type=int,default=1701)
    parser.add_argument('--method',choices=['flux','energy'],default='flux')
    args=parser.parse_args()
    result=run(args.output,args.seeds,seed_start=args.seed_start,method=args.method)
    return 0 if result['passes'] else 2


if __name__=='__main__':raise SystemExit(main())
