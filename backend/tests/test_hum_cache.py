"""Cache behavior at the public extraction boundary, using real model inference."""
import numpy as np
from app import hum_melody


def test_identical_audio_avoids_inference_and_returned_objects_are_isolated(monkeypatch):
    from app.hum_cache import ExtractionCache
    monkeypatch.setattr(hum_melody, '_EXTRACTION_CACHE', ExtractionCache())
    calls = []
    original = hum_melody.TorchCrepePitchExtractor.extract
    def observed(extractor, samples, sample_rate):
        calls.append(sample_rate)
        return original(extractor, samples, sample_rate)
    monkeypatch.setattr(hum_melody.TorchCrepePitchExtractor, 'extract', observed)
    t = np.arange(8000)/16000
    audio = (.2*np.sin(2*np.pi*277.18*t)).astype(np.float32)
    notes, frames = hum_melody.extract_melody(audio)
    expected = ([n.model_dump() for n in notes], [f.model_dump() for f in frames])
    assert notes and frames
    notes[0].pitch = 1
    frames[0].midi = 1
    replay_notes, replay_frames = hum_melody.extract_melody(audio.copy())
    assert len(calls) == 1
    assert ([n.model_dump() for n in replay_notes], [f.model_dump() for f in replay_frames]) == expected
    # A version change must never reuse the previous version's results.
    monkeypatch.setattr(hum_melody, 'MODEL_VERSION', hum_melody.MODEL_VERSION+'-verification')
    hum_melody.extract_melody(audio)
    assert len(calls) == 2


def test_distinct_audio_is_not_reused_and_eviction_recomputes(monkeypatch):
    from app.hum_cache import ExtractionCache
    monkeypatch.setattr(hum_melody, '_EXTRACTION_CACHE', ExtractionCache(max_entries=1))
    calls = []
    original = hum_melody.TorchCrepePitchExtractor.extract
    def observed(extractor, samples, sample_rate):
        calls.append(sample_rate)
        return original(extractor, samples, sample_rate)
    monkeypatch.setattr(hum_melody.TorchCrepePitchExtractor, 'extract', observed)
    t = np.arange(8000)/16000
    a = (.2*np.sin(2*np.pi*220*t)).astype(np.float32)
    b = (.2*np.sin(2*np.pi*440*t)).astype(np.float32)
    first, _ = hum_melody.extract_melody(a)
    second, _ = hum_melody.extract_melody(b)
    restored, _ = hum_melody.extract_melody(a)
    assert {n.pitch for n in first} == {57}
    assert {n.pitch for n in second} == {69}
    assert restored == first
    assert len(calls) == 3
