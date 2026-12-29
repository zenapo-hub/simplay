import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import pretty_midi
import soundfile as sf
from basic_pitch.inference import predict

from app.config import MelodyConfig
from app.melody import clean_pitch_frames, track_pitch
from app.models import DetectedNote, MidiTranscription, TranscriptionResponse
from app.note_timeline import validate_monophonic_notes


class TranscriptionError(RuntimeError):
    pass


def _encode_midi(midi_data: pretty_midi.PrettyMIDI, path: Path, filename: str) -> MidiTranscription:
    midi_data.write(str(path))
    return MidiTranscription(
        midi_filename=filename,
        midi_base64=base64.b64encode(path.read_bytes()).decode("ascii"),
        notes=[],
    )


def _notes_to_midi(notes: list[DetectedNote]) -> pretty_midi.PrettyMIDI:
    validate_monophonic_notes(notes)
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    instrument = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Piano 1"))
    instrument.notes = [
        pretty_midi.Note(
            velocity=note.velocity,
            pitch=note.pitch,
            start=note.start_seconds,
            end=note.end_seconds,
        )
        for note in notes
    ]
    midi.instruments.append(instrument)
    return midi


def transcribe_audio(
    audio: bytes,
    suffix: str,
    config: MelodyConfig | None = None,
    normalized_output_path: Path | None = None,
) -> TranscriptionResponse:
    config = config or MelodyConfig.from_environment()
    with tempfile.TemporaryDirectory(prefix="myproducer-") as directory:
        workdir = Path(directory)
        input_path = workdir / f"source{suffix}"
        wav_path = workdir / "normalized.wav"
        decoded_path = workdir / "decoded.wav"
        basic_midi_path = workdir / "basic-pitch.mid"
        clean_midi_path = workdir / "clean-melody.mid"
        input_path.write_bytes(audio)

        try:
            conversion = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(input_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(config.sample_rate),
                    str(decoded_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired as exc:
            raise TranscriptionError("Audio conversion timed out") from exc
        if conversion.returncode != 0:
            detail = conversion.stderr.strip() or "Unknown FFmpeg error"
            raise TranscriptionError(f"Could not decode the recording: {detail}")

        samples, _ = librosa.load(decoded_path, sr=config.sample_rate, mono=True)
        source_rms = float(librosa.feature.rms(y=samples).mean()) if samples.size else 0
        normalized_samples = librosa.util.normalize(samples)
        sf.write(wav_path, normalized_samples, config.sample_rate, subtype="PCM_16")
        if normalized_output_path is not None:
            normalized_output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wav_path, normalized_output_path)

        try:
            _, basic_midi_data, basic_note_events = predict(str(wav_path))
        except Exception as exc:
            raise TranscriptionError("Basic Pitch could not transcribe the recording") from exc

        basic_notes = [
            DetectedNote(
                name=pretty_midi.note_number_to_name(pitch),
                pitch=pitch,
                start_seconds=max(0, round(start, 3)),
                end_seconds=max(0, round(end, 3)),
                duration_seconds=max(0, round(end - start, 3)),
                velocity=max(0, min(127, round(amplitude * 127))),
            )
            for start, end, pitch, amplitude, _pitch_bends in sorted(basic_note_events)
        ]
        basic_pitch = _encode_midi(basic_midi_data, basic_midi_path, "basic-pitch.mid")
        basic_pitch.notes = basic_notes

        pyin_frames = track_pitch(normalized_samples, config)
        clean_notes = clean_pitch_frames(pyin_frames, config)
        clean_melody = _encode_midi(_notes_to_midi(clean_notes), clean_midi_path, "clean-melody.mid")
        clean_melody.notes = clean_notes

        return TranscriptionResponse(
            basic_pitch=basic_pitch,
            pyin_frames=pyin_frames,
            clean_melody=clean_melody,
            settings=config.response_model(),
            source_rms=source_rms,
        )
