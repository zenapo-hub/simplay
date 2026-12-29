"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";

import { RecordingAccount } from "../recording-account";
import { loadPianoSamples, pianoPlan, schedulePiano } from "../audio/sampled-piano";
import { loadLatestHumSong, transcribeHumSong, type HumSongTranscription } from "./api";


type RecordingChord = { start_seconds: number; end_seconds: number; chord: string };
const pitchClasses = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function pianoChordNotes(segments: RecordingChord[]) {
  return segments.flatMap(({ chord, start_seconds, end_seconds }) => {
    const minor = chord.endsWith("m");
    const root = pitchClasses.indexOf(minor ? chord.slice(0, -1) : chord);
    if (root < 0) return [];
    return [0, minor ? 3 : 4, 7].map(interval => ({
      pitch: 48 + root + interval, start_seconds, end_seconds,
      duration_seconds: end_seconds - start_seconds, velocity: 48,
    }));
  });
}

type Transcription = HumSongTranscription;
type Status = "ready" | "requesting" | "recording" | "processing" | "result" | "error";

function recorderMimeType(): string | undefined {
  return ["audio/webm;codecs=opus", "audio/mp4"].find(
    (candidate) => MediaRecorder.isTypeSupported(candidate),
  );
}

function extensionForMimeType(mimeType: string): string {
  if (mimeType.includes("mp4")) return "m4a";
  return "webm";
}

export default function HumSongPage() {
  return <Suspense fallback={<p>Loading recorder…</p>}><RecordingAccount>
    {(fetcher, privateRecording) => <HumRecorder fetcher={fetcher} privateRecording={privateRecording} />}
  </RecordingAccount></Suspense>;
}

function HumRecorder({ fetcher, privateRecording }: { fetcher: typeof fetch; privateRecording: boolean }) {
  const params = useSearchParams();
  const [majorTonic, setMajorTonic] = useState(params.get("key") ?? "");
  const [writtenNotes, setWrittenNotes] = useState(params.get("notes")?.slice(0, 4096) ?? "");
  const [status, setStatus] = useState<Status>("ready");
  const [result, setResult] = useState<Transcription | null>(null);
  const [originalFilename, setOriginalFilename] = useState("original-hum.webm");
  const [recordingUrl, setRecordingUrl] = useState<string | null>(null);
  const [withAccompaniment, setWithAccompaniment] = useState(false);
  const [chords, setChords] = useState<RecordingChord[] | null>(null);
  const [chordError, setChordError] = useState("");
  const chordRequest = useRef<AbortController | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackMode, setPlaybackMode] = useState("melody");
  const [followSungPitch, setFollowSungPitch] = useState(false);
  const [pianoLoading, setPianoLoading] = useState(false);
  const blobRef = useRef<Blob | null>(null);
  const sessionRef = useRef(0);
  const [requestIdCopied, setRequestIdCopied] = useState(false);
  const [error, setError] = useState("");
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const recordingStartRef = useRef(0);
  const audioContextRef = useRef<AudioContext | null>(null);
  const sourcesRef = useRef<AudioScheduledSourceNode[]>([]);
  const playbackTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (status !== "recording") return;
    const timer = window.setInterval(() => {
      const elapsed = Math.floor((Date.now() - recordingStartRef.current) / 1000);
      setElapsedSeconds(elapsed);
      if (elapsed >= 60 && recorderRef.current?.state === "recording") recorderRef.current.stop();
    }, 250);
    return () => window.clearInterval(timer);
  }, [status]);

  function stopPlayback() {
    sourcesRef.current.forEach((source) => {
      try {
        source.stop();
      } catch {
        // Sources may already have reached their scheduled end.
      }
    });
    sourcesRef.current = [];
    if (playbackTimerRef.current) window.clearTimeout(playbackTimerRef.current);
    if (audioContextRef.current) void audioContextRef.current.close();
    audioContextRef.current = null;
    setIsPlaying(false);
    setPianoLoading(false);
  }

  useEffect(() => () => {
    chordRequest.current?.abort();
    sessionRef.current += 1;
    const recorder = recorderRef.current;
    if (recorder) {
      recorder.onstop = null;
      if (recorder.state === "recording") recorder.stop();
      recorder.stream.getTracks().forEach(track => track.stop());
    }
    stopPlayback();
  }, []);

  useEffect(() => () => { if (recordingUrl) URL.revokeObjectURL(recordingUrl); }, [recordingUrl]);

  function resetSession() {
    chordRequest.current?.abort();
    sessionRef.current += 1;
    setWithAccompaniment(false);
    setChords(null);
    setChordError("");
    blobRef.current = null;
    setPianoLoading(false);
    recorderRef.current?.stream.getTracks().forEach((track) => track.stop());
    recorderRef.current = null;
    stopPlayback();
    if (recordingUrl) URL.revokeObjectURL(recordingUrl);
    setRecordingUrl(null);
    setResult(null);
    setRequestIdCopied(false);
    setElapsedSeconds(0);
    setError("");
    setStatus("ready");
  }

  async function analyzeChords(recording: Blob, filename: string) {
    chordRequest.current?.abort();
    const controller = new AbortController();
    chordRequest.current = controller;
    setChordError("");
    const form = new FormData();
    form.append("audio", recording, filename);
    try {
      const response = await fetcher("/api/chords/analyze-file?detailed=true&reduce_hum=true", {
        method: "POST", body: form, signal: controller.signal,
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail?.message || "Chord analysis failed.");
      if (!controller.signal.aborted) setChords(body.segments);
    } catch (failure) {
      if (!controller.signal.aborted) setChordError(failure instanceof Error ? failure.message : "Chord analysis failed.");
    }
  }

  async function transcribe(recording: Blob, automatically = false) {
    const session = sessionRef.current;
    blobRef.current = recording;
    const filename = recording instanceof File ? recording.name : `original-hum.${extensionForMimeType(recording.type)}`;
    setOriginalFilename(filename);
    setStatus("processing");
    try {
      const body = await transcribeHumSong(recording, filename, fetcher, automatically ? "" : writtenNotes, automatically ? "" : majorTonic);
      if (session !== sessionRef.current) return;
      setResult(body);
      setStatus("result");
    } catch (transcriptionError) {
      if (session !== sessionRef.current) return;
      setError(transcriptionError instanceof Error ? transcriptionError.message : "We could not create your melody.");
      setStatus("error");
    }
  }

  async function reopenLatest(reprocess = false) {
    resetSession();
    const session = sessionRef.current;
    setStatus("processing");
    try {
      const { file: recording, transcription } = await loadLatestHumSong(fetcher, !reprocess);
      if (session !== sessionRef.current) return;
      setRecordingUrl(URL.createObjectURL(recording));
      if (transcription) {
        blobRef.current = recording;
        setOriginalFilename(recording.name);
        setResult(transcription);
        setStatus("result");
      } else {
        setWrittenNotes("");
        setMajorTonic("");
        setFollowSungPitch(false);
        await transcribe(recording, true);
      }
    } catch (failure) {
      if (session !== sessionRef.current) return;
      setError(failure instanceof Error ? failure.message : "The saved recording could not be opened.");
      setStatus("error");
    }
  }

  async function deleteRecording() {
    if (privateRecording && result) {
      const session = sessionRef.current;
      try {
        const response = await fetcher(`/api/hum-song/recordings/${encodeURIComponent(result.request_id)}`, { method: "DELETE" });
        if (session !== sessionRef.current) return;
        if (!response.ok && response.status !== 404) throw new Error();
      } catch {
        if (session === sessionRef.current) setError("The recording could not be deleted. Try again.");
        return;
      }
    }
    resetSession();
  }

  async function startRecording() {
    resetSession();
    const session = sessionRef.current;
    setStatus("requesting");
    let stream: MediaStream | null = null;
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        setError("Recording is unavailable in this browser. Open this page directly in Chrome or Safari using localhost or HTTPS, or upload an audio file below.");
        setStatus("error");
        return;
      }
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (session !== sessionRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const mimeType = recorderMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      chunksRef.current = [];
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        stream?.getTracks().forEach((track) => track.stop());
        const recording = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        setRecordingUrl(URL.createObjectURL(recording));
        void transcribe(recording);
      };
      recorder.start();
      recordingStartRef.current = Date.now();
      setElapsedSeconds(0);
      setStatus("recording");
    } catch (recordingError) {
      stream?.getTracks().forEach((track) => track.stop());
      if (session !== sessionRef.current) return;
      const name = recordingError instanceof Error ? recordingError.name : "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        setError("Microphone access is blocked. Allow the microphone for this site in your browser settings. On Mac, also check System Settings → Privacy & Security → Microphone for your browser. If you opened this in an embedded preview, try the page directly in Chrome or Safari. Then retry recording, or upload an audio file below.");
      } else if (name === "NotFoundError") {
        setError("No microphone was found. Connect a microphone and retry, or upload an audio file below.");
      } else if (name === "NotReadableError") {
        setError("The microphone could not be opened. Check whether another app is using it, then retry, or upload an audio file below.");
      } else {
        setError("Recording could not be started. Check your browser's microphone access and retry, or upload an audio file below.");
      }
      setStatus("error");
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  }

  async function copyRequestId() {
    await navigator.clipboard.writeText(result?.request_id ?? "");
    setRequestIdCopied(true);
  }

  async function playMelody() {
    if (!result) return;
    if (isPlaying && playbackMode === "melody") {
      stopPlayback();
      return;
    }
    stopPlayback();
    const context = new AudioContext();
    audioContextRef.current = context;
    setPianoLoading(true);
    setError("");
    try {
      await context.resume();
      const plan = [...pianoPlan(result.clean_melody.notes, followSungPitch ? result.pitch_contour : undefined), ...pianoPlan(pianoChordNotes(chords ?? []))];
      const samples = await loadPianoSamples(context, plan);
      if (audioContextRef.current !== context) return;
      setPianoLoading(false);
      setPlaybackMode("melody");
      const playback = schedulePiano(context, plan, samples, context.currentTime + 0.08);
      sourcesRef.current = playback.sources;
      setIsPlaying(true);
      playbackTimerRef.current = window.setTimeout(() => stopPlayback(), (playback.durationSeconds + 0.2) * 1000);
    } catch {
      if (audioContextRef.current === context) {
        stopPlayback();
        setError("Piano playback could not be loaded. Please retry; your original hum is still available.");
      }
    }
  }

  async function playOriginal() {
    const blob = blobRef.current;
    if (!blob) return;
    const mode = "hum";
    if (isPlaying && playbackMode === mode) { stopPlayback(); return; }
    stopPlayback();
    const context = new AudioContext();
    audioContextRef.current = context;
    try {
      await context.resume();
      const buffer = await context.decodeAudioData(await blob.arrayBuffer());
      if (audioContextRef.current !== context) return;
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      const startAt = context.currentTime + 0.08;
      sourcesRef.current = [source];
      source.onended = () => { if (audioContextRef.current === context) stopPlayback(); };
      source.start(startAt);
      setPlaybackMode(mode);
      setIsPlaying(true);
    } catch {
      if (audioContextRef.current === context) { stopPlayback(); setError("This browser could not play your recording."); }
    }
  }

  const duration = `${String(Math.floor(elapsedSeconds / 60)).padStart(2, "0")}:${String(elapsedSeconds % 60).padStart(2, "0")}`;

  return (
    <main className="hum-song-page">
      <section className="hum-song-card" aria-live="polite">
        <h1>Hum. Listen. Keep it.</h1>
        <p className="hum-song-intro">Hum or upload a melody. Compare your original recording with the same detected melody played on a sampled grand piano.</p>

        {status === "ready" || status === "error" || status === "requesting" ? (
          <div className="hum-song-ready">
            <button className="record-button" onClick={() => void startRecording()} disabled={status === "requesting"}>
              <span aria-hidden="true">●</span>
              {status === "requesting" ? "Waiting for microphone…" : "Start Recording"}
            </button>
            {status === "requesting" ? (
              <>
                <p role="status">Choose Allow in your browser’s microphone prompt. If you don’t see it, check the site permissions beside the address bar.</p>
                <button className="secondary" onClick={resetSession}>Cancel</button>
              </>
            ) : <p>Hum a single melody, up to 60 seconds, or use an existing recording.</p>}
            <label>Written melody (optional)
              <textarea value={writtenNotes} maxLength={4096} placeholder="G E E, F D D"
                onChange={event => setWrittenNotes(event.target.value)} />
            </label>
            {!writtenNotes.trim() && <label>Piano key
              <select value={majorTonic} onChange={event => setMajorTonic(event.target.value)}>
                <option value="">Automatic piano</option>
                <option value="as_hummed">As hummed</option>
                {pitchClasses.map((key, index) => <option key={key} value={index}>{key} major</option>)}
              </select>
            </label>}
            <button className="secondary" onClick={() => void reopenLatest()}>Open last result</button>
            <button className="secondary" onClick={() => void reopenLatest(true)}>Reprocess last hum automatically</button>
            <label>Upload audio <input type="file" accept="audio/*" onChange={event => {
              const file = event.target.files?.[0];
              if (!file) return;
              resetSession();
              setRecordingUrl(URL.createObjectURL(file));
              void transcribe(file);
              event.target.value = "";
            }} /></label>
            {error && <p className="hum-song-error" role="alert">{error}</p>}
          </div>
        ) : null}

        {status === "recording" ? (
          <div className="hum-song-recording">
            <p><span aria-hidden="true">●</span> Recording... {duration}</p>
            <button className="stop-recording" onClick={stopRecording}>Stop</button>
          </div>
        ) : null}

        {status === "processing" ? (
          <div className="hum-song-processing"><i aria-hidden="true" /><p>Creating your melody... This may take a few seconds.</p></div>
        ) : null}

        {recordingUrl && (
          <label><input type="checkbox" checked={withAccompaniment} onChange={event => {
            const enabled = event.target.checked;
            stopPlayback();
            setWithAccompaniment(enabled);
            if (enabled && blobRef.current) {
              void analyzeChords(blobRef.current, originalFilename);
            } else {
              chordRequest.current?.abort();
              setChords(null);
              setChordError("");
            }
          }} /> My recording includes instrumental accompaniment</label>
        )}
        {recordingUrl && withAccompaniment && (
          <section aria-label="Recording chord timeline">
            <h2>Chords in your recording</h2>
            {chordError ? <p>{chordError} <button onClick={() => { if (blobRef.current) void analyzeChords(blobRef.current, originalFilename); }}>Retry chord analysis</button></p>
              : chords ? <>
                <p>{chords.some(segment => segment.chord !== "Unclear")
                  ? "Estimated major and minor chords. Unclear passages have too little evidence for a chord label."
                  : "No clear major or minor chords were detected. A single hummed note can fit several chords."}</p>
                <ol>{chords.map(segment => <li key={segment.start_seconds}>
                  {segment.start_seconds.toFixed(1)}–{segment.end_seconds.toFixed(1)} s · <strong>{segment.chord}</strong>
                </li>)}</ol>
              </> : <p>Checking the original audio for chord changes…</p>}
          </section>
        )}
        {status === "result" && result ? (
          <div className="hum-song-result">
            <p className="result-label">Original vs piano</p>
            <div className="melody-visual" aria-hidden="true">
              {result.clean_melody.notes.slice(0, 18).map((note, index) => <i key={`${note.start_seconds}-${index}`} style={{ height: `${28 + (note.pitch % 7) * 9}%` }} />)}
            </div>
            <p className="note-count">{result.clean_melody.notes.length ? `${result.clean_melody.notes.length} notes, ready to play` : "No clear notes were found. Try a slower hum."}</p>
            {result.piano_arrangement && <p>Piano and MIDI use {pitchClasses[result.piano_arrangement.tonic]} major{result.piano_arrangement.octave_shift === 1 ? ", one octave above your hum" : ""}.</p>}
            {result.score_status === "tuning_adjusted" && <p>Piano and MIDI use the tuning estimated across your hum.</p>}
            {result.score_status === "key_only" && <p>Piano and MIDI use the pitches estimated from your hum in the selected major key.</p>}
            {result.score_status === "matched" && <p>Piano and MIDI use your written pitches with the timing of your hum.</p>}
            {result.score_status === "count_mismatch" && <p>The number of strikes differs from your written melody. Piano and MIDI use the detected notes.</p>}
            {result.score_status === "pitch_mismatch" && <p>The detected pitch pattern differs from your written melody. Piano and MIDI use the detected notes.</p>}
            {result.clean_melody.notes.length > 0 && <details>
              <summary>Piano notes and timing</summary>
              <ol>{result.clean_melody.notes.map((note, index) => (
                <li key={index}>{note.start_seconds.toFixed(2)}–{note.end_seconds.toFixed(2)} s · <strong>{pitchClasses[note.pitch % 12]}{Math.floor(note.pitch / 12) - 1}</strong></li>
              ))}</ol>
            </details>}
            {!!result.pitch_contour?.length && <label>
              <input type="checkbox" checked={followSungPitch} onChange={event => {
                stopPlayback();
                setFollowSungPitch(event.target.checked);
              }} /> Follow sung pitch on piano
            </label>}
            <div className="request-id">
              <span>Request ID:</span>
              <code>{result.request_id}</code>
              <button onClick={() => void copyRequestId()}>{requestIdCopied ? "Copied" : "Copy"}</button>
            </div>
            <div className="result-actions">
              <button className="secondary" onClick={() => void playOriginal()}>{isPlaying && playbackMode === "hum" ? "Stop original" : "Play original hum"}</button>
              <button className="play-melody" onClick={() => void playMelody()} disabled={pianoLoading || (withAccompaniment && !chords && !chordError) || (!result.clean_melody.notes.length && !pianoChordNotes(chords ?? []).length)}>{pianoLoading ? "Loading piano..." : isPlaying && playbackMode === "melody" ? "Stop piano" : chords?.some(segment => segment.chord !== "Unclear") ? "Play piano with chords" : "Play piano"}</button>
              <a className="save-melody" href={`data:audio/midi;base64,${result.clean_melody.midi_base64}`} download={result.clean_melody.midi_filename}>Save melody MIDI</a>
              <button className="delete-melody" onClick={() => void deleteRecording()}>Delete</button>
            </div>
            {!result.piano_arrangement && result.score_status !== "tuning_adjusted" && result.score_status !== "matched" && result.score_status !== "key_only" && <p className="note-count">MIDI uses the detected piano keys.</p>}
            <small>Piano samples: Alexander Holm · <a href="/audio/piano/ATTRIBUTION.txt">Salamander Grand Piano credits</a></small>
            {error && <p role="alert">{error}</p>}
            <button className="record-again" onClick={resetSession}>Record Again</button>
          </div>
        ) : null}
        {recordingUrl && status !== "recording" && <div className="result-actions">
          {status !== "result" && <button className="secondary" onClick={() => void playOriginal()}>{isPlaying && playbackMode === "hum" ? "Stop original" : "Play original hum"}</button>}
          <a className="save-melody" href={recordingUrl} download={originalFilename}>Save original audio</a>
        </div>}
      </section>
    </main>
  );
}
