"use client";

import { useEffect, useState } from "react";

import { RecordingAccount } from "../recording-account";

type ChordSegment = {
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  chord: string;
  is_short_terminal_segment: boolean;
};

type ChordAnalysis = {
  filename: string;
  title?: string;
  duration_seconds: number;
  detected_key: string;
  key_display_label: string;
  analysis_window_seconds: number;
  segments: ChordSegment[];
  audio_url?: string;
};

type Status = "ready" | "loading" | "result" | "error";

function timestamp(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(whole / 60)).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}`;
}

export default function ChordsPage() {
  return <RecordingAccount>{fetcher => <ChordAnalyzer fetcher={fetcher} />}</RecordingAccount>;
}

function ChordAnalyzer({ fetcher }: { fetcher: typeof fetch }) {
  const [status, setStatus] = useState<Status>("ready");
  const [analysis, setAnalysis] = useState<ChordAnalysis | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);

  useEffect(() => () => {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
  }, [audioUrl]);

  async function analyzeFile() {
    if (!audioFile) return;
    setStatus("loading");
    const form = new FormData();
    form.append("audio", audioFile);
    try {
      const response = await fetcher("/api/chords/analyze-file", { method: "POST", body: form });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error("analysis failed");
      setAnalysis(body as ChordAnalysis);
      setStatus("result");
    } catch {
      setStatus("error");
    }
  }

  function reset() {
    setAnalysis(null);
    setAudioFile(null);
    setAudioUrl(null);
    setStatus("ready");
  }

  function selectAudioFile(file: File | null) {
    setAudioFile(file);
    if (status === "error") setStatus("ready");
    setAudioUrl(file ? URL.createObjectURL(file) : null);
  }

  function saveChords() {
    if (!analysis) return;
    const content = [
      analysis.title ?? "Simplay chord progression",
      `Key: ${analysis.key_display_label}`,
      `Duration: ${timestamp(analysis.duration_seconds)}`,
      "",
      ...analysis.segments.map((segment) => `${timestamp(segment.start_seconds)}  ${segment.chord}`),
    ].join("\n");
    const href = URL.createObjectURL(new Blob([content], { type: "text/plain" }));
    const link = document.createElement("a");
    link.href = href;
    link.download = "simplay-chords.txt";
    link.click();
    URL.revokeObjectURL(href);
  }

  function exportAnalysis() {
    if (!analysis) return;
    const href = URL.createObjectURL(new Blob([JSON.stringify(analysis, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = href;
    link.download = `${analysis.title ?? "simplay-chords"}-analysis.json`;
    link.click();
    URL.revokeObjectURL(href);
  }

  return (
    <main className="chords-product">
      <section className="chords-card" aria-live="polite">
        <h1>Get Chords</h1>
        <p className="chords-intro">Choose an audio file and Simplay will map the chords across the full track.</p>

        {status !== "result" ? (
          <section className="chords-upload chords-upload-primary">
              <p>Analyze an audio file</p>
              <input id="chord-audio" className="chords-file-input" type="file" accept="audio/wav,audio/mpeg,audio/mp4,video/mp4,audio/ogg,audio/webm" onChange={(event) => selectAudioFile(event.target.files?.[0] ?? null)} disabled={status === "loading"} />
              <label className="choose-audio" htmlFor="chord-audio">Choose Audio File</label>
              {audioFile ? <span className="selected-audio">{audioFile.name}</span> : null}
              <button type="button" onClick={() => void analyzeFile()} disabled={!audioFile || status === "loading"}>Analyze Audio</button>
              {status === "error" ? <p className="chords-error" role="alert"><strong>We couldn&apos;t analyze this audio file.</strong><span>Choose a supported audio file and try again.</span></p> : null}
          </section>
        ) : null}

        {status === "loading" ? <div className="chords-loading"><i aria-hidden="true" /><p>Analyzing your audio...</p></div> : null}

        {analysis ? (
          <section className="chords-result">
            <div className="chords-result-heading">
              <div><p className="result-label">{analysis.title ?? "Your Song"}</p><h2>{analysis.key_display_label}</h2></div>
              <span>{timestamp(analysis.duration_seconds)}</span>
            </div>
            {audioUrl || analysis.audio_url ? <audio className="chords-player" controls src={audioUrl ?? analysis.audio_url}>Audio playback is not available in this browser.</audio> : null}
            <div className="chord-timeline" aria-label="Chord timeline">
              {analysis.segments.map((segment, index) => <div key={`${segment.start_seconds}-${index}`}><time>{timestamp(segment.start_seconds)}</time><strong>{segment.chord}</strong></div>)}
            </div>
            <div className="chords-actions">
              <button onClick={reset}>Analyze Another Song</button>
              <button onClick={saveChords}>Save Chords</button>
              {process.env.NODE_ENV === "development" ? <button onClick={exportAnalysis}>Export Analysis JSON</button> : null}
            </div>
          </section>
        ) : null}
      </section>
    </main>
  );
}
