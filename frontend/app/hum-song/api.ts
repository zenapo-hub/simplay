import type { SungPitch } from "../audio/sampled-piano";

export type HumSongNote = {
  pitch: number;
  start_seconds: number;
  end_seconds: number;
  duration_seconds: number;
  velocity: number;
};

export type HumSongTranscription = {
  piano_arrangement?: { tonic: number; octave_shift: number } | null;
  score_status?: "auto_tuned" | "tuning_adjusted" | "matched" | "key_only" | "automatic" | "count_mismatch" | "pitch_mismatch";
  pitch_contour?: SungPitch[];
  clean_melody: {
    midi_filename: string;
    midi_base64: string;
    notes: HumSongNote[];
  };
  model_version: string;
  request_id: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function transcribeHumSong(
  recording: Blob,
  filename: string,
  fetcher: typeof fetch = fetch,
  writtenNotes = "",
  majorTonic = "",
): Promise<HumSongTranscription> {
  const form = new FormData();
  form.append("audio", recording, filename);
  if (writtenNotes.trim()) form.append("written_notes", writtenNotes);
  else if (majorTonic === "as_hummed") form.append("as_hummed", "true");
  else if (majorTonic) form.append("major_tonic", majorTonic);
  const response = await fetcher(`${API_URL}/hum-song/transcribe`, { method: "POST", body: form });
  const body = await response.json() as HumSongTranscription | { detail?: string };
  if (!response.ok) throw new Error("detail" in body && typeof body.detail === "string" ? body.detail : "We could not create your melody.");
  return body as HumSongTranscription;
}

export type HumSongHarmony = {
  options: {
    id: string;
    name: string;
    chords: { label: string; start_seconds: number; end_seconds: number; pitches: number[] }[];
  }[];
};

export async function harmonizeHumSong(notes: HumSongNote[], fetcher: typeof fetch = fetch): Promise<HumSongHarmony> {
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const response = await fetcher(`${API_URL}/harmonize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ notes: notes.map(note => ({ ...note, name: `${names[note.pitch % 12]}${Math.floor(note.pitch / 12) - 1}` })) }),
  });
  if (!response.ok) throw new Error("Accompaniment could not be created. You can still play your original hum.");
  return await response.json() as HumSongHarmony;
}

export async function loadLatestHumSong(fetcher: typeof fetch = fetch, savedResult = false) {
  const latest = await fetcher(`${API_URL}/hum-song/latest`, { cache: "no-store" });
  if (latest.status === 404) throw new Error("No saved recording is available. Record or upload a melody.");
  if (!latest.ok) throw new Error("Your saved recording could not be loaded. Try again.");
  const info = await latest.json() as { recording_id: string; filename: string };
  const path = `${API_URL}/hum-song/recordings/${encodeURIComponent(info.recording_id)}`;
  const [audio, result] = await Promise.all([
    fetcher(`${path}/audio`),
    savedResult ? fetcher(`${path}/result`) : null,
  ]);
  if (!audio.ok) throw new Error("The saved recording could not be opened.");
  if (result && !result.ok) throw new Error("The saved piano result could not be opened.");
  const file = new File([await audio.blob()], info.filename, { type: audio.headers.get("content-type") ?? "audio/webm" });
  return { file, transcription: result ? await result.json() as HumSongTranscription : null };
}
