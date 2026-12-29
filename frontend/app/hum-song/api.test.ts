import assert from "node:assert/strict";
import test from "node:test";

import { transcribeHumSong } from "./api.ts";

test("posts recordings to the Hum Song learned-transcription endpoint", async () => {
  let requested = "";
  let request: RequestInit | undefined;
  const result = await transcribeHumSong(new Blob(["hum"], { type: "audio/webm" }), "recording.webm", (async (url: string | URL | Request, init?: RequestInit) => {
    requested = String(url);
    request = init;
    return { ok: true, json: async () => ({ clean_melody: { midi_filename: "hum-song.mid", midi_base64: "TVRoZA==", notes: [] }, model_version: "melody-transcriber/1", request_id: "12544ced-bc4e-457b-ad76-59ef32380489" }) } as Response;
  }) as typeof fetch);

  assert.match(requested, /\/hum-song\/transcribe$/);
  assert.equal(request?.method, "POST");
  assert.ok(request?.body instanceof FormData);
  assert.equal(result.model_version, "melody-transcriber/1");
  assert.equal(result.request_id, "12544ced-bc4e-457b-ad76-59ef32380489");
});

test("harmony request preserves performed timing and supplies required note names", async () => {
  const { harmonizeHumSong } = await import("./api.ts");
  const notes = [{ pitch: 60, start_seconds: 1.2, end_seconds: 2, duration_seconds: 0.8, velocity: 90 }];
  await harmonizeHumSong(notes, async (url, init) => {
    assert.match(String(url), /\/harmonize$/);
    assert.deepEqual(JSON.parse(String(init?.body)).notes, [{ ...notes[0], name: "C4" }]);
    return { ok: true, json: async () => ({ options: [] }) } as Response;
  });
});
