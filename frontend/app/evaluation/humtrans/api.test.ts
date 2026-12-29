import assert from "node:assert/strict";
import test from "node:test";

import {
  fetchHumtransCase,
  fetchHumtransCases,
  fetchHumtransAudit,
  fetchHumtransAuditCase,
  fetchHumtransAuditCorrelation,
  fetchHumtransSummary,
  humtransAudioUrl,
  saveHumtransAuditJudgments,
} from "./api.ts";

function response(body: unknown): Response {
  return { ok: true, json: async () => body } as Response;
}

test("uses validation-only read endpoints and server-side failure filters", async () => {
  const urls: string[] = [];
  const mockFetch = (async (input: string | URL | Request) => {
    urls.push(String(input));
    return response(String(input).endsWith("/summary") ? { groups: {} } : { items: [{ key: "valid-001" }] });
  }) as typeof fetch;

  await fetchHumtransSummary(mockFetch);
  const cases = await fetchHumtransCases({ pipeline: "crepe", failure: "missing", sort: "worst_f1" }, mockFetch);

  assert.equal(cases.cases[0]?.key, "valid-001");
  assert.match(urls[0], /\/evaluation\/humtrans\/summary$/);
  assert.match(urls[1], /split=VALID/);
  assert.match(urls[1], /pipeline=crepe/);
  assert.match(urls[1], /failure_bucket=missing/);
  assert.match(urls[1], /sort_metric=notes\.onset_pitch\.f1/);
  assert.doesNotMatch(urls[1], /TEST/);
});

test("encodes selected keys for detail and original audio", async () => {
  let requested = "";
  const detail = await fetchHumtransCase("valid 01", (async (input: string | URL | Request) => {
    requested = String(input);
    return response({ key: "valid 01", split: "VALID" });
  }) as typeof fetch);

  assert.equal(detail.key, "valid 01");
  assert.match(requested, /\/cases\/VALID\/valid%2001$/);
  assert.match(humtransAudioUrl(detail.key), /\/cases\/VALID\/valid%2001\/audio$/);
});

test("preserves evaluation-only alignment evidence from summary and case records", async () => {
  const summary = await fetchHumtransSummary((async () => response({
    pipelines: {
      pyin: {
        alignment: { metrics: { raw: { onset_pitch: { f1: 0.4 } }, aligned: { onset_pitch: { f1: 0.8 } } } },
      },
    },
  })) as typeof fetch);
  const detail = await fetchHumtransCase("valid-001", (async () => response({
    key: "valid-001",
    alignment: { reference_shift_seconds: -0.125, audio_activity_onset_seconds: 0.25 },
  })) as typeof fetch);

  assert.ok(summary.pipelines && !Array.isArray(summary.pipelines));
  assert.equal(summary.pipelines.pyin?.alignment?.metrics?.aligned?.onset_pitch?.f1, 0.8);
  assert.equal(detail.alignment?.reference_shift_seconds, -0.125);
  assert.equal(detail.alignment?.audio_activity_onset_seconds, 0.25);
});

test("uses the focused audit endpoints and saves all three independent judgments", async () => {
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  const mockFetch = (async (input: string | URL | Request, init?: RequestInit) => {
    requests.push({ url: String(input), init });
    return response({ cases: [{ key: "audit 01" }], judgments: { alignment: "ALIGNMENT GOOD", melodies: { pyin: "GOOD", crepe: "BAD" } } });
  }) as typeof fetch;

  const manifest = await fetchHumtransAudit(mockFetch);
  await fetchHumtransAuditCase("audit 01", mockFetch);
  await saveHumtransAuditJudgments("audit 01", { alignment: "ALIGNMENT GOOD", melodies: { pyin: "GOOD", crepe: "BAD" }, notes: "clear" }, mockFetch);
  await fetchHumtransAuditCorrelation(mockFetch);

  assert.equal(manifest.cases[0]?.key, "audit 01");
  assert.match(requests[0].url, /\/evaluation\/humtrans\/audit$/);
  assert.match(requests[1].url, /\/audit\/audit%2001$/);
  assert.equal(requests[2].init?.method, "PUT");
  assert.deepEqual(JSON.parse(String(requests[2].init?.body)), { alignment: "ALIGNMENT GOOD", melodies: { pyin: "GOOD", crepe: "BAD" }, notes: "clear" });
  assert.match(requests[3].url, /\/audit\/correlation$/);
});
