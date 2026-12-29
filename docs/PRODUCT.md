# MyProducer Product

## Vision

A user hums or sings a melody in the browser. MyProducer understands and preserves that melody, then helps the user develop it into music through harmonization, accompaniment, arrangement, and producer-style conversational editing.

## Central Principle

**THE USER'S MELODY MUST REMAIN THE USER'S MELODY.**

AI may clean transcription artifacts and build musical context around the melody. It must not casually rewrite the user's contour, rhythm, phrasing, or note intent. Any deliberate melodic transformation should be explicit and reversible.

## Product Direction

- Browser-first capture with immediate audible feedback.
- Evidence-driven audio and music processing rather than opaque quality claims.
- Reproducible local evaluation for R&D decisions.
- Progressive musical assistance that preserves user control.

## POC Roadmap

1. **POC #1: Hum to Clean Melody.** Capture a monophonic hum, extract pYIN pitch and onset/energy evidence, clean it into notes, and produce faithful playback/MIDI.
2. **POC #2: Harmonization.** Generate compatible harmonic options around the preserved melody without rewriting it.
3. **POC #3: Accompaniment.** Add rhythm-section and supporting-instrument parts that follow the melody and selected harmony.
4. **POC #4: Arrangement and producer interaction.** Support structure, instrumentation, revisions, and conversational producer-style editing with explicit user control.

Each POC advances only after its documented validation gate passes.
