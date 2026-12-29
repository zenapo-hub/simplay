# Clarified scope: recover chords already present in the recording

The user clarified that the missing chords are part of the source audio, not desired generated accompaniment. This requires polyphonic transcription; the monophonic pYIN/learned-note paths and subsequent single-melody reconstruction cannot preserve simultaneous source notes. Generated harmonization would not satisfy this requirement.

Ran the installed Basic Pitch model with defaults on the same saved 5.28-second original (`9d9a11f2-a076-4887-ad59-7dde1896b959`), with peak normalization and no monophonic filtering. It returned nine notes and no overlapping distinct pitches. This does not prove the recording has no chords: it may be a detector miss, or the saved clip may not be the recording the user means. Do not invent chord voices to make the output seem complete. Confirm source identity before making further changes.

Artifacts: `data/local-tests/polyphonic-recording-v1/run.py`, `notes.json`, `detected.mid`, `report.json`. Source SHA256: `5a10169421a122a28c0bda9ea820627cfc122f9a2e3793835de9da3f983aaeda`. Original input was mounted read-only and its hash verified unchanged. No generated chords, training, threshold tuning, or production changes.
