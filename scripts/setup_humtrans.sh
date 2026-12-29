#!/bin/sh
set -eu

revision="c3c8504280cbdef0f00bb8119f16f034bea2bd9f"
root="${HUMTRANS_DATA_ROOT:-data/benchmarks/humtrans/source}"
base="https://huggingface.co/datasets/dadinghh2/HumTrans"

if [ "${HUMTRANS_ACCEPT_NONCOMMERCIAL_LICENSE:-}" != "1" ]; then
  printf '%s\n' "HumTrans is CC BY-NC 4.0. Set HUMTRANS_ACCEPT_NONCOMMERCIAL_LICENSE=1 after reviewing the terms." >&2
  exit 2
fi

mkdir -p "$root"
download() {
  name="$1"
  url="$2"
  if [ ! -f "$root/$name" ]; then
    curl --fail --location --continue-at - --output "$root/$name.part" "$url"
    mv "$root/$name.part" "$root/$name"
  fi
}

download "train_valid_test_keys.json" "$base/raw/$revision/train_valid_test_keys.json"
download "all_midi.zip" "$base/resolve/$revision/all_midi.zip?download=true"
download "all_wav.zip" "$base/resolve/$revision/all_wav.zip?download=true"

checksums="$root/checksums.sha256"
printf '%s  %s\n' \
  "dc3b3733fd5aeba16b935230036b9356c774d0ccb3fe12aa04ab91aa19855ab5" "$root/train_valid_test_keys.json" \
  "70577e9cca108b315df0348f9195891517434ccdc521a47714aa58dd629f1f43" "$root/all_midi.zip" \
  "ee2a9a4f24f8f988c55a17ee7fd55251be59d426d65b75ddd43a7571fcdab965" "$root/all_wav.zip" \
  > "$checksums"
shasum -a 256 -c "$checksums"

mkdir -p "$root/midi" "$root/audio"
unzip -q -o "$root/all_midi.zip" -d "$root/midi"
unzip -q -o "$root/all_wav.zip" -d "$root/audio"

docker compose run --rm backend python -m app.humtrans_benchmark validate
