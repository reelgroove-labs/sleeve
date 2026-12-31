#!/bin/zsh
# Build the offline OCR worker from the official arm64 Node release and our lockfile.
set -euo pipefail
cd "${0:A:h}/.."
if (( $# != 1 )) || [[ "$1" != /* || -e "$1" || -L "$1" ]]; then
    print -u2 'Usage: zsh scripts/bundle-text-runtime.sh <new absolute path to TextRuntime>'
    exit 1
fi
destination=${1:A}
cache="$PWD/.build/text-dependencies"
mkdir -p "$cache"
stage=$(mktemp -d "$PWD/.build/text-runtime.XXXXXX")
trap 'rm -rf "$stage"' EXIT

version=v22.24.0
release="node-$version-darwin-arm64"
archive="$release.tar.gz"
digest=3c50870c74752340f1413be9b5005f1b1d71dbbe8e1a890a9425568614a75b5b
if [[ ! -f "$cache/$archive" ]]; then
    /usr/bin/curl -q -fsSL --retry 3 "https://nodejs.org/dist/$version/$archive" -o "$stage/input"
    printf '%s  %s\n' "$digest" "$stage/input" | /usr/bin/shasum -a 256 -c -
    mv "$stage/input" "$cache/$archive"
fi
printf '%s  %s\n' "$digest" "$cache/$archive" | /usr/bin/shasum -a 256 -c -
/usr/bin/tar -xzf "$cache/$archive" -C "$stage" "$release/bin/node" "$release/LICENSE" "$release/lib/node_modules/npm"
runtime="$stage/TextRuntime"
mkdir -p "$runtime" "$stage/home" "$stage/tmp"
cp "$stage/$release/bin/node" "$stage/$release/LICENSE" "$runtime/"
cp Resources/Tools/cd_ocr/{package.json,package-lock.json,vision-compatible.cjs,tesseract} "$runtime/"
# No machine-wide Node, npm configuration, per-user cache or install hooks.
(
    cd "$runtime"
    /usr/bin/env -i HOME="$stage/home" TMPDIR="$stage/tmp" PATH=/usr/bin:/bin \
        "$runtime/node" "$stage/$release/lib/node_modules/npm/bin/npm-cli.js" ci \
        --cache "$cache/npm" --prefer-offline --ignore-scripts --omit=dev \
        --no-audit --no-fund --no-bin-links --no-update-notifier
)
chmod 755 "$runtime/tesseract"
[[ -x "$runtime/node" && -s "$runtime/LICENSE" &&
   -s "$runtime/node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz" &&
   -s "$runtime/node_modules/tesseract.js-core/tesseract-core.wasm" ]]
mkdir -p "${destination:h}"
mv "$runtime" "$destination"
