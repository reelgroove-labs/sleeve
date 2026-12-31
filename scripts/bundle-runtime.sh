#!/bin/zsh
# Build the app's offline interpreter and image libraries without using a host Python.
set -euo pipefail
cd "${0:A:h}/.."
destination=${1:A}
[[ ! -e "$destination" ]] || { print -u2 "Runtime destination already exists: $destination"; exit 1; }
cache="$PWD/.build/image-dependencies"
mkdir -p "$cache" "${destination:h}"
stage=$(mktemp -d "$PWD/.build/runtime.XXXXXX")
trap 'rm -rf "$stage"' EXIT
version=20261215
archive="cpython-3.11.18+${version}-aarch64-apple-darwin-install_only_stripped.tar.gz"
digest=4532afc17efb9c01267f8ff8e691b5cbd7479e5dfa77c8987043c8d6124af2c8
if [[ ! -f "$cache/$archive" ]]; then
    /usr/bin/curl -fsSL --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/$version/${archive/+/%2B}" -o "$stage/input"
    printf '%s  %s\n' "$digest" "$stage/input" | /usr/bin/shasum -a 256 -c -
    mv "$stage/input" "$cache/$archive"
fi
printf '%s  %s\n' "$digest" "$cache/$archive" | /usr/bin/shasum -a 256 -c -
/usr/bin/tar -xzf "$cache/$archive" -C "$stage"
python="$stage/python/bin/python3.11"
runtime="$stage/ImageRuntime"
lib=lib/python3.11
mkdir -p "$runtime/bin" "$runtime/$lib"
cp "$python" "$runtime/bin/"
# Keep the standard library and licenses. No user site, installer or Tk runtime.
/usr/bin/rsync -a --exclude site-packages --exclude __pycache__ --exclude ensurepip --exclude tkinter --exclude idlelib --exclude '_tkinter*' "$stage/python/$lib/" "$runtime/$lib/"
wheel_args=(--only-binary=:all: --no-deps --require-hashes -r requirements.txt)
pip=("$python" -IBm pip --isolated --disable-pip-version-check)
if ! "${pip[@]}" download --no-index --find-links "$cache" "${wheel_args[@]}" -d "$stage/wheels" >"$stage/offline.log" 2>&1; then
    "${pip[@]}" download "${wheel_args[@]}" -d "$cache"
fi
"${pip[@]}" install --target "$runtime/$lib/site-packages" --no-compile --no-index --find-links "$cache" "${wheel_args[@]}"
rm -rf "$runtime/$lib/site-packages/bin"
# One NumPy wheel ships a cached file, even when pip runs without compilation.
find "$runtime" -type f -name '*.pyc' -delete
"$runtime/bin/python3.11" -IB scripts/verify-runtime.py
mv "$runtime" "$destination"
