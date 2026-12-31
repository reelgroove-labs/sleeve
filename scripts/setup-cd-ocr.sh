#!/bin/zsh
# Compatibility entry point for older download instructions.
set -eu
cd "${0:A:h}/.."
app="$PWD/Sleeve.app"
[[ -d "$app" ]] || app=/Applications/Sleeve.app
resources="$app/Contents/Resources"
python="$resources/ImageRuntime/bin/python3.11"
if [[ ! -x "$python" || ! -x "$resources/TextRuntime/node" ]]; then
    print -u2 'Open the full Sleeve download and move Sleeve.app to Applications. Text recognition is included.'
    exit 1
fi
"$python" -IB scripts/verify-text-runtime.py "$resources/TextRuntime"
