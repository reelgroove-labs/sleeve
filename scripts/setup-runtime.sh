#!/bin/zsh
# Compatibility entry point for users of the old installer.
set -eu
cd "${0:A:h}/.."
app="$PWD/Sleeve.app"
[[ -d "$app" ]] || app=/Applications/Sleeve.app
python="$app/Contents/Resources/ImageRuntime/bin/python3.11"
if [[ ! -x "$python" ]]; then
    print -u2 'Open the full Sleeve download and move Sleeve.app to Applications. The image components are included.'
    exit 1
fi
"$python" -IB scripts/verify-runtime.py
