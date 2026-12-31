#!/bin/zsh
set -euo pipefail
runtime="$1"
shift
# Sign from the inside out. Include hidden wheel directories such as .dylibs.
[[ -x "$runtime/bin/python3.11" ]] || exit 1
for image in "$runtime"/lib/**/*.(so|dylib)(D.); do
    /usr/bin/codesign --force "$@" "$image"
done
/usr/bin/codesign --force "$@" "$runtime/bin/python3.11"
# Node executes the embedded OCR WebAssembly. Retain only its JIT entitlement.
# No inherited debugging or unrestricted executable-memory entitlements.
/usr/bin/codesign --force "$@" --entitlements "${0:A:h}/node-entitlements.plist" "$runtime/../TextRuntime/node"
