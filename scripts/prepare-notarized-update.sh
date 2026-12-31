#!/bin/zsh
set -eu
cd "${0:A:h}/.."

if [[ $# != 2 ]]; then
    print -u2 'Usage: zsh scripts/prepare-notarized-update.sh <built Sleeve.app> <output-directory>'
    exit 1
fi

source_app=${1:A}
destination=${2:A}
identity=${SLEEVE_DEVELOPER_ID:-}
profile=${SLEEVE_NOTARY_PROFILE:-}

# Select a currently usable Developer ID identity, never the local development signer.
if [[ "$identity" != "Developer ID Application: "* ]] ||
   ! /usr/bin/security find-identity -v -p codesigning | /usr/bin/grep -Fq "\"$identity\""; then
    print -u2 'A valid Developer ID Application identity with its private key is required. Set SLEEVE_DEVELOPER_ID to the identity name.'
    exit 1
fi
if [[ -z "$profile" ]]; then
    print -u2 'Set SLEEVE_NOTARY_PROFILE to a saved Apple notarytool Keychain profile.'
    exit 1
fi
if [[ ! -d "$source_app" ]]; then
    print -u2 'The built Sleeve.app was not found.'
    exit 1
fi

stage="$(mktemp -d "${TMPDIR:-/tmp}/sleeve-notarization.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
app="$stage/Sleeve.app"
/usr/bin/ditto "$source_app" "$app"
framework="$app/Contents/Frameworks/Sparkle.framework"
sparkle="$framework/Versions/B"

sign() {
    /usr/bin/codesign --force --sign "$identity" --options runtime --timestamp "$@"
}

# Sign nested code explicitly. The Sparkle downloader may have its own entitlements.
sign "$sparkle/XPCServices/Installer.xpc"
sign --preserve-metadata=entitlements "$sparkle/XPCServices/Downloader.xpc"
sign "$sparkle/Autoupdate"
sign "$sparkle/Updater.app"
sign "$framework"
zsh scripts/sign-runtime.sh "$app/Contents/Resources/ImageRuntime" --sign "$identity" --options runtime --timestamp
sign "$app/Contents/Resources/Tools/sleeve_ocr_vision"
sign "$app"
/usr/bin/codesign --verify --deep --strict "$app"

submission="$stage/Sleeve-notarization.zip"
/usr/bin/ditto -c -k --sequesterRsrc --keepParent "$app" "$submission"
/usr/bin/xcrun notarytool submit "$submission" --keychain-profile "$profile" --wait --output-format json > "$stage/submission.json"
/usr/bin/python3 - "$stage/submission.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
print(f"Apple notarization: {result.get('status', 'unknown')} ({result.get('id', 'no submission ID')})")
if result.get('status') != 'Accepted':
    raise SystemExit('Apple has not accepted this build; no update package was made.')
PY
/usr/bin/xcrun stapler staple "$app"
/usr/bin/xcrun stapler validate "$app"
/usr/bin/codesign --verify --deep --strict "$app"
/usr/sbin/spctl --assess --type execute --verbose=2 "$app"

# Both distribution archives are made from the same app after stapling.
SLEEVE_APP_PATH="$app" zsh scripts/prepare-update.sh "$destination"
