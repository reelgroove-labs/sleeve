#!/bin/zsh
set -eu
cd "${0:A:h}"
APP="$PWD/Sleeve.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
sleeve_module_cache=$(mktemp -d "${TMPDIR:-/tmp}/sleeve-swift-modules.XXXXXX")
trap 'rm -rf "$sleeve_module_cache"' EXIT
sleeve_swiftc=$(/usr/bin/xcrun --sdk macosx --find swiftc)
sleeve_sdk=$(/usr/bin/xcrun --sdk macosx --show-sdk-path)
sleeve_plugins="${sleeve_sdk:h:h}/usr/lib/swift/host/plugins"
sparkle=$(zsh scripts/fetch-sparkle.sh)
sparkle_framework="$sparkle/Sparkle.xcframework/macos-arm64_x86_64/Sparkle.framework"
mkdir -p "$APP/Contents/Frameworks"
rm -rf "$APP/Contents/Frameworks/Sparkle.framework"
/usr/bin/ditto "$sparkle_framework" "$APP/Contents/Frameworks/Sparkle.framework"
"$sleeve_swiftc" -sdk "$sleeve_sdk" -plugin-path "$sleeve_plugins" -module-cache-path "$sleeve_module_cache" -target arm64-apple-macosx14.0 -swift-version 5 -O -parse-as-library Source/*.swift -o "$APP/Contents/MacOS/Sleeve" -framework SwiftUI -framework AppKit -F "${sparkle_framework:h}" -framework Sparkle -Xlinker -rpath -Xlinker @executable_path/../Frameworks
/usr/bin/rsync -a --delete --delete-excluded --exclude __pycache__ Resources/ "$APP/Contents/Resources/"
"$sleeve_swiftc" -sdk "$sleeve_sdk" -plugin-path "$sleeve_plugins" -module-cache-path "$sleeve_module_cache" -target arm64-apple-macosx14.0 -O Resources/Tools/sleeve_ocr.swift -o "$APP/Contents/Resources/Tools/sleeve_ocr_vision" -framework Vision -framework AppKit
/bin/cp Resources/Tools/cd_ocr/dispatch "$APP/Contents/Resources/Tools/sleeve_ocr"
/bin/chmod 755 "$APP/Contents/Resources/Tools/sleeve_ocr"
runtime="$APP/Contents/Resources/ImageRuntime"
zsh scripts/bundle-runtime.sh "$runtime" >&2
text_runtime="$APP/Contents/Resources/TextRuntime"
zsh scripts/bundle-text-runtime.sh "$text_runtime" >&2
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>Sleeve</string>
<key>CFBundleIdentifier</key><string>com.repriselabs.Sleeve</string>
<key>CFBundleName</key><string>Sleeve</string>
<key>CFBundleDisplayName</key><string>Sleeve</string>
<key>CFBundleIconFile</key><string>Studio</string>
<key>UTExportedTypeDeclarations</key><array><dict><key>UTTypeIdentifier</key><string>com.repriselabs.sleeve-project</string><key>UTTypeDescription</key><string>Sleeve project</string><key>UTTypeConformsTo</key><array><string>com.apple.package</string></array><key>UTTypeTagSpecification</key><dict><key>public.filename-extension</key><array><string>sleeveproject</string></array></dict></dict></array>
<key>UTImportedTypeDeclarations</key><array><dict><key>UTTypeIdentifier</key><string>nl.anoukmusic.scan-project</string><key>UTTypeDescription</key><string>Legacy scan project</string><key>UTTypeConformsTo</key><array><string>com.apple.package</string></array><key>UTTypeTagSpecification</key><dict><key>public.filename-extension</key><array><string>anoukproject</string></array></dict></dict></array>
<key>CFBundleDocumentTypes</key><array><dict><key>CFBundleTypeName</key><string>Sleeve-project</string><key>CFBundleTypeRole</key><string>Editor</string><key>LSItemContentTypes</key><array><string>com.repriselabs.sleeve-project</string><string>nl.anoukmusic.scan-project</string></array><key>LSTypeIsPackage</key><true/></dict></array>
<key>CFBundleVersion</key><string>116</string>
<key>CFBundleShortVersionString</key><string>0.5.102</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>SUFeedURL</key><string>https://raw.githubusercontent.com/reelgroove-labs/sleeve/main/appcast.xml</string>
<key>SUPublicEDKey</key><string>yPidQmTOA+J/I4lhj9fdyoB4xV+4V/lngz1VL75eQk4=</string>
<key>SUEnableAutomaticChecks</key><true/>
<key>SUVerifyUpdateBeforeExtraction</key><true/>
<key>SUScheduledCheckInterval</key><integer>86400</integer>
<key>NSPrincipalClass</key><string>NSApplication</string>
<key>NSHumanReadableCopyright</key><string>Sleeve</string>
</dict></plist>
PLIST
# A fixed signature lets macOS remember folder permissions after an update. Without this keychain the app is signed ad hoc.
sleeve_keychain="$HOME/Library/Keychains/sleeve-signing.keychain-db"
if [[ -f "$sleeve_keychain" ]]; then
  /usr/bin/security unlock-keychain -p "" "$sleeve_keychain"
  zsh scripts/sign-runtime.sh "$runtime" --keychain "$sleeve_keychain" --sign "Sleeve Signing"
  /usr/bin/codesign --force --deep --keychain "$sleeve_keychain" --sign "Sleeve Signing" "$APP"
else
  zsh scripts/sign-runtime.sh "$runtime" --sign -
  /usr/bin/codesign --force --deep --sign - "$APP"
fi
/usr/bin/codesign --verify --deep --strict "$APP"
"$runtime/bin/python3.11" -IB scripts/verify-runtime.py >&2
"$runtime/bin/python3.11" -IB scripts/verify-text-runtime.py "$text_runtime" >&2
/usr/bin/codesign --verify --deep --strict "$APP"
printf '%s\n' "$APP"
