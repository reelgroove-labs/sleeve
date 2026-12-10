#!/bin/zsh
set -eu
cd "${0:A:h}/.."
version=2.10.0
checksum=17e28312b8e18ab7cdbbe09a6fb28cc55a5479ec6c371dbc07cdecd2a14fd959
destination="$PWD/.build/sparkle-$version"
if [[ ! -x "$destination/bin/sign_update" || ! -f "$destination/Sparkle.xcframework/macos-arm64_x86_64/Sparkle.framework/Sparkle" ]]; then
  mkdir -p .build
  stage=$(mktemp -d "$PWD/.build/sparkle-download.XXXXXX")
  trap 'rm -rf "$stage"' EXIT
  curl -fsSL --retry 3 "https://github.com/sparkle-project/Sparkle/releases/download/$version/Sparkle-for-Swift-Package-Manager.zip" -o "$stage/Sparkle.zip"
  printf '%s  %s\n' "$checksum" "$stage/Sparkle.zip" | shasum -a 256 -c - >&2
  ditto -x -k "$stage/Sparkle.zip" "$stage/unpacked"
  mkdir -p "$destination"
  ditto "$stage/unpacked" "$destination"
fi
printf '%s\n' "$destination"
