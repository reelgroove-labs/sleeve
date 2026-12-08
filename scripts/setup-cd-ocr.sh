#!/bin/zsh
set -eu
cd "${0:A:h}/.."
export PATH="$PATH:/opt/homebrew/bin:/opt/homebrew/opt/node/bin:/usr/local/bin"
node=$(command -v node || true)
npm=$(command -v npm || true)
if [[ -z "$node" || -z "$npm" ]]; then
    print -u2 'Install Node.js with npm, then open Install CD Text Recognition.command again.'
    exit 1
fi
root="$HOME/Library/Application Support/com.repriselabs.Sleeve"
target="${1:-$root/OCR-CD}"
if [[ -e "$target" ]]; then
    print "CD text recognition is already installed in $target"
    exit 0
fi
assets="Sleeve.app/Contents/Resources/Tools/cd_ocr"
[[ -d "$assets" ]] || assets="Resources/Tools/cd_ocr"
mkdir -p "${target:h}"
stage=$(mktemp -d "${target:h}/OCR-CD-install.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$assets"/{package.json,package-lock.json,vision-compatible.cjs} "$stage/"
"$npm" --prefix "$stage" ci --omit=dev --no-audit --no-fund
ln -s "$node" "$stage/node"
if [[ -e "$target" ]]; then
    print -u2 "CD text recognition was installed in $target by another process."
    exit 1
fi
mv "$stage" "$target"
print 'CD text recognition is ready.'
