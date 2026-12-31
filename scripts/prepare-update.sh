#!/bin/zsh
set -eu
cd "${0:A:h}/.."
if [[ $# != 1 ]]; then
  echo "Usage: zsh scripts/prepare-update.sh <output-directory>" >&2
  exit 1
fi
destination=${1:A}
app="${SLEEVE_APP_PATH:-$PWD/Sleeve.app}"
plist="$app/Contents/Info.plist"
version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$plist")
build=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$plist")
minimum=$(/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' "$plist")
sparkle="$(zsh scripts/fetch-sparkle.sh)"
signer="$sparkle/bin/sign_update"
/usr/bin/codesign --verify --deep --strict "$app"
zsh scripts/package.sh "$destination"
archive="$destination/Sleeve-$version-update.zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "$archive"
key_dir=$(mktemp -d "${TMPDIR:-/tmp}/sleeve-signing.XXXXXX")
trap '[[ ! -f "$key_dir/key" ]] || unlink "$key_dir/key"; rmdir "$key_dir"' EXIT
(umask 077; "$sparkle/bin/generate_keys" --account sleeve -x "$key_dir/key" >/dev/null)
signature=$("$signer" --ed-key-file "$key_dir/key" -p "$archive")
"$signer" --ed-key-file "$key_dir/key" --verify "$archive" "$signature"
unlink "$key_dir/key"
"$app/Contents/Resources/ImageRuntime/bin/python3.11" -IB - "$destination" "$version" "$build" "$minimum" "$archive" "$signature" <<'PY'
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from html import escape
import sys
import xml.etree.ElementTree as ET

directory, version, build, minimum, archive, signature = sys.argv[1:]
namespace = "http://www.andymatuschak.org/xml-namespaces/sparkle"
ET.register_namespace("sparkle", namespace)
feed = Path("appcast.xml")
if feed.exists():
    rss = ET.parse(feed).getroot()
    channel = rss.find("channel")
else:
    rss = ET.Element("rss", version="2.0")
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "Sleeve updates"
    ET.SubElement(channel, "link").text = "https://github.com/reelgroove-labs/sleeve"
    ET.SubElement(channel, "description").text = "Signed releases of Sleeve for macOS."
if any(int(item.findtext(f"{{{namespace}}}version")) >= int(build) for item in channel.findall("item")):
    raise SystemExit("The build number must be newer than every existing update.")
item = ET.SubElement(channel, "item")
channel.remove(item)
channel.insert(3, item)
ET.SubElement(item, "title").text = f"Sleeve {version}"
changelog = Path("Documentation/CHANGELOG.md").read_text(encoding="utf-8")
heading, *lines = changelog.split("\n# ", 1)[0].splitlines()
if heading.startswith(f"# {version} "):
    changes = [f"<li>{escape(line[2:])}</li>" for line in lines if line.startswith("- ")]
    if changes:
        ET.SubElement(item, "description").text = "<ul>" + "".join(changes) + "</ul>"
release = f"https://github.com/reelgroove-labs/sleeve/releases"
ET.SubElement(item, "link").text = f"{release}/tag/v{version}"
ET.SubElement(item, "pubDate").text = format_datetime(datetime.now(timezone.utc))
for field, value in [("version", build), ("shortVersionString", version), ("minimumSystemVersion", minimum)]:
    ET.SubElement(item, f"{{{namespace}}}{field}").text = value
ET.SubElement(item, "enclosure", {
    "url": f"{release}/download/v{version}/{Path(archive).name}",
    "type": "application/octet-stream",
    "length": str(Path(archive).stat().st_size),
    f"{{{namespace}}}edSignature": signature,
})
ET.indent(rss, space="  ")
ET.ElementTree(rss).write(Path(directory) / "appcast.xml", encoding="utf-8", xml_declaration=True)
PY
