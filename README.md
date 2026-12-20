# Sleeve

<img src="Artwork/Sleeve.png" width="96" alt="Sleeve app icon">

Sleeve prepares vinyl and CD scans on your Mac. It crops covers and labels,
joins overlapping scans and can name the finished files using Discogs.

**[Download Sleeve for Mac](https://github.com/reelgroove-labs/sleeve/releases/download/v0.5.100/Sleeve-0.5.100-macOS-arm64.zip)** ·
[Release notes](https://github.com/reelgroove-labs/sleeve/releases)

Apple Silicon · macOS 14 or later · Python 3.11

![Sleeve Adjust Color workspace showing a sample vinyl scan and an orange reference](Artwork/Workspace.jpg)

## Install

1. Unzip the download and move **Sleeve.app** to **Applications**.
2. Install [Python 3.11](https://www.python.org/downloads/macos/), then run
   **Install image components.command** from the extracted download.
3. Open Sleeve. If macOS blocks the first launch, follow [Apple’s instructions
   for opening an app you trust](https://support.apple.com/en-us/102445).
   This preview is locally signed and has no Apple notarization.

Sleeve checks for updates with [Sparkle](https://sparkle-project.org/). To check
now, choose **Sleeve → Check for Updates…**. If you have version 0.5.84 or
earlier, install the current download once to enable in-app updates.

For optional CD text recognition and dark embossed stickers, install Node.js
with npm and run **Install CD Text Recognition.command** from the download.

## Use Sleeve

1. **Add scans** of one release. Sleeve works on copies and keeps your originals.
2. **Choose Release** to match the scans to Discogs. Add a free Discogs token in
   **Sleeve → Settings** to use lookup.
3. **Arrange Scans** to check which images belong to each part.
4. **Process Scans** to crop, align and join your images. Each run has its own output folder.
5. **Final Check** to compare results with the source, inspect edges at native
   resolution or reprocess an individual part.

Use **Adjust Color** to match a record or cover to a reference photo, **Rename
Files** to create Discogs-named copies, or **Queue** to process multiple releases.
Save a **Project** to continue later and keep its source scans in place.

[Scanning guide](Documentation/SCANNING.md) · [Changelog](Documentation/CHANGELOG.md)

## Privacy

Your scans stay on your Mac. Sleeve uses Discogs for release details and
reference images, and GitHub for downloads and update checks.

## Development

Build with `zsh build.sh` using the Xcode Command Line Tools. Run the existing
checks with `zsh scripts/check.sh`. The [release workflow](Documentation/RELEASING.md)
covers signing, packaging and publishing updates.

Sleeve is a [ReelGroove Labs](https://github.com/reelgroove-labs) project alongside
[Reprise](https://github.com/reelgroove-labs/reprise).
