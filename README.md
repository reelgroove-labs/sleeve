# Sleeve

<img src="Artwork/Sleeve.png" width="96" alt="Sleeve app icon">

Sleeve prepares vinyl and CD scans on your Mac. It crops covers and labels,
joins overlapping scans and can name the finished files using Discogs.

**[Latest public download for Mac](https://github.com/reelgroove-labs/sleeve/releases/latest)** ·
[Release notes](https://github.com/reelgroove-labs/sleeve/releases)

Apple Silicon · macOS 14 or later

![Sleeve Adjust Color workspace showing a sample vinyl scan and an orange reference](Artwork/Workspace.jpg)

## Install

1. Unzip the download and move **Sleeve.app** to **Applications**.
2. Open Sleeve. The download and in-app updates include the same image components.
   You can leave older Python installations in place. If macOS blocks the first launch, follow [Apple’s instructions
   for opening an app you trust](https://support.apple.com/en-us/102445).
   This preview is locally signed and has no Apple notarization.

Sleeve checks for updates with [Sparkle](https://sparkle-project.org/). To check
now, choose **Sleeve → Check for Updates…**. If you have version 0.5.84 or
earlier, install the current download once to enable in-app updates.

Text recognition for CDs, labels and embossed stickers is included. The two
older setup commands now check the built-in components offline.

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

[User guide and FAQ](Documentation/SCANNING.md) · [Nederlandse handleiding en FAQ](Documentation/SCANNING.nl.md) · [Changelog](Documentation/CHANGELOG.md)

## Privacy

Your scans stay on your Mac. Sleeve uses Discogs for release details and
reference images, and GitHub for downloads and update checks.

## Development

Build with `zsh build.sh` using the Xcode Command Line Tools. The first build
downloads a pinned arm64 [CPython distribution](https://github.com/astral-sh/python-build-standalone)
and the wheels listed in `requirements.txt`. Subsequent builds verify and reuse
the cached downloads in `.build/image-dependencies`. Run the existing
checks with `zsh scripts/check.sh`. The [release workflow](Documentation/RELEASING.md)
covers signing, packaging and publishing updates.

Sleeve is a [ReelGroove Labs](https://github.com/reelgroove-labs) project alongside
[Reprise](https://github.com/reelgroove-labs/reprise).
