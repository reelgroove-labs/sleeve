# Sleeve

A macOS app for scans of your music collection. Sleeve crops CDs, records and covers,
joins partial scans and names the files from Discogs.

![Sleeve](Artwork/Sleeve.png)

## New in 0.5.84

- Keep scans with identical filenames assigned to their own parts.
- Preserve color adjustments when turning an image in Final Check.
- Reprocess unreadable saved parts when resuming a scan job.

## New in 0.5.83

- Resume interrupted scan jobs from completed parts.
- Show scan assignment and orientation evidence in Final Check.
- Confirm the release format and packaging before arranging scans.
- Adjust color from Final Check and return to the same review.

## New in 0.5.82

- Inspect corners, edges, and round rims at native pixel size in Final Check.
- Show a matching source scan beside the export and mark the corresponding point.
- Review marked vinyl seams using recorded source geometry when available.

## New in 0.5.81

- Improve automatic arrangement for CD packages, foldouts and record sets.
- Refine CD edge detection and use verified tracklist text to check orientation.
- Keep rectangular CD print square to the paper edge during text alignment.
- Recheck deep paper-edge trims against the scan across CD packaging types.
- Prevent large text-based turns from overriding a matched CD photo.
- Confirm unique, exact release numbers with fast text recognition before trying the accurate reader.
- Cross-check record alignment, rim warnings and fold seams against source scans.
- Explain when a picture side has no label or tracklist to verify orientation.

## New in 0.5.80

- Automatically orient dark embossed stickers when the optional Tesseract reader finds clear text.

## New in 0.5.79

- Refine CD alignment using straight text and printed frames.
- Recover flat reference edges on dark and metallic CD labels.

## New in 0.5.78

- **CD crops:** cleaner disc edges, maxi single folds and card sleeve edges.
- **CD orientation:** refine the angle on dark labels using parallel lines in the print. The optional Tesseract reader also checks uncertain CD angles against the print or ring text.
- **Final Check:** choose a dust cleanup strength or mark individual specks and fibers.

## New in 0.5.77

- **Record covers:** the front and back of a cover are cut more precisely, 0.5 mm inside the cover edge.
- **Coloured background:** a white cover on a coloured sheet is cut at the paper, not in the colour.
- When an edge is unclear, the earlier cut is used.
- Records and labels give the same images as before.

## New in 0.5.76

- **CD cutting:** CDs, maxi singles, card sleeves and jewel case print are cut more precisely, 0.5 mm inside the paper edge.
- **Jewel case print:** front, insert, booklet, back and inlay each cut along their own measured edges.
- **Coloured paper:** a CD card on a coloured sheet is measured, not the sheet.
- **Upright:** when Sleeve can't tell which way is up, it asks with four thumbnails.
- Vinyl gives the same images as before.

## New in 0.5.74

- **Choose Release:** finds the right release much more often when there is no barcode.
- Fixes for changing the release, reprocessing one part, opening projects and renaming.

## New in 0.5.73

- **Layout:** clearer steps, and the options for an image are above that image.

## New in 0.5.72

- **Text recognition.** When macOS has thrown its text model away (disk nearly full), Sleeve now waits until it is ready again, 1 to 4 minutes. Before, it read less accurately for 10 minutes, and labels could end up to 0.4° differently.

## New in 0.5.71

- **Name files from Discogs** can be switched off again.

## New in 0.5.70

- **All English:** file names and messages too. Color copies now end in `_color`.
- Older projects and folders still open.

## New in 0.5.69

- **CDs:** a cleaner, centred spindle hole, clean edges and straight labels.
- **Stacking ring:** can now be removed completely (optional).
- **Queue and projects:** every task keeps its own release and format.
- **Stop** really stops.
- **Adjust Color:** all sides of a record get the same color.
- **Discogs:** searching works again, with your own token in Settings.

Vinyl scans are processed as before.

Older changes are in the [changelog](Documentation/CHANGELOG.md).

## Installation

You need a Mac with Apple Silicon and macOS 14 or later. Sleeve is a preview and has been
tested on one Mac.

1. Download `Sleeve-0.5.84-macOS-arm64.zip` from [Releases](https://github.com/reelgroove-labs/sleeve/releases),
   unzip it and move Sleeve to your Applications folder.
2. Install [Python 3.11](https://www.python.org/downloads/macos/).
3. Install the image components once: choose **Code › Download ZIP** on this page, unzip it,
   open Terminal in that folder and run `zsh scripts/setup-runtime.sh`.
4. Open Sleeve. The app is not notarized by Apple, so macOS may block it the first time.
   Allow it in System Settings › Privacy & Security.

### Optional CD text recognition

Install Node.js with npm, then open **Install CD Text Recognition.command** in the extracted download. Sleeve uses the installed Tesseract engine for CD discs and to read dark embossed stickers. The macOS reader is used if the optional component is absent.

## How it works

1. **Add scans.** Drag the scans of one release into the window.
2. **Choose the release.** Sleeve suggests it from the barcode and text on your scans.
   This needs a free Discogs token (Sleeve › Settings).
3. **Arrange Scans.** Check which scan belongs to which part.
4. **Process Scans.** Every run gets its own folder. Your originals are never changed.
5. **Final Check.** Look at each result. **Reprocess Part…** does one part again.

Also in the app:

- **Adjust Color** matches the color of a record or cover to a photo.
- **Rename Files** makes copies with names from Discogs.
- **Queue** processes several releases one after another.
- **Project** saves your work for later. Leave the scan folders where they are.

Tips for good scans are in [SCANNING.md](Documentation/SCANNING.md).

## Privacy

Your scans stay on your Mac. Only Discogs is contacted, for release details and photos.

## For developers

Build with `zsh build.sh` (needs the Xcode Command Line Tools) and test with
`zsh scripts/check.sh`. Test results are in [TESTS.md](Documentation/TESTS.md).
