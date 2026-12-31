# Sleeve user guide

[Lees deze handleiding in het Nederlands](SCANNING.nl.md)

Use Sleeve to crop, straighten and join scans of record and CD artwork on your Mac. Start with one pressing and keep the original scans so you can reprocess a part later.

## From scans to finished images

1. **Add scans** of one pressing. Import the cover, disc, labels and any extras that belong to that copy.
2. **Choose Release…** and confirm the exact pressing. Check the format, packaging, catalogue number and vinyl colour. Use **Not on Discogs** to continue with your own format and packaging choices.
3. **Arrange Scans** shows which scans Sleeve grouped into each part. Check the assignments, especially similar panels, stickers and the two sides of a record. If scans are still unassigned, select **CD** or **Vinyl** and use **Arrange Automatically**. Filenames ending in `_front`, `_back` or `_cd` can help Sleeve identify parts.
4. In **Process Scans**, choose the output folder and process the scans. Sleeve saves each run in a separate folder.
5. In **Final Check**, use **Inspect at 1:1…** to compare the export with the source. Check the full image for missing parts, the edges for lost print or scanner backing, and the disc text and centre hole. Use **Open Results Folder** to find your files in Finder.

## How to scan

- **Choose a background that contrasts with the actual paper edge.** A white lid usually works for dark artwork and black vinyl. Use plain, matte purple or another contrasting colour for pale artwork. Check the corners too, especially when dark and light areas share an edge.
- **Include a strip of background beyond every outer edge you capture.** On the scanner, leave about 1 cm between the outer edge you want to measure and the edge of the glass. If you crop empty space later, keep a visible margin all around and preserve the original resolution and DPI metadata.
- **Keep the part flat and use consistent settings.** Use colour mode and the same resolution throughout the release. TIFF or PNG preserves detail without lossy compression. At 600 dpi, small lettering and paper edges are easy to inspect, and files are larger.
- **For large items, overlap by at least 5 cm.** Each neighbouring scan should repeat some of the same printed detail. Slide the cover or page without turning it. A record can be turned a quarter at a time.

### What to scan on an A4 flatbed

| Part | Typical scans | What to include |
|---|---:|---|
| LP front or back | 4 per face | Each corner once, with background beyond the visible paper edges. |
| Open gatefold | 6 | Two rows of three with overlap between neighbours. Use **Inside** for the opened gatefold. |
| 12-inch insert or lyric sheet | 4 per face | Scan each face as its own part. |
| LP booklet page, about 29 cm | 2 per page | One left scan and one right scan with overlap. Group the scans by page. |
| Record side | 4 + 1 | Four positions covering the rim, plus one with the label and hole centred on the glass. Group the five scans under the same side. |
| Cardboard CD sleeve or jewel case artwork | 1 per face | Scan each piece separately with background around it. Include the printed spine strips of a jewel case back. |
| Maxi-single front and insert | 1 per face | Scan the front and insert separately when possible. Capture the full front flap, any barcode and spine text, and the complete outline of the insert, including its notches. |
| Digipak | 1 per face or spread | Include the whole printed area and any spine or flap. Keep inside panels in reading order. |
| CD | 1 | Put it near the middle of the glass, printed side down. Capture the full rim and centre hole. |
| Sticker or loose extra | 1 per piece | Scan separately from the cover. For a sticker on plastic, lay the plastic flat over a contrasting background. |

For **transparent vinyl**, take a pair at each rim position with the record in the same position. Use the white lid for the colour scan and a matte sheet for the edge scan. Try matte black for clear vinyl, orange or yellow for translucent blue or green, green for magenta or red, and blue or purple for yellow. Group both sets in the same side slot.

### Booklets and folded pages

1. Scan the page face you want in the finished image. Lay it as flat as it can comfortably go. A folded-under page can create a second edge when it sticks out from beneath the page being scanned.
2. Keep the true edge of that page visible. Where practical, place matte contrasting paper **between the two layers** so the page you are scanning has a clear border. Keep any shadow off the edge and leave a strip of backing beyond the paper.
3. For a page that needs two scans, slide it sideways and make sure both scans include at least 5 cm of shared detail. Keep the page in the same reading direction. Group the partial scans for that page in a single **Insert** slot and use a separate slot for each page.
4. If one edge is unclear, rescan the affected area with the same DPI and enough overlap to match the scans you are keeping. One or two replacement scans may be enough.

## FAQ

### What do GOOD, DOUBT and FOUT mean?

**GOOD** means the part passed Sleeve’s automatic checks. Use **Final Check** to approve the image, the filename and the colour. **DOUBT** points to a specific uncertainty, such as a paper edge in shadow, a seam, a centre hole or reading direction. Read the reason and compare the affected area at 1:1. **FOUT** in a report means that processing failed or that Sleeve could not produce a usable result for that part. Check the error before reprocessing.

### Does it matter if the insert is assigned as the back?

Yes. The part and packaging help Sleeve choose the crop as well as the filename. Correct the assignment in **Arrange Scans** before processing. For a jewel case, check that the back still has its printed spine strips.

### Why does Sleeve doubt an edge even with purple backing?

A fold can cast a shadow, and a second layer of paper can protrude past the page you want. Both can look like an outer edge. At 1:1, look for the transition from the intended page to the backing. If two edges are visible, flatten the page or separate the layers with contrasting paper before rescanning the affected area.

### What if Sleeve reports missing scan coverage?

Check the area named in the message. Rescan that corner or edge, with the original DPI and at least 5 cm of overlap with the neighbouring scans. Include the paper edge and some background beyond it.

### Can I redo one page or disc?

Yes. In **Final Check**, choose **Reprocess Part…** and select the scans of that part. Use **Choose Other Original Scans…** to select replacements together with any original scans you still need. Select the full set for that part from one folder, then choose **Process Only This Part**. Sleeve keeps the other results and makes the previous version available for comparison.

### Do I need a Discogs token?

Cropping, joining and automatic arrangement run locally. A personal access token in **Sleeve → Settings** lets you search for a pressing from Sleeve. You can also paste a link to the exact release. Check the suggested pressing before using Discogs filenames. If the release is unavailable, choose your format and packaging and continue with the local scans.

### Why is my CD still slightly tilted?

Sleeve can use the printed text and a matching reference photo to turn a disc upright. If the title is stylised or the label is partly unreadable, compare several track or credit lines at 1:1 to judge the angle. If text recognition timed out, check the exported result first and retry just the CD if its orientation needs more work.

### My vinyl came out the wrong colour. What can I do?

In **Adjust Color**, use a clear reference photo of the same pressing, ideally in neutral daylight. Compare the result with your original scan before saving. For clear vinyl, first confirm that the backing was appropriate and that your colour and edge scans stayed aligned.
