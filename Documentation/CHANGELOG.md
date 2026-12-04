# 0.5.69 — Queue, projects, stopping and Adjust Color

The processing of scans is unchanged, except for "Remove stacking ring" (off by default).
- **Remove stacking ring.** The clear plastic is now cut away up to the print, on every disc. A disc with print on that clear plastic keeps its ring.
- **Queue and projects.** A task in the queue and a saved project keep their own release, format, packaging and year. Before, a CD could be processed as vinyl when another release was loaded in between.
- **Stopping.** "Stop" no longer starts the parts that were still waiting.
- **Adjust Color.** A label that was not really recognised in the photo no longer gives the color (a side turned white). All checked sides get the same color. A cover with too little color to compare gives a message instead of an unchanged copy.
- **Sample images.** They are copied out of the app first, so the app itself stays unchanged.
- **New Release** no longer keeps the folder of the previous release.
- **Rename Files.** Separate labels keep their name (`…_sidea_label`) and their part.
- **New Release** also resets the color sliders.
- **Adjust Color** keeps showing the original when no new color was made.
- **Smaller.** A project is listed once under Project, the image count at the bottom follows your changes. Opening a project uses the open window, "Clear" also clears the old message, and status messages and the check report are in English.

# 0.5.68 — Release search on Discogs works again

- **Release suggestions.** The search now sends the Discogs token from Settings. Discogs refused every search without it. Images are processed as before.

# 0.5.67 — CD spindle hole, rims and levelling (vinyl unchanged)

All in the CD files; vinyl uses the same files as before.
- **Spindle hole.** The hole is found on its sharp wall instead of the shadow of the scanner lamp, so it sits in the centre of the disc. It is cut to 16 mm, which removes the dark edge of the wall.
- **Outer rim.** No dark or light slivers along the edge of the disc.
- **Levelling.** A label that is still 0.3 degrees or more off level after text recognition is corrected on its pixels. Maxi inserts on coloured paper are levelled on their print.

# 0.5.66 — CD scans of the whole scanner glass (vinyl unchanged)

All in the CD files; vinyl uses the same files as before.
- **Whole-glass scans.** The card is found and measured on the scanner glass, and the shadow of the lid is left out.
- **Maxi-singles.** The narrower part of the front keeps a straight edge. An opened card scanned on coloured paper gives the whole tracklist panel, with transparent notches. A folded inside scan is reported as doubt.
- **Disc centred on its print.** When the clear rim or a shadow misleads the edge measurement, the edge of the print is used and the spindle hole is centred with it.
- **Small and curved text.** A release number between printed lines, or artist and title in an arc, settles which way is up when nothing else did.

# 0.5.65 — Discogs token without Keychain prompts

- **No more password prompts.** The Discogs token is kept in `~/Library/Application Support/com.repriselabs.Sleeve/discogs-token`, readable only by you (permissions 600), instead of the Keychain. The app is signed ad hoc, so the Keychain asked again after every build and for every processing step. The token only reads Discogs.

# 0.5.64 — Discogs token

- **Discogs requires a token.** Since December 2026 the Discogs API answers HTTP 401 ("You must authenticate") without one, so the cover photo, barcode, packaging and tracklist could not be fetched. Sleeve › Settings… now has a field for a personal access token (Discogs › Settings › Developers); it is kept in the macOS Keychain and passed to the processing only for api.discogs.com. Without a valid token Sleeve says so ("Discogs requires a valid token. Check Sleeve Settings.").
- Taken over from Codex's work (branch `codex-20261202`), only this part; nothing else from that branch.

# 0.5.63 — CD details: level labels, stacking ring, maxi-single, super jewel (vinyl unchanged)

All in the CD files; vinyl uses the same files as before.
- **Labels levelled on their text lines.** The straight text lines on a CD label (title, credits, ISRC) lie horizontal; when they agree, Sleeve levels the disc on them, also at a large angle (Feet On The Ground NL: the Discogs photo itself was 49° off). Pretending As Always −4.4°, Hold Me +3.0°, Places To Go +1.6°, Feet On The Ground UK +2.8°, Together Alone IT −10.8°. When text is hard to read (metallic print), a contrast-enhanced channel is tried, and then the edges of a printed frame (logo).
- **Stacking ring kept.** By default only the 15 mm spindle hole is transparent, at the measured centre of that hole; the clear centre and the stacking ring stay as scanned. Settings › CD › "Remove stacking ring" makes the whole clear centre transparent (as before).
- **Disc cut around its spindle hole.** A CD is concentric: when a clearly measured spindle hole lies more than 0.5 mm off the centre of the outer edge, the outer edge was measured badly (Together Alone IT: 1.4 mm inward between 25° and 55°). The disc is cut again around the hole, its edge measured around that centre.
- **Maxi-single.** One card: the front with a flap (strip with spine text, sometimes the barcode) and, inside, the credits with a narrow strip (±128 × 121 mm) = `insert`. No separate back card.
- **Super jewel back with its flaps.** Measured as the whole cross (±153 × 132 mm); the edge rows (mostly lid in the notches) are no longer trimmed. The lid in the corner notches is transparent.
- **Lid in corner notches transparent.** Pieces of scanner lid that reach into a cut card from a corner (end of a flap, cross corners) become transparent, with their thin shadow edge; a white card on a white lid stays whole.
- **Orientation from other versions.** When the release's own Discogs photos do not settle which way is up, the photos of up to 12 other official CD versions of the album are used; several agreeing photos together count (Graduated Fool CDX front).
- **Codes and words as known text.** The release barcode/catalogue number (GF insert: "7243 5811702 8") and dictionary words that read in one orientation only (You And I) set a card upright.
- **Test set.** Trails Of Fails left out (its input was already edited, not raw scans). Answer sheet: 40 of 40 scans named right. After cutting, 38 GOED and 2 in doubt: Graduated Fool CDX cd (no straight text, no matching photo, the logo not reliable) and Together Alone EMI cd (title only).

# 0.5.62 — CDs on their own facts (vinyl unchanged)

- **CDs have their own sorting and cutting files.** `scan_cd.py` (sorting), `scan_cd_feiten.py` and `scan_cd_route.py` (CD copies of the cutting engine), `scan_cd_input.py` (unreadable input). The bridge sends CD work there; vinyl uses the same files as before (`scan_vakken.py`, `scan_feiten.py`, `scan_feitenroute.py`, `scan_release.py` unchanged). Names and packagings follow `Documentation/CD-VERPAKKINGEN.md`.
- **Facts for the parts.** Disc (120 mm, also a cut-out disc or a file without resolution); front from the Discogs cover photo, or without a photo: of the two sides of one card the side with codes (ISRC, UPC, barcode) is not the front; the other side of the front card is the insert; the back card (±150 × 118 with spines, or the super jewel cross shape ±153 × 132) with the release barcode or the most track titles is the back, its other side the inlay; a separate card in a jewel case without back card is the back (maxi-single with a flap on the front); further pages next to a found front are `booklet_01`, `booklet_02` …; a square card is never a sticker. No fact: no name, you choose.
- **Promos without barcode.** All ten promo CD singles in the test set (Places To Go, Feet On The Ground NL/UK, You And I, Dominique, Hold Me, New Day, Wigger, Pretending As Always, Together Alone IT) are now sorted completely; before, the credit card (back of the front card) was never named.
- **Super jewel box.** The back card is cross-shaped (flaps all round); measured on Graduated Fool CDX NL. The empty corner notches no longer count as "not scanned" (the back was not made).
- **Packaging from the Discogs notes.** When the notes name two packagings, the one after "issued in / comes in / housed in" counts (Trails Of Fails 23252102: "…following the misprinted Digipak release. Issued in a regular jewel case." is a jewel case). Digisleeve is its own packaging (cardboard, no tray), also in the Packaging menu.
- **Unreadable files.** A TIFF that Pillow cannot load (XMP block as tuple: TypeError in exif_transpose, Trails Of Fails) is converted with sips to a PNG copy (same pixels, size and dpi); a PSD as well. A file that cannot be read at all gives an error with its name instead of "No slots filled in". CD only.
- **New part names (CD).** `booklet_01` … `booklet_12`, `extra_01` …, `inside_01` …, `tray`, `outside`, `spine`, `obi`, `innersleeve`, `poster`, `slipcasefront`, `slipcaseback`.
- **Measured.** Answer sheet of 13 CD releases, 48 scans (`Tests/fixtures/cd_antwoordblad.json`, `scripts/cd_antwoorden.py`): 0.5.61 named 24 right, 23 not at all, 1 wrong (an insert as sticker); 0.5.62 names 48 of 48 right. Still in doubt after cutting: which way is up on a front without text, the super jewel back measured 144 × 124 on one scan, and a CD file that is already cut out (transparent around the disc) counts as not scanned.
- Checks: `Tests/check_input_fallback.py`, `Tests/check_cd_indeling.py`, `Tests/check_cd_shapes.py`.

# 0.5.61 — Tidier layout; Show in Finder

- **Show in Finder for results.** Next to a selected result (Results view), on every card in the Final Check, and "Open Results Folder" at the bottom of the Final Check. The button in the status bar is now called "Show in Finder" (was "Show Results").
- **Settings in a clearer order.** Format, Packaging, Vinyl (right under the format; it used to fall below the visible part), Processing (rotate cover and record; it was under the Discogs heading), File names. The scroll bar of the right column stays visible.
- **File names with a live example.** The pattern field grows to three lines instead of cutting the pattern off, "Add Part" puts a part at the end, and below it an example shows the name the pattern gives for a sample release. "Use file names" is now "Name files from Discogs".
- **Numbering runs on.** Project gets its own heading; Release, Settings (and Arrangement, Selected image) are numbered and Save follows with the next number (it had an arrow).
- **No repeated texts.** "Originals are kept / new folder" stood three times and "CD and vinyl separately" twice; each is said once now. The card at the bottom left says the processing runs on this Mac and only Discogs is looked up online.
- **One way to add images.** On an empty workspace "Choose Images…" in the middle (with the drag tip); "Add More Images" in the sidebar only once there are images. "Open Preview" (sample images) is now "Try it with sample images" under the button.
- **Smaller things.** The project name field no longer has the cursor when the app opens. The output folder shows its parent folder ("Desktop › sleeve_", full path on hover). The Project menu and the Packaging menu have a neutral arrow. Final Check in the sidebar says "After processing" while there is nothing to check. The tagline in the top bar is gone.

# 0.5.60 — Own name pattern; fast-reading warning; compact Save block

- **Own file name pattern (Settings, under Discogs).** The parts and their order can be chosen, joined with `_`: year, title, format, label, country, colour, variant, catno, date, artist, part. Empty parts drop out; without `part` it is added at the end, so front and back never get the same name. Unknown words are ignored; nothing valid left means the default. The default stays the collection scheme (`2016_hotel_new_york_vinyl_musiconvinyl_red_sidea`), so existing names do not change. Example `title_catno_colour`: `hotel_new_york_movlp1575_red_sidea`. A Reset button brings back the default; the pattern is kept between sessions.
- **Warning when text was read in fast mode only.** When accurate macOS text recognition is unavailable (since 28 November: ANECompilerService cannot write its cache), Sleeve falls back to fast reading. Each part read that way now says so in its notes (`ocr_fast_only`), and the run reports which parts it concerns, with "Restarting the Mac usually brings it back."
- **Compact Save block.** The explanation under Process is one line, the Process button is lower, and "Add to Queue" and "Save as Project…" share one row, so the settings above fit without scrolling.
- **Not built: groove seam check.** A prototype that looks for a jump in the grooves across the seam of two scans flagged 30 of 32 good sides; too unreliable. It would need to compare both scans seam by seam, as the cover-line seam check does.
- Checks: `Tests/check_fast_reading_note.py`, `Tests/check_name_template.py`.

# 0.5.59 — Right column in the order of work; HEIC colour photo

- **Right column (Process Scans) in the order of work.** 01 Release: the Discogs link first, then the chosen release and, once there are images, the release suggestions (they were below the arrangement). 02 Arrangement (when there are images). 03 Settings: Format, Packaging (now with its own heading), Discogs (file names, rotating), and Vinyl. The vinyl options were under "Use of Discogs" and also showed for CD; they now have their own heading and are hidden when the format is CD. The same setting had two names ("Transparent vinyl" in the release window, "Light correction (transparent vinyl)" here); it is now "Transparent vinyl" in both, with the light correction in its explanation. Shorter explanations, so they are not cut off. Section numbers run on without a gap.
- **The Project button in the top bar is compact** (it stretched across the whole bar).
- **An iPhone photo (HEIC/HEIF) works as colour reference.** The colour step could not open it ("cannot identify image file", Hotel New York 2022 magenta); Sleeve now converts it to JPEG first (sips, same image).
- Check: `Tests/check_colour_heic_reference.py`.

# 0.5.58 — Label level without rim text; one record, one size

- **A record side is set straight on its tracklist only.** Hotel New York 2023 yellow side B stood about 8° off. The rim text around the label was read too, and "ALL RIGHTS" was taken for the track title "Alright"; the rough angle was also more than 7.5° off and levelling stopped after 4 steps of at most 4°. Lines outside the rim radius (44 mm) no longer count, and levelling goes on until the lines lie straight (up to 10 steps). Side B now stands straight.
- **One record, one size.** Hotel New York 2022 magenta came out A 294.6 / B 295.3 mm: on clear magenta the outer edge is not seen equally sharp in every direction (in the same sectors up to 1 mm inward on both sides), and which directions count on the circle differed per side. When side A and B differ by more than 0.3 mm, the larger side is cut to the size of the smaller one (same centre, same soft edge; it stays inside the rounded rim) and this is said: "cut to the size of side A (same record: …)".
- Checks: `Tests/check_label_level_rim.py` (a real label, Hotel New York 2023 yellow side B, read fast; plus a synthetic label when the accurate macOS text model works), `Tests/check_same_record_size.py`.

# 0.5.57 — Same size with light correction; white paper on the white lid is said

- **Side A and B stay the same size with light correction on.** Together Alone 2022 yellow with light correction: A 294.8, B 295.5 mm. The outer edge was measured the same on both sides (301.09 / 300.97 mm); the difference came from the rim rule after the cut (shadow or background colour in the rounded rim): on A it found 1.06 mm, on B nothing. After that cut 2 mm is always trimmed (vinyl rim inset), so the image ends 2.75 mm inside the outer edge and a rim found within that is already outside the image. The rule now only counts when the rim reaches further than that. Yellow now A 295.6 / B 295.5 mm, with and without light correction. The measured rim is still reported (`rim_measured_mm`).
- **White paper on the white scanner lid is reported.** Who's Your Momma booklet pages 3 and 4 (lyrics, white to the edge): paper 252–254, lid about 230; the cut lay 4–6 mm inside the edge (293.9 and 296.2 mm against about 300) and the pages were judged GOED. When the paper just inside the cut is nearly as light as the background just outside it (less than 12 L on a side), the page now gets TWIJFEL: "white paper on the white scanner lid (… edge): the paper edge cannot be seen clearly, so the size may be too small; scan it again with dark paper behind it". With dark paper behind it nothing is said. Cutting itself is unchanged.
- Checks: `Tests/check_disc_loose_edge.py` (shadow in the rim), `Tests/check_white_paper_on_lid.py`.

# 0.5.56 — The side of a record scan from the tracklist on its label

- **Who's Your Momma 2016 silver: scan 0014 (label side B) was put with side A.** White label on clear silver vinyl, "SIDE TWO" underlined. The side lettering was read on a reduced copy (2200 px, the label about 730 px) and came out as "SIDP. ONF"; from the scan itself it reads "SIDE TW" (the underline runs through the O). No side was read, so the scans were split by scan order and the label scan of side B joined side A. Three changes: (1) the label is cut from the scan itself and read at 1600 px; (2) a side word whose last letter(s) are lost (ON, TW, THR, FOU) still counts, since its start is unambiguous; (3) new fact: the titles printed on a label are the tracks of that side on Discogs (A1–A5 side A, B1–B6 side B); at least two titles of one side and none of another give the side. Who's Your Momma 2016 silver: side A 0009–0013, side B 0014–0018 ("moved here: its label reads SIDE B"); 2022 pink unchanged and correct.
- **A sticker edge is found when the first cut lies past it.** Who's Your Momma 2016 silver, the sticker on the shrink wrap: its printed frame lies about 0.5 mm closer to one edge, the first cut lay 10–12 px past that edge, the sticker colour was measured half on white and half on gold, and that edge was not found: a white strip of 0.4 mm stayed. The sticker colour is then measured deeper inside (inside the frame it is the same sticker). That edge now lies on the sticker; corners and the other edges unchanged.
- Check: `Tests/check_label_side_tracks.py` (the sticker fix was checked on the real scan; a synthetic copy of the fault could not be made).

# 0.5.55 — A label cut from the side is its own size

- **The separate label is the label, not the retouch.** When no scan shows the whole label, the separate label is cut from the merged side. On that side the label is already enlarged 1 mm all round (the label +1 mm retouch), so the separate label came out 2 mm too large: For Bitter Or Worse 2021 gold A/B 101.1 / 101.0 mm, against 99.2–99.7 mm for a label from a separate label scan. The enlargement is a scale of the paper around the label centre; the separate label from such a side now gets that scale back. For Bitter Or Worse 2021 gold: A 99.1, B 99.0 mm (both GOED). The side itself is unchanged. This also holds when the label is decided again later (turned): the processing record of the folder says whether the side was enlarged.
- Check: `Tests/check_label_from_side_size.py`.

# 0.5.54 — Side A and side B of one record are the same size

- **One record, one size.** Side A and side B of the same record came out different: Urban Solitude 2023 moss green 295.1 / 293.4 mm, Hotel New York 2016 red 295.1 / 293.8, Together Alone 2016 black 294.6 / 293.9. Same results in the archive and in a new run, so this was the app, not chance. The outer edge of the record was measured the same on both sides (moss green 300.60 / 300.44 mm). The cut was not. Sleeve looked for the inner edge of the rounded rim in 72 directions and took the smallest distance. Depending on the light, a direction found either the outer edge or a step inside the rim: the rim catches the light from about 2.2 mm in on the lit side and only from about 1.2 mm in on the shadow side. A few directions where the outer edge itself lay inward also counted (moss green B, 340–350°: 1.1–1.3 mm). How many directions found which edge set the size. A record is now cut 0.75 mm inside its measured outer circle. After the 2 mm vinyl rim inset the image ends 2.75 mm inside the outer edge, past the rounded rim, at the size side A already had in the archive.
- New sizes (A / B): Together Alone black 294.5 / 294.4, Urban Solitude moss green 295.1 / 295.0, Hotel New York red 295.6 / 295.5 mm. All GOED. The outer 1 mm of each new side varies no more than the archive sides do (no shine or shadow from the rim). CDs are unchanged.
- Check: `Tests/check_disc_loose_edge.py` (a dent in the outer edge, and shine on 10 or 150 degrees of the rim, do not change the cut; both fail on 0.5.53).

# 0.5.53 — Inserts without sleeve scans; a failed barcode read is said

- **Two sheets with the same layout are not a second scan round.** Queen For A Day 2021 has a lyric sheet for side A and one for side B with the same photo and logo; the second sheet was taken for a second scan of the first and stayed open. A real second scan round brings every printed piece back at the same place; these two sheets share nothing on their lyric quarter (0 points). That is now required.
- **The record without a sleeve: a loose sheet is an insert.** When the record sides are scanned but no stack matches the Discogs cover photo and no barcode is found, a loose sheet of at most one sheet size is an insert. Queen For A Day 2021: two lyric sheets; For Bitter Or Worse 2021 gold: the two sides of one sheet. All four processed: GOED. Only when Discogs gave photos to compare with.
- **A failed barcode read is not "no barcode".** Graduated Fool 2022 green 0009 once returned nothing and the back stayed an open slot; the same scan reads its barcode in 2.8 s (5.8 s with three at once) in every later run. When reading itself fails (longer than 120 s, an error of the text recognition, no readable answer), Sleeve now tries once more; if it still fails, the open slot says so and why ("the barcode could not be checked on … (reading the scan took longer than 120 s): this may be the back; sort the scans again to read it once more"). A scan read without a barcode is not a failure.
- **A sheet with small text is set upright on that text.** The lyrics side of the For Bitter Or Worse 2021 gold insert (light lyrics on dark paper) stayed a quarter turn off. Three causes: (1) text recognition was in its fast mode after a cold start, and fast reading does not read that text; (2) on the whole sheet, reduced to 2200 px, the text is too small to read at all; (3) Sleeve then used a Discogs photo match that was degenerate (150 points on the photo of the record, scale 0). A match with scale 0 now never gives an orientation (as when sorting the slots), and when nothing readable is found on the whole sheet, a full-resolution piece from the centre is read with the same rule (lyrics side: 1685 word characters at 270 degrees against 566 at 90). Booklet pages in the archive that were set upright on a Discogs photo or a face stay as they are.
- **Inserts are numbered in scan order.** Two parts are processed at once and the one that finished first got the name without a number (Queen For A Day 2021: "_insert" was the side B lyric sheet, scans 35-38). The n-th part with the same name in the order of the slots now gets "_n".
- The app's own slots for the 14 releases and 4 booklets of Together Alone, Urban Solitude, Graduated Fool and Hotel New York still equal the archive: 18 of 18. Checks: `Tests/check_insert_sheets.py`, `Tests/check_barcode_read.py`, `Tests/check_upright_numbering.py`.

# 0.5.52 — A stitched or watermarked file is not a scan

- **Files made by a stitching or watermark program are left out of the stacks.** In the 2022 scans of For Bitter Or Worse 2009 three older composites lay next to the real scans: "Scan 8 Panorama.jpg" (PTGui Pro 12.15, trial watermark "www.ptgui.com") and "Scan 10_stitch.jpg" / "Scan 12_stitch.jpg" (Microsoft ICE). They went into the stack of side A, the watermark ended up in the result and side A was judged GOED. Such a program writes its name in the EXIF field Software; a scanner writes its own program (Apple Image Capture) or nothing. A file made by PTGui, Microsoft ICE, a panorama/stitch program, Hugin, Autopano, Photomerge or a watermark program now gets its own open slot ("made by …, not a scan: left out of the stacks"), and a part that still contains one is never simply GOED. An edit in Photoshop is not counted as such.
- For Bitter Or Worse 2009 side A from the real scans only: GOED, no "www.ptgui.com" found by text recognition (the earlier result had it five times). None of the 336 archive scans of Together Alone, Urban Solitude, Graduated Fool and Hotel New York has a Software field: their slots and results do not change. Check: `Tests/check_derived_files.py`.

# 0.5.51 — Slots: sticker on the shrink wrap, a nearly blank piece of a sheet, booklets

- **A rounded shape in the cover print is not a sticker.** On Together Alone 2016 black the sticker on the shrink wrap (scan 0001) was not given its own slot, because a tile in the cover photo (scan 0002) also looked like a small card with rounded corners. The shape found is now compared with the other scans of that stack: a shape in the print is on them too (0.91–0.98), a sticker on the shrink wrap is not (0.23–0.25). Only a shape that is nowhere else counts as the sticker.
- **A nearly blank piece of a sheet stays with its sheet.** On the back of Urban Solitude 2025 crystal clear, scan 0007 is almost only cream paper (7–10 matching points with the scans before it), so a new stack started and the back was split into a back and an "insert". Two consecutive stacks that are each not yet a whole sleeve are joined when a scan of the second really overlaps the first (at least 15 points, and at least 0.35 x the median within those stacks) and together they cover exactly one sheet (305–470 mm both ways). Two sheets without shared print stay apart.
- **Booklets scanned on their own are inserts.** With no record (no label side, no label scan) and no back (no barcode), several separate sheets are loose printed pages: every one is now an insert, also page 1 with the cover picture (it was named front, the rest stayed open). A single sheet alone stays as it is.
- The app's own slots for the 14 releases and 4 booklets of Together Alone, Urban Solitude, Graduated Fool and Hotel New York now equal the archive: 18 of 18 (was 12 of 14 releases, booklets open). Check: `Tests/check_vakken_refine.py`.

# 0.5.50 — Paper edge confirmed by texture where the colour cannot show it

- **A label nearly the colour of the vinyl: the paper edge is also confirmed by texture.** On Paradise And Back Again 2022 (orange vinyl, separate label scans at 300 dpi) the label and the vinyl have almost the same colour on part of the rim, so the colour change confirmed the edge in only 78% of the directions (80% needed) and the sharp label was never placed. Paper is smooth along the circumference, vinyl is grained: where the colour gives no edge on the ellipse, a direction now counts as confirmed when the texture changes within 0.35 mm of that same colour ellipse. Only in the refined measurement (when the first one fails); the ellipse itself still comes from colour points only, the 80% coverage, the per-sector and roundness requirements stay. Measurements that already passed do not change.
- Paradise A/B: confirmed at 99.29 / 99.08 mm (record sides: 99.16 / 98.96). 28 label scans of earlier releases plus Queen For A Day and For Bitter Or Worse: exactly the same result. Without a texture difference, or with a texture edge beside the colour edge, the label stays refused. Check: `Tests/check_label_texture_edge.py`.

# 0.5.49 — Paper edge confirmed on tightly cropped separate label scans

- **The paper edge of a label is now also confirmed on a separate label scan cut tightly around the label.** On Queen For A Day 2021 (300 dpi, label scans of ±108 x 114 mm around a 99 mm label) the sharp label was never placed on the record sides. Two causes, both in the measurement for the 1 mm retouch: (1) the refined measurement, meant for an edge whose first lasting change lies on different features per direction (light paper fibre here, a thin shadow there), had to pass the same strict first ellipse fit (80% within 0.35 mm) and never started; it now starts from a consensus within 0.7 mm, the same margin in which it then measures the edge again, with all its other requirements unchanged; (2) the colour outside the label was read 7-8 mm beyond the edge, and where that lies outside the scan the image fill is black, so a real edge from a black label to white vinyl seemed to move the wrong way; the outside colour now comes only from points inside the scan.
- Queen A/B: confirmed at 99.2 / 99.09 mm, equal to the independent label measurement. Paradise 2022 (label art up to the edge, nearly the colour of the orange vinyl on about a quarter of the rim) stays refused. 28 label scans of earlier releases: exactly the same result. Check: `Tests/check_label_tight_scan.py`.

# 0.5.48 — Separate label scan: side read again after a cold start

- **The side of a separate label scan is read again when text recognition was still starting up.** When sorting scans into stacks, a separate label scan goes to the side printed on the label (SIDE A / SIDE B), read in 8 rotations with 30 s each. The first label scan of a run can fall in the cold start of accurate text recognition (For Bitter Or Worse 2009, Scan 16: 60 s; after that 3.7 s per scan). Rotations that timed out read nothing, and because the A and B labels are printed almost the same, the scan stayed with side B. Now, when nothing was read and a rotation timed out, Sleeve warms text recognition up once (up to 180 s) and reads all rotations again.
- **An unread label side is said, not hidden.** When the side still cannot be read and the scan already lies with a side, it stays there and that slot now says "is a separate scan of a label whose side could not be read: left here, check it". Check: `Tests/check_label_side_cold.py`.

# 0.5.47 — Faint paper edge no longer gives doubt

- **A faint darker edge on white paper is noted, not doubted.** Paper within 0.8 mm of the cut was compared with the paper 2.5–4.5 mm further in, and 6 levels (out of 255) darker on two parts of a side gave TWIJFEL. On the booklets of Hotel New York (page 3, top: 13), Urban Solitude (pages 2 and 3, right: 9 and 14) that edge is hardly visible at full size and was judged negligible; a real strip of background measured 40. Now a side gives TWIJFEL from 20 levels; between 6 and 20 the measurement is written in the result ("paper slightly darker near the cut … not visible") and the part stays GOED. Check: `Tests/check_paper_edge.py`.

# 0.5.46 — Transparent vinyl, sharp labels, sleeve edge line, colour panel and sRGB

- **Light correction for transparent vinyl.** Per scanner column the light falloff of the glass is measured (profile `Resources/Tools/scanner-lichtkolom.json`) and removed before partial scans of transparent vinyl are merged. Off by default; set per release (Discogs "transparent", or your choice in the release screen).
- **The sharpest whole label on every record side.** The label is cut from the scan with the sharpest complete label, aligned on points inside the label and placed on the merge; where another scan is clearly sharper, that part of the label comes from there. Optional retouch: paper label and print enlarged by 1 mm, only when the native paper edge is measured all around.
- **Soft paper edges confirmed by a second measurement.** On metallic gold and silver vinyl the label edge shows a different feature per direction (light paper fibre, a soft lifted edge, a thin shadow line), so the strongest gradient jumped up to 0.3 mm and the edge was seen in only 74–79% of the directions. When that falls short of 80%, the edge is measured again as the midpoint of the transition; it counts only when that sees the edge all around and gives the same ellipse (diameter within 0.2 mm, centre within 0.15 mm). The mask keeps the shape of the first measurement. Together Alone gold B and Graduated Fool silver B: label placed and enlarged. New check in `Tests/check_label_material.py`.
- **Dark line along a sleeve cut trimmed.** A thin dark line along at least 90% of a side of a vinyl front or back is cut away, at most 0.5 mm. Partial lines stay. Switch: `SLEEVE_EDGE_LINE=0`. Check: `Tests/check_edge_line.py`.
- **Colour panel.** Brightness (−10…10) and Vividness (0.8…1.3) next to the photo colour. A backlit reference photo (black paper label against the window) no longer sets the exposure. The transition at the label edge is narrower (no coloured band). Check: `Tests/check_colour_panel.py`.
- **sRGB profile in every new PNG** (scan and colour), inserted without re-encoding. Matching the colour of side A and B kept dpi but dropped the profile; it now keeps both. A renamed copy stays byte for byte the same. Check: `Tests/check_icc.py`.
- **Sticker orientation.** Dark stickers (black relief on black) are only read by accurate text recognition. When that was still starting up (cold start up to 98 s, after that 0.4 s) the route fell back to fast reading after 8 s and read nothing. It now tries accurate reading once more with time to start up.
- App name: Sleeve (formerly the test build "Sleeve Transparant"), bundle ID `com.repriselabs.Sleeve`.

# 0.5.45 — Tone measured on the part only; partial scans laid on each other locally; scan order per name

- **The coarse tone is measured on the part itself, 2.5 mm inside the found edge.** Partial scans are blended on a very coarse tone (2.5 mm). Along the edge that tone also counted the lid and the shadow next to the part, which differ per scan, so each scan brought another haze into the edge and, where the scans change, a small step (Queen For A Day 2021 back, left and right edge in the middle: a dark block and a step). Fact now: what lies outside the found edge never reaches the result, so it does not count in the tone either. Sleeve finds the edge on the plain merge (the same edge finder as the route afterwards), measures the tone only from 2.5 mm inside it (the shadow size of the edge cleaning), and leaves everything outside the edge exactly as before (the edge finder afterwards looks at that picture too). Where no edge is found, or a scan sees almost none of the part, the old measurement stays. Same rule for sleeve, insert, fold-out, record (the centre hole is not part) and CD.
  - Queen 2021 back: the dark block and the step in the middle of the left and right edge are gone. Deena back: GOED again (311.6 x 311.6 mm). Queen A/B: the two sides of the record are now 0.2 mm apart (294.7 / 294.9), were 1.6 mm.
  - Reference test, all 18 releases (no FOUT, no verdict changed except Graduated Fool back): 23 sizes changed, 16 by at most 0.5 mm, 6 by 0.5–1 mm, 1 by 1.6 mm (Queen 2021 A, a record that gets closer to its B side). Deena CD, Together Alone CD and the three promo CDs: all the same as recorded.
  - **Known limit: Graduated Fool front.** The left edge of that sleeve is almost invisible (silver on a white lid) and the edge finder has several candidates there (7.9 / 8.2 / 10.4 / 11.2 mm). With the rule it picks another: the cut is about 1 mm wider, a thin white strip of lid stays at the left, and the back goes from GOED to TWIJFEL ("front and back differ"). Without the rule the cut was already 0.8 mm too wide. Scan that front again with a dark sheet behind it.
- **Partial scans are laid on each other locally.** A sleeve does not lie equally flat in every scan: along the edge the same paper edge can differ by tenths of a millimetre between two scans (Queen 2021 back: 0.7 mm). The optical flow between each pair measures it where there is print or edge; each scan moves to the average of the scans at that place (with 3 or 4 scans a third or a quarter of every pair difference; before, always half, which moved 3–4 scans 1.5–2 times too far). Where nothing can be measured or the difference is below 0.15 mm, everything stays as it was. Switch: SLEEVE_LOCAL_ALIGN=0.
- **Scan order: a counter per name is respected.** The scanner numbers every scan, and that continues when you give another name in between (queen_..._0017, queen_sidea_label_..._0018, queen_..._0019). When two series with their own name each count again over the same numbers (us_white_sidea_..._0001 to 0004, us_white_sideb_..._0001 to 0004), the name is the order. Before, only the last number counted: all the 0001s first and the parts mixed (us_new_white_back3: 10 stacks, now one per part). New check: Tests/check_scan_order.py (in scripts/check.sh).
- Thumbnails carry the whole folder in their name: two scans with the same name from different folders no longer read each other's thumbnail.
- Half-resolution copies of a very large set are always removed afterwards, and no 0 dpi is written when the scans have no resolution.
- Sticker: a round sticker gets angle 0 (it does not stand crooked); when the edge lies inside the frame the shape shrinks with it (before the corners of the frame stayed instead of round corners).
- App: the option "Level the tone of plain light vinyl" is only offered for side A–D (side E and F do not exist).
- **Faster:** at full resolution the merge no longer computes a small copy of the whole tone blend that was thrown away anyway (only the coverage is needed). Queen 2021 back: 146 s to 102 s without the rule; the rule costs about 27 s more per part (edge search on half size, a plain merge on a quarter). Deena (1200 dpi, 3 parts) 18.5 minutes in 0.5.44, 22.5 now: the rule and the other changes take more time on the big releases.
- Stitch cache key of the reference test: the part and the switches are in it. Test switches (not for use): SLEEVE_TONE=0 (rule off), SLEEVE_LOCAL_ALIGN=0.
- Reference test of 15–16 November, all 18 releases: no FOUT, no part lost. Not recorded as new reference (sizes changed by up to 1.6 mm; not approved by André).

# 0.5.44 — Sticker: no shadow line along the edge

- **A thin dark line along one edge of a sticker is cut away.** The edge of the sticker can throw a shadow of a few pixels on the plastic sleeve (Queen For A Day 2021, bottom: 3 px at L 25–37 next to 58 on the sticker). Its colour was still close enough to the sticker to stay. Fact now: when the outermost pixel that would stay is clearly darker (15 L or more) than the sticker 3–6 px further in on the same side, it goes too (at most 5 px per side). Checked on 7 stickers: on three a dark edge line went, nothing of the print.

# 0.5.43 — Fix for the vinyl tone option; night test all the same

- **Fix: "Level the tone of plain light vinyl" could put random values in the picture.** The step that maps the measurement around the record back onto the flat picture (cv2.warpPolar, inverse) sometimes filled in garbage, on a CD reported as "90 L lighter". Sleeve now maps it back itself; the same picture gives the same result every time. Do not use the option in 0.5.42.
- **Option tested on every record and CD of the reference test** (with the fix): size and verdict the same everywhere. Lighter by at most 5.9 L on plain light vinyl (Queen 2021 A/B 4.1/5.1, Urban Solitude white 4.3/5.9, Queen old 5.4/5.8, Hotel New York yellow 4.7/4.7). Left alone: black, blue and green translucent vinyl ("only light vinyl"), and printed CDs with more than one colour. Light one-colour CD prints are levelled by 2.6–3.2 L if the option is used on them; the app only offers it for record sides.
- **Full reference test (night of 14 November, 0.5.41): all 17 releases the same** as recorded (22:08–01:28). The rule "an edge that could not be seen gives doubt" (0.5.37) turned no part of the reference into doubt. Queen For A Day 2021 new scans recorded as queen_paars: 7 of 7 GOED (not yet approved).

# 0.5.42 — Option: level the tone of plain light vinyl

- **New option when reprocessing a record side: "Level the tone of plain light vinyl".** White vinyl can show faint grey patches from the scanner light (Queen For A Day 2021 side A, top right: lightness 96.5 where the rest at that distance is 99.2). Sleeve measures the lightness of the vinyl around the record at each distance from the centre (0.5 mm across, 1 degree around) and makes darker spots as light as the vinyl at the same distance. What is the same all the way round stays as it is (the rounded rim, the run-out), and grooves, dust and scratches stay as scanned: the three colours get the same factor, only lighter, at most 8 L. Only for plain light vinyl (90% within ΔE 12 of one colour, lightness 60 or more); the label is left alone. Off by default; the result says when it was used and by how much.
- Queen 2021 side A with the option: the strip at the top right from 96.5 to 98.5, nothing around it lighter than before; GOED, 297.9 mm, as without.
- Not a content-aware fill: nothing is drawn that was not scanned.
- Reference: Queen For A Day 2021 new scans added as case queen_paars (Discogs release 19274500).

# 0.5.41 — Arranging twice as fast; Queen For A Day (2021) arranged by itself; sticker edge per side

- **Arranging is about twice as fast.** Each Discogs photo is measured once instead of once for every scan, and the scans are made small and read for a barcode three at a time. Queen For A Day, 27 scans at 600 dpi: 68 → 33 seconds (measured while another test ran), the same slots and names.
- **Scan order from the number at the end of the file name** ("…_0018.tif"): label scans no longer sort after everything else.
- **A front needs the cover at full size.** A Discogs photo counts as a cover photo only when the cover fills it (at least 70% of its width), and the cover must show at least 250 mm wide on an LP scan (96 mm on a CD). The two lyric sheets of Queen For A Day print the cover small; they are inserts, not fronts.
- **A sticker is checked before insert/inside**, so a sticker scan is never called insert.
- **Sticker edge per side.** The cut moved in until the band just inside it had the sticker's colour, measured over all four sides together; one side could keep a hair of background (Queen: 6–8 pixels of grey along the bottom). Each side is now checked on its own. Checked on 7 stickers: only background goes.
- Queen For A Day 2021, new scans (white vinyl on purple, 4 + 1 per record side, sticker): all 27 scans in the right slot by themselves; 7 of 7 parts GOED.
- Test switch (off by default): SLEEVE_GLASS_RECORDS=1 applies the glass light pattern to records too.

# 0.5.40 — Arranging: barcode beats a cover look-alike; a sleeve turned half-way stays one stack

- **A barcode outweighs a cover photo.** A back can show the cover small; when one scan of a stack has the release barcode and another looks like the Discogs cover, the stack is the back (it was "conflicting facts").
- **A sleeve turned half a turn between its scans stays one stack.** The two halves share little print, which looked like "the cover printed again on an insert". A weak but real overlap now joins a stack that is not yet a whole sleeve, if the stack thereby becomes one (at least 305 mm both ways). Two 29 cm booklet pages never become a sleeve together, so they stay apart.
- Urban Solitude white, rescanned on 14 November (18 scans): all in the right slot by themselves, label scans with the right side. Reference arrange test unchanged.
- Found while comparing: a light yellow sheet is too light for white vinyl (a thin rim line stays), and a cream sleeve on the white lid has too little contrast (a strip of background on the front). Use purple or dark for those; the back on purple was right.

# 0.5.39 — Help: which sheet behind which part

- **Help has a table "Which sheet behind the part"**: black vinyl and dark sleeves on the white lid; white or light vinyl, sleeves, cards and inserts on a purple or dark sheet (not light yellow); translucent blue/green with an orange or yellow sheet, magenta/red with green, yellow with blue or purple, clear with matt black (all option A); the label in the middle of the glass on the white lid; a sticker on its own plastic sleeve. Plain, matt, no print.
- Checked: 4 quarter scans + 1 label scan give a record that is sharp everywhere. On Urban Solitude blue the label went from sharpness 30 to 1896; the vinyl itself (grooves, gloss) was already as sharp as it shows.

# 0.5.38 — Translucent vinyl (option A); a sharp label from a separate label scan

- **Option A for translucent vinyl.** Per position two scans without moving the record: one with the white lid (the true colour) and one with a coloured or dark sheet laid on the record (there the edge is visible). Sleeve tells them apart by the background along the scan border (white and colourless, or not), merges each set, measures the edge on the sheet merge, lays that merge on the lid merge (same record, same label: a shift and turn, scale 1, on matching points) and cuts the lid merge with exactly that circle. Urban Solitude blue side A: 297.3 mm instead of 298.7, and the light streak of the rim (the white lid shining through) is gone.
- **Arranging:** a sheet scan lies at the same place as its lid scan, so it no longer starts a new stack; it joins the stack it matches best. All 9 scans of side A land in one slot. Only scans that show the rim of a record are paired this way (sleeve scans can have the white lid along some borders and print along others: Deena inside); the arrange test stays as it was.
- **A sharp label: one extra scan with the label in the middle of the glass.** In the quarter scans the label lies against the edge of the glass and is blurred all over; put the extra scan in the same slot and the label comes from it (the sharpest scan wins on text): 10× sharper on Urban Solitude blue. Scanning guide and Help say so ("4 + 1" scans per record side).
- **Sheet colour:** for white or other light opaque vinyl a purple or dark sheet; a light yellow sheet shows the edge of white vinyl too faintly (Urban Solitude white side A: a thin line of the rim stayed, 0.6 mm per side). Yellow is for translucent blue and green.

# 0.5.37 — An edge that could not be seen is now doubt; Help and scanning guide for stickers

- **A side whose edge could not be seen gives doubt.** Sleeve already knew when an edge of a sleeve or card was not visible along most of its length (it then placed that side by the known size), or when the edge of a record or CD was not visible at some of the 36 places around it. Without a reason the route still reported GOED. Now: "the left edge could not be seen along most of its length; placed by the size of this part" or "the edge of the record could not be seen at 3 of 36 places (at 20, 30, 40 degrees)", each with "How do I fix this?".
- **Help:** arranging now explains the Inlay, Insert/Inside and Sticker names; a Stickers section on how to scan them.
- **Scanning guide:** stickers (one scan on the plastic sleeve, flat, lid closed) and the two new messages.
- Not yet measured how many parts of the reference test this turns from GOED into doubt: that is tonight's full test.

# 0.5.36 — Stickers recognised when arranging; strip stickers without a frame

- **A sticker scan gets the Sticker slot by itself.** Fact: a small closed shape with rounded corners, or a circle, on an otherwise empty scan (its plastic sleeve): at most 15% of the scan. A CD booklet or card has sharp corners and a CD is a 120 mm circle, so those are never called sticker. Checked on the reference test: no CD card became a sticker.
- **Strip stickers without a frame** ("new album"): the cut moves in from the found edge until just inside the cut is the colour of the sticker, not of the background. This also removes the thin strip of background that could stay along a framed sticker. Corners are checked on colour only where a pixel is clearly background.
- Dark moss-green Music On Vinyl stickers (from 2025): macOS cannot read the text, so they come in doubt; choose the turn yourself.

# 0.5.35 — Stickers

- **A sticker is cut out from its own scan** (Sticker slot; the sticker sits on its plastic sleeve). `scan_sticker.py` works on facts: a closed rectangle with rounded corners (the printed frame of a Music On Vinyl sticker), with the sticker's edge at the same distance all around it (found on all four sides at once, the nearest edge that is clear on every side); or a closed rounded rectangle that is itself the edge (a strip without a frame); or a round edge that runs all around, perpendicular to the radius, measured in 180 directions. The shape of the frame, made larger all around, gives the corners; corners are then checked on colour (the corner of a sticker can be rounder than its frame). Saved with transparent corners and the size in mm.
- **Upright on the text:** artist and title of the release (Discogs), or other clearly readable text; a round sticker is set upright to the degree, like a record label. Dark stickers whose text macOS cannot read give doubt with the turn choices.
- Tested on André's 7 examples (6 framed rectangles, 1 round; chat images without resolution): all cut cleanly; 5 of 6 set upright on the release text.
- Help: Sticker in the scan table, and two messages explained.

# 0.5.34 — A faster reference test; the CD inlay is named when arranging

- **Quick test for merging** (`Tests/feiten/snel.py`): for every part of the reference test, only the choice "which partial scan where" is computed at working size, with the code of now and of the last commit, and compared. A few minutes per release instead of a full run; it ends with the releases that need the full test.
- **The full test reuses merged images** while the merging code is unchanged (cache, at most 3 GB, and only while at least 8 GB stays free), and `--hoezen` makes and compares only sleeves and sheets when the quick test says records and CDs are unchanged.
- **The CD inlay gets its name when arranging.** A jewel case has exactly two cards of ±150 mm: the back and the inlay. Once the back is found (barcode), another loose scan with such a card is the inlay. A square 120 mm card can be insert, inside or the back of a promo: no name.
- Tried and not kept: letting a seam move up to 15 mm where two partial scans differ on it (to hide a step in a line where a sheet did not lie flat). It fixed one insert but moved found edges by 1 mm or more on others (Deena back +1.3 mm, Queen insert −0.8 mm). Scanning flat solves the cause; Sleeve does not hide it afterwards.

# 0.5.33 — Seam levelling as an option

- **"Level tone across the seams"** in Reprocess Part… For a light or dark band where two partial scans meet. Seam levelling was switched off in 0.5.29 because it moved the found edge (Queen insert 1.2 mm). Now Sleeve first merges as usual and finds the edges on that; then it merges a second time with the tone levelled and takes only the pixels from that version, with exactly the same cut. If the two merges do not lie on exactly the same canvas, the normal result stays and you get a note. Tested on the Queen insert: same size to the pixel (303.7 × 308.7 mm), tone corrected smoothly by about ±4 levels. It takes about twice as long, so it is only for a part that needs it.

# 0.5.32 — Records cut on the flat vinyl; real circles; Help in the app

- **A dark edge along a record is cut off.** The rounded rim of a record shows as a darker band (the shadow of the curve) that runs gradually into the flat vinyl. The cut was on the first jump inside the rim, which left up to ±0.8 mm of that band on light vinyl (HNY side B, yellow). Sleeve now measures, in 24 pieces around the record, where the vinyl has the colour of the flat record again (within 3 ΔE of the record 3 to 5 mm in) and cuts there; the median of the 24 pieces counts, because the scanner light comes from one side and the rim looks wider on the shadow side. Only a darker rim counts: a lighter one is the lid shining through translucent vinyl, or gloss, and that is real record (blue vinyl would otherwise lose 1.5 mm of real vinyl). Checked on all 16 record sides of the reference test: only HNY side B changes (298.1 → 297.4 mm, close to the 297.3 approved with 0.5.28).
- **Records and CDs are cut as real circles.** OpenCV drew the large mask as a 72-sided polygon, up to 0.13 mm inside the circle between its corners (small kinks along the edge). Now round to 0.002 mm.
- **Inserts and the inside get a name when arranging.** A release has one front and one back. Once both are found, every other sheet that is not a record is an insert, or the inside of a gatefold when its scans together cover more than 58 cm (an opened gatefold is ±62 cm; a 30 cm sheet in four scans covers 33 to 46 cm of glass). If the release has an inside, no other stack is called insert (a loose piece of the inside would otherwise be named insert). Reference arrange test: no scan in a wrong slot; Fake, Fire, Urban Solitude white and green are now completely right (10 of 17 in all). A stack that looks like the cover but whose scans cover less than 305 mm one way can't be the sleeve (a print of the cover on a smaller sheet), so the real front keeps its name. CD backs and inlays stay unnamed: both are ±150 × 118 mm and promos have no barcode.
- **Help in the app** (Help button, or ⌘?): the scanning guide, how many scans per part, how arranging works, and every doubt message in plain words with what to do about it. In the Final Check, each doubt reason has "How do I fix this?", which opens that explanation right under it.

# 0.5.31 — Arrange Scans sorts the scans itself

Arranging meant dragging every partial scan into its slot (16 to 30 drags per release). Sleeve now does the sorting; you check it.

- **Stacks first.** Partial scans of one part share print, so Sleeve matches them on small copies (2 px/mm, scale 1: same scanner, same dpi) and walks them in file order, the way you scan (front, back, side A, side B …). A new part starts where a scan has no overlap with the stack so far, where it lies at the same place on the glass as a scan already in the stack (side B after side A, two identical inserts), or where it matches much more weakly than the stack does (the cover printed again on an insert). File order sorts like the Finder: `00.jpeg` before `00 1.jpeg`.
- **Then names, only on facts:** the barcode makes the whole stack the back (and the stack that matches the same Discogs photo is the back scanned again); the Discogs cover photos make the front; the continuous rim of a 30 cm record makes a side; a 120 mm disc makes the CD. Sides get A, B, C, D in scan order; after processing, Sleeve reads the letter on the label and doubts if it differs.
- **No name when it is not certain.** If more than one stack looks like the cover (an insert with the cover on it), none is called front. A stack without a name gets a slot that says "choose the part" with the reason; one click instead of four drags.
- **Move a whole slot** to another slot with one menu, for a part that came in two stacks.
- Measured on the 17 releases of the reference test (`Tests/feiten/indeling.py`, a few minutes, nothing processed): no scan in a wrong slot; 6 releases completely right; in the others the stacks are right but inserts, an inside and CD backs without a barcode on Discogs have no name; Deena's inside comes in two stacks.

# 0.5.30 — Five bugs fixed: decisions, rotating, remembered choices, a rare merge crash, record colour

Found in a bug hunt through the facts route (14 November); each one reproduced first, then fixed and checked.

- **A decision on the second insert no longer overwrites the first.** Two inserts of one release get the same name (`_insert` and `_insert_2`). Answering a question on the second one rewrote `_insert.png` with the second image, so one insert was lost. A decision now replaces exactly the file you decided on.
- **Rotating works without Discogs text.** With no Discogs link (or Discogs not reachable), "which way is up" offered 90/180/270, but the choice was ignored and the same question came back. It is now applied.
- **A remembered decision belongs to the scans you saw.** Decisions were remembered by file name only. A new scan with the same name in the same folder silently got the old "keep as it is" and was reported GOED. The size and date of each scan are now remembered with it; a replaced scan is judged afresh.
- **Merging no longer crashes at certain image heights** (new in 0.5.29, about 1 in 250 parts): the last band fell outside the reduced depth map. Results for every other height are identical.
- **New Release always starts in Process Scans.** After Adjust Color, a new release opened in Adjust Color.
- **A record side made again after a decision keeps the colour of its other side.** Side A and B are matched once after a run; a side remade after a decision came back with the scanner's colour. It is now matched to the other side (which stays as it is). The colour matching also no longer turns a side black when too little vinyl is visible.

# 0.5.29 — Sharp small text on stitched sleeves, no patchwork on vinyl, light falloff of the glass removed

Found on the Urban Solitude scans on a purple sheet (12–13 November), checked against the full reference test.

- **Small text comes from the sharp scan.** The threshold for "this is print" was computed on a quarter-size image and came out about 100 times too high, so small grey text counted as plain paper and a blurred partial scan could win there. Now, where one scan is clearly sharper (1.8×), the whole block of text around it (±1.5 mm) is taken from the scan that is sharpest there. Elsewhere on a sleeve the choice is as in 0.5.28, so the found edges do not move.
- **No more patchwork on vinyl.** On a record, "sharpness" in the grooves is only gloss. Away from the label and the rim, the partial scan in which that spot lies furthest from the edge of the glass is used. Side effect (approved): a narrow strip (±1 mm) of the rounded rim of the record is now in the image; cutting exactly on its inner side follows in 0.5.30.
- **The light falloff of the glass is measured and removed on sleeves.** On this scanner the right part of the glass is 2–3% darker, in every scan. Sleeve measures that from even areas in all partial scans together and removes it before the scans are matched; it is saved next to the scans (`.sleeve-glas.json`). Not yet for records (translucent vinyl takes the colour behind it).
- **A strip of background along one part of an edge is cut off — only on a coloured sheet.** When a sleeve lay slightly differently in two partial scans, a grey strip of the sheet could fall inside the cut along part of one side. On a coloured sheet the side is now checked in 8 pieces and the worst piece counts (only the colour of the sheet, at most 1 mm). On the white lid the same check is done only where the paper of that piece differs strongly from the lid (dark or saturated print): a thin line of white lid along part of a side is cut off (Fire insert and back, Fake, Queen sleeve front); light print along the edge stays whole.
- Tried and not kept, after the reference test showed sleeves 1–2 mm smaller: a looser scanner-stretch correction, levelling the tone across seams (`SEAM_LEVEL`, off), cutting a record inward to its worst point, and checking edges in pieces on the white lid regardless of the print colour.
- Reference test: Urban Solitude green, blue and white on the purple sheet added; GF recorded for the first time.

# 0.5.28 — Scans on a coloured sheet: blank corners, faint print, clean edges; blue vinyl keeps its white label

Found on the first releases scanned with a purple sheet behind them (Urban Solitude green, blue and white, 12 November).

- **A scan without print is no longer left out.** A corner of a sleeve with nothing printed on it had nothing to be matched on and was dropped; the result then said "not scanned". Sleeve now places such a scan on its paper edges (`scan_edges.py`): the edges run straight on from the neighbouring scans, which fixes position and rotation. If the edges are not visible either, the result says which scan was left out and why.
- **Faint print is used.** When a scan fits nowhere, Sleeve looks again with raised contrast (for matching only). A page with very light lettering is now merged.
- **The shadow along the edge of each scan is measured, per side** (`shading_widths`): from the scan border to where the colour becomes flat, or to just before a jump (a paper edge). On a coloured sheet that shadow is up to 2 mm wide and was taken for the paper edge; sheets came out 4 to 10 mm too wide with a strip of background.
- **A sheet with a band of print along its edge is cut on the paper edge.** When two frames lie equally well on edges, the outer one wins, provided it is clearly larger (3 mm or more) and background is scanned outside all four of its sides. A black band along a sheet was cut off before.
- **White vinyl on a coloured sheet:** the background shines through the thin rim. Sleeve cuts where that tint ends. Only with a coloured background; on the white lid the cut is unchanged.
- **Blue vinyl no longer gets a blue-green label.** Matching the colour of side A and B divided two near-zero numbers for a colour channel in which the vinyl is black, and multiplied the whole image, label included, by the result. Such a channel is now left alone, and a correction larger than a scanner can explain (15 to 18%) is not applied at all.
- **Inserts of different sizes in one release** (a 29 cm booklet and a 30 cm sheet) no longer give doubt. Doubt only when two inserts are almost the same size (2.5 to 6 mm apart).
- **Inside with a single sheet in it** is cut as a sheet, with a note; the error text says to use Insert slots.
- **Adjust Color:** the record is located in your own photo by its label, and the label (the same paper in scan and photo) is used to match the photo's exposure to the scan. The colour is applied up to the measured edge of the label, so no dark ring remains.
- Insert size range 288 to 312 mm (was 290).

# 0.5.27 — A part that hangs no longer hangs the app; Discogs fetched once; a fixed reference test

- **No more hanging.** Each part has a time limit (15 minutes plus 1.5 s per megapixel of scans). A part that passes it is stopped with everything it started and reported as `NOT MADE: <part> – stopped after N minutes`; the other parts go on. Filling in the slots and matching the colour of side A and B have a time limit too.
- **Discogs is fetched once per address and remembered for an hour** (`scan_net.py`), shared by all parts. "Too many requests" (429) or a fault at Discogs is retried after a short wait instead of failing the part. Before, every part asked Discogs three to four times, close to its limit of about 25 requests a minute.
- **A fault at Discogs no longer throws away a finished cut-out.** If the text of the release cannot be fetched, the part is kept and you get doubt about which way is up, with the reason.
- **A decision is remade with the same facts.** Rotating or squaring a part in the Final Check now uses the same format, packaging and resolution as the first run (stored in `Studio-verwerking.json`). Before, a slim-jewel or cardboard-sleeve part was remade on jewel-case sizes.
- **In doubt about which way is up, Sleeve no longer turns the image.** It stays as it was cut out, and your rotation applies to exactly the image you saw. (A label set straight on its title is still shown straightened, and marked as doubt.)
- **Side letter on the label:** also read as `Side 1`, `A-Side`, `Kant A`, `Seite 2`; words from a title ("Side by side") do not count.
- **Dark sheet behind a card:** a dark, even sheet behind a CD card is no longer taken for the card or for print.
- Slots are also filled in from a Discogs master link.
- **Reference test for the facts route** (`Tests/feiten/reference.py`): approved releases are made again through the bridge and compared part by part (verdict, size in mm, upright angle, a small image print). See `Documentation/TESTS.md`.
- New: `Documentation/SCANNEN.md`, how to scan so that Sleeve does not have to doubt.

# 0.4.23 — Sleeve in English

- The whole app is now in American English: screens, buttons, messages, progress and the final check, following the approved glossary (release, cover, record, part, Final Check, Process Scans, Adjust Color, Rename Files; parts Front, Back, Inside, Insert, Insert Left/Right, Side A–D, CD, Unassigned).
- Internal signals between the processing steps are English too and changed on both sides at once (record:, cover:, orientation: unknown, done:, building full resolution:, fits best, name via Discogs failed, warning words, disk-space and incomplete-disc errors).
- Saved keys stay unchanged, so existing projects and queues still open (work modes keep their stored value and get an English title).
- File naming conventions (`_kleur`, part names in file names) and internal JSON names are unchanged.
- The reference set (formerly "gouden set") is now `Tests/reference/reference.py` with English output.

# 0.4.22 — Binnenkant insert_left/insert_right; release-zoeker voor losse titelwoorden

- De twee helften van een uitgeklapte binnenkant heten `insert_left` en `insert_right` (in de app "Inlegvel links" en "Inlegvel rechts"). Is er zo'n binnenkant, dan is "inside" bezet en heten losse tekstvellen `insert` en `insert_2`.
- Releasevoorstellen: grote losse woorden op de voorkant worden samen gelezen ("PLACES" + "TOGO"), de titel komt uit de trackregel met speelduur als die daarbij past ("Places To Go 3..47", "You &13..54" = "You & I"), en bij promo's met twijfel over de artiest telt de naam uit de credits ("Written by Anouk Teeuwe"). Places To Go en You & I vinden nu de juiste promo; alle 9 promo's in scans_2026 kloppen.

# 0.4.21 — Labelhoek: de rechte tekstregels hebben het laatste woord

- Na het rechtzetten (en na het volgen van een Discogs-foto) meet Sleeve de rechte tekstregels op het label zelf: letters worden tot regels samengevoegd, alleen lange, rechte, gevulde regels tellen (geen tekeningen of ronde randtekst), minstens drie moeten het eens zijn. Wijken ze nog 1,2 graden of meer af (`TEXT_LINE_MIN`), dan wordt dat bijgesteld. Hotel New York kant A stond 1,5 graden scheef: de Discogs-foto die Sleeve volgde, stond zelf scheef.

# 0.4.20 — Uitgeklapte binnenkant als twee vierkanten; doorzichtig vinyl als plaat

- Uitgeklapte binnenkant (twee panelen naast elkaar, in delen gescand): de scans worden één groep, ook als de uiteinden elkaar niet raken (meerdere sterke kwartslag-overlappen; bij een exacte kwartslag volstaan 25 passende punten, `MIN_INLIERS_QUARTER`). Het samengevoegde vlak (≥1,7:1) krijgt een kader van 2:1, en Sleeve slaat dat op als twee vierkanten, precies op de vouw gesplitst (`inside`, `inside_2`). Deena & Jim: kamer en bed, rechtop.
- Hoes of plaat: is de cirkel bijna even sterk als het vierkant (doorzichtig vinyl op het witte deksel), dan beslist het asgat midden in de cirkel (`centre_hole`). To Get Her Together kant A was als hoes verwerkt.

# 0.4.19 — Tekstvellen niet meer als plaat

- 0.4.18 gaf het ruimere hoeskader de randsteun van de zwakke papierrand. Daarmee won de cirkelzoeker en werden de Deena & Jim-tekstvellen als plaat uitgesneden. Hoes of plaat wordt nu weer beslist op de steun van het sterke vierkant (zoals in 0.4.17); het ruimere kader bepaalt alleen de uitsnede.

# 0.4.18 — Samengevoegde hoezen en vellen niet meer te krap bijgesneden

- Hoeskader: Sleeve zoekt het vierkant dat het best op de randen past. Bij een wit vel op het witte deksel is de papierrand zwak, en kon een gedrukte lijn met een tekstregel een kleiner "vierkant" vormen: Deena & Jim tekstvel verloor links, rechts en boven tekst (27% van het drukwerk viel erbuiten), Hotel New York-voorkant de ANOUK-balk bovenaan. Nu: valt er duidelijk drukwerk (randen in beide richtingen; lijnen en scannerstrepen tellen niet) buiten het kader (`INK_OUTSIDE`), dan neemt Sleeve per zijde de eerste duidelijke rand buiten het drukwerk, en vult de korte zijde aan tot een vierkant.
- Testset: de wachtrijtest stopt bij drukte netjes (na 120 s) in plaats van te crashen met een macOS-melding "Checks is onverwacht gestopt".

# 0.4.17 — Grote vellen in kwartslag-delen als één geheel

- Groeperen: een tekstvel of inlay dat groter is dan de scanner, scan je in vier delen en draai je steeds een kwartslag. Die delen werden niet samengevoegd. Bij het vergelijken telt nu de scannerrek mee (y/x ~0,9975, draait mee met de kwartslag; bij fijne tekst zakte de gelijkenis daardoor onder de grens), en vier delen gaan samen als álle paren een kwartslag verschillen, ook al overlappen de diagonale delen maar smal (`MERGE_WEAKEST`, `MERGE_STRONGEST`). Beide alleen bij kwartslagen (`QUARTER_TOL`): kant A en B van een plaat liggen in een willekeurige hoek en scoren anders even hoog (Graduated Fool). Deena & Jim: tekstvellen 10–13 en 14–17; To Get Her Together: inlay 9–12 en 13–16.
- Samenvoegen: elk deel werd via één ander deel geplaatst (opspannende boom); bij vier delen stapelden kleine fouten zich op één naad op (letters ~6 px verschoven). Nu worden alle delen daarna tegelijk bijgesteld over alle overlappen (kleinste kwadraten, `refine_placement`). Alleen als geen paar slechter wordt (`REFINE_SLACK`); paren die volgens de boom ver afwijken, tellen niet mee (`REFINE_MAX_ERROR`).

# 0.4.16 — Release-zoeker voor promo's en labels bij onbekende leesrichting

- Releasevoorstellen: als titel telt nu de tekst die op meerdere delen staat (hoes, achterkant, cd), zonder speelduur ("New Day 3.37" → "New Day"). Copyright-, credit-, UPC- en ISRC-regels tellen niet mee, ook als © als "@" gelezen wordt. Voorheen zocht New Day op "@ 2015 Goldilox, under the exclusive license…", de copyrightregel langs de cd-rand.
- Artiest: de grootste tekst die op meer dan één deel staat; "& DOUWE BOB" onder de naam hoort erbij. Ondersteboven gelezen tekst met onzinwoorden (">lnONV") verliest het nu van de goede leesrichting.
- ISRC: Sleeve leest het ISRC-nummer ("ISRC: NL-XA9-15-00003"). Discogs zoekt er niet op, maar staat het bij een gevonden uitgave (ook zonder landcode), dan staat er "ISRC komt overeen" en komt die uitgave bovenaan.
- Staat er "For promotional use only" of "Not for sale" op, dan gaat een promo-uitgave voor.
- Labelstand: vindt Sleeve de leesrichting van een label niet, dan wordt de gemeten scheefstand toch rechtgezet; de kwartslag volgt uit de Discogs-foto. Voorheen bleef het label dan scheef (Deena & Jim kant A op 600 dpi: 4,4 graden).

# 0.4.15 — Rechtere labels en minder onterechte meldingen

- Labelstand: de fijnbijstelling op de tekstregels mag tot 8 graden (`LABEL_REFINE`, was 4). Na de leesstand-zoektocht in stappen van 15 graden kan de rest tot 7,5 graden zijn (Deena & Jim kant B stond 6,1 graden scheef, To Get Her Together kant A 4,2).
- Eindcontrole: geen naadmelding meer bij platen. Groeven en de draaiing tussen deelscans gaven daar vals alarm; het label komt meestal uit één scan.
- Eindcontrole: een samengevoegde voorkant zonder leesbare tekst kreeg "nakijken", ook als een zeker passende Discogs-foto de stand daarna al had gezet (Graduated Fool, Hotel New York, For Bitter or Worse). Die vlag vervalt nu; zonder passende Discogs-foto blijft hij staan.

# 0.4.14 — Labels met een misleidend ontwerp en minder vals alarm in de eindcontrole

- Labelstand: is het label sterk scheef (de hoekmeting wordt als onwaarschijnlijk afgewezen) of is de leesrichting onduidelijk, dan draait Sleeve het label in stappen van 15 graden rond en kiest de stand met de meeste echte woorden (`reading_sweep`, `SWEEP_MARGIN`). Voor platen zonder Discogs-foto van het vinyl met een schuin logo of strepen (To Get Her Together stond ondersteboven en ~25 graden scheef).
- Eindcontrole: een verschuiving telt alleen bij een duidelijke match (`QUALITY_RESPONSE` 0,3) en niet als de uitslag tegen de rand van het meetvak ligt. Dat gaf op labels met weinig contrast vals alarm (tot ~130 px).

# 0.4.13 — Kantherkenning, eindcontrole op naden en fijnere labelstand

- Kanten herkennen: ook leesfouten van "SIDE" tellen ("SDEA", "S1DE B"), een schuin label wordt nog eens 15 en 30 graden gedraaid gelezen, en een label met alleen een losse letter (A, B, C, D, zoals Deena & Jim) wordt herkend door losse tekens uit te knippen en vergroot te lezen. Alleen hoofdletters tellen (een omgekeerde 'a' is geen A).
- Groeperen: scans met dezelfde gelezen kantletter die via overlap verbonden zijn, beginnen samen; een scan zonder leesbare letter komt daarna bij de juiste kant. Daarmee geen kant A en B in één onderdeel meer (Deena & Jim: A, B en C apart; TGHT: Scan 22 bij kant A).
- Labelstand: na de grove meting een fijnbijstelling op de tekstregels van ±1,5 tot 4 graden (`LABEL_REFINE`); kleiner is ruis van het ontwerp. Vooral voor platen zonder Discogs-foto van het vinyl (Wen d'r maar aan kant B stond 2,7 graden scheef).
- Eindcontrole: tijdens het samenvoegen telt Sleeve plekken waar een naad door tekst loopt met zichtbaar verschoven deelscans (hoes niet plat). Vanaf 3 plekken staat er een melding bij dat bestand in de eindcontrole. Bij platen zonder passende Discogs-foto van het vinyl meldt de eindcontrole dat de labelstand alleen op de tekst is bepaald.

# 0.4.12 — Rechte labels, schone naden, barcodes en automatische vinylkleur

- Plaatlabels recht: de scheefstand wordt op het label zelf gemeten (1600 px) in plaats van op de hele plaat verkleind tot 1200 px. Een gemeten scheefstand boven 12 graden wordt als meetfout genegeerd (`MAX_LABEL_SKEW`).
- "Hoes en plaat juist draaien" bij platen: wijkt de Discogs-foto minder dan 6 graden af (`MAX_PHOTO_SKEW`), dan alleen de kwartslag (de foto staat zelf scheef). Wijkt hij meer af, dan volgt Sleeve de foto exact (labels waarop de tekstmeting misleidt, zoals FIRE en Graduated Fool). Een exacte draaiing van een plaat werd voorheen niet uitgevoerd; opgelost.
- Naden: welke deelscan per plek wordt gebruikt, bepaalt de scherpste scan (met minder gewicht bij de scanrand). Een naadzoeker (graph cut, `SEAM_SIDE` 1200 px) mag de grens alleen binnen een strook van 40 px verleggen (`SEAM_CORRIDOR`), zodat die tussen woorden loopt. Alleen de heel grove toon (`TONE_SIGMA`) wordt tussen deelscans gemengd. Geen dubbele letters (Hotel New York), geen wazige scanranden (Urban Solitude) en geen blokken op goud vinyl (Together Alone).
- Releasevoorstellen: zo nodig worden alle scans gelezen, tot de eerste bruikbare barcode. Zoeken gaat barcode → catalogusnummer en tekst; logo's die als één woord gelezen worden, worden gesplitst (AnoukUrbanSolitude → Anouk Urban Solitude). Catalogusnummers uit drukwerkregels gaan voor grote losse tekst (TOGETHER ondersteboven → JIH13901); bij een barcode-treffer wordt het catalogusnummer van de uitgave getoond. Elke tekstherkenning heeft een eigen proces (de gedeelde procesvariabele gaf geen voorstellen).
- Herhaalde voorkant: de grootste is de voorkant; een duidelijk kleiner exemplaar (buitenkant binnenhoes) heet `insert` en wordt ter controle voorgelegd.
- Automatische vinylkleur: wijkt de gescande plaatkleur af van de kleurnaam op Discogs, dan maakt Sleeve een `_kleur`-voorstel met een Discogs-foto waarvan de tint wél bij die naam past (FIRE: rood → oranje). Originelen blijven behouden; zilver, zwart, clear, marbled en splatter niet automatisch.

# 0.4.11 — Geen rode of grijze gloed meer op samengevoegde hoezen

- Samenvoegen van deelscans: de lichtcorrectie per deelscan gebruikt nu één gedeeld lichtverloop voor alle kleurkanalen, plus per kanaal alleen een vaste kleurzweem. Voorheen kreeg elk kanaal een eigen verloop dat vanuit de overlap over de hele scan werd doorgetrokken; dat gaf op wit papier een rode, roze of grijze gloed die niet op de scans stond.
- Het lichtverloop per deelscan is begrensd op ongeveer 6% over de hele breedte/hoogte (`MAX_SLOPE`), de vaste kleurzweem per kanaal op ongeveer 4% (`MAX_CAST`). Voorheen liep de correctie per kanaal tot ±15%.
- Alleen `scan_stitch.py` is gewijzigd. Losse scans, `--geen-kleur`, Discogs-kleur en -stand, uitsnijden en uitvoerresolutie zijn ongewijzigd.

# 0.4.10 — Hoezen met witte randen en losse hoekscans

- Hoesranden: een grote gesloten rechthoek kan een aantoonbaar afwijkende combinatie van scanner- en afbeeldingslijnen vervangen. Eerdere overeenkomende uitsneden blijven behouden.
- Een gedeeld logo identificeert niet langer de volledige hoes als voorkant: de Discogs-overeenkomst moet voldoende beeldoppervlak bestrijken.
- Een losse hoekscan mag bij één bestaande groep aansluiten als de overlap sterk en eenduidig is; conflicten en twijfel blijven uitgesloten.
- Een herkende voorkant blijft beschikbaar bij het herkennen van herhaalde hoesbeelden.

# 0.4.9 — Kleurkopieën naast de scans en rode vinylkanten

- Kleurkopieën worden in de map van de gekozen beelden opgeslagen met `_kleur.png`; bestaande bestanden blijven behouden en krijgen bij herhaling een volgnummer.
- Geen aparte Kleurvoorstellen-map of mapkeuze voor kleurcorrectie meer.
- Alleen de nieuw gemaakte kopieën worden als kleurresultaat gecontroleerd. Scanmetadata blijft behouden; kleurgeschiedenis staat in een verborgen `.sleeve`-submap.
- Rode vinylplaten: etiketranden worden ook op kleurverschil herkend. Een contrastrijke tweede tekstlezing voorkomt dat bijna identieke A/B-labels in één groep belanden.
- De kleurworkflowtest vergelijkt genormaliseerde paden en rapporteert fouten zonder een crashmelding. Testbeelden worden naar een eigen testmap gekopieerd.

# Changelog

## 0.4.8 — prerelease, 6 November 2026

- Keep mapped work/output files visible to the scratch scheduler through repair and PNG encoding, after source maps have closed. Other workers can wait for those buffers to release space instead of failing prematurely.
- Exclude a worker’s own output activity from its wait condition, avoiding self-waits; stale claims and genuinely insufficient space remain handled.
- Show disk-space amounts in decimal GB, matching Finder.
- Present processing errors before opening review; preserve partial outputs for inspection.
- Image-processing calculations and output resolution are unchanged. Targeted cross-process disk regression checks and image tests passed. This hotfix is provided for the user’s FIRE practice test; the full FIRE timing remains the measured 0.4.7 result.

## 0.4.7 — prerelease, 6 November 2026

- Process separate components concurrently with a shared memory budget; start the largest group first and preserve original grouping, source identities and final roles.
- Reuse work previews only at the exact requested scale, with the same colour conversion and an unchanged source fingerprint. Remove consumed temporary previews.
- Store light-correction planes compactly and composite in bands. Stream full-resolution sources and use mapped output buffers.
- Turn covers before the first PNG save. Transfer merged discs to the cutting stage through lossless, uncompressed TIFF files.
- Coordinate native scratch reservations across workers; wait for live renderers to release space, while still rejecting genuinely insufficient space.
- Report component-specific progress, elapsed time and the number of active components. Cancellation stops isolated workers and their descendants.
- Honour an explicitly selected single-image role before attempting automatic disc detection.

Measured FIRE run: 28 scans to six full-resolution images in 11 minutes 23 seconds including file checks, without the separate colour pass. All six files exactly match the verified faster control run.

Output resolution is retained. Timing, pixel comparisons and test limitations are documented in TESTS.md. This is a prerelease tested on one Apple M1 Mac with 8 GB RAM.

## 0.4.6 — local test build

- Accelerate broad transition filtering, share preview decoding and reduce redundant writes during light correction.
- Remove full-size RGB copies during source decoding and cap image-worker thread counts.
- Complete FIRE measurement: 28 scans to six full-resolution images in 28 minutes 43 seconds, including file checks, without the separate colour-correction step.
