# How to scan for Sleeve

Sleeve only uses edges and sizes it can really see in the scan. If something is not on the
scan, Sleeve reports a doubt instead of guessing.

## The five rules

1. **Make the background different from the edge of the part.**
   - Black vinyl, dark covers and CDs: the normal white scanner lid is fine.
   - White or light covers, cards and opaque vinyl: put a plain colored or dark sheet behind
     them. Purple works well.
   - Transparent vinyl: make two scans in each position without moving the record. One with
     the white lid (for the color) and one with a matte sheet on top of the record (for the
     edge). Use black for clear vinyl, orange or yellow for blue and green, green for magenta
     and red, blue or purple for yellow. Put all scans in the same slot.
2. **Stay 1 cm away from the edge of the glass**, on every side where an outer edge is visible.
3. **Covers: slide, don't turn.** A 12-inch cover fits in four positions on an A4 scanner.
   Records may be turned a quarter each time.
4. **Overlap by at least 5 cm.** Together, the scans must show the whole part with some
   background around it.
5. **Close the lid and press it down.** Use one resolution for the whole release.

## Scans per part

| Part | Scans | How |
|---|---|---|
| LP cover, front or back | 4 | Every corner once, with background along the edges. |
| Opened gatefold | 6 | Two rows of three, from left to right. |
| Insert or lyric sheet (12 inch) | 4 per side | Like a cover. Each side in its own slot. |
| Booklet page (29 cm) | 2 per page | The left half and the right half. |
| Record | 4 + 1 | A quarter each time, plus one scan with the label in the middle of the glass. That one keeps the label sharp. |
| CD card or booklet | 1 | Straight, with background around it. |
| Maxi-single insert | 1 | Opened, on colored paper. |
| CD | 1 | In the middle of the glass, printed side down. |
| Sticker | 1 | On its own plastic, flat, at least 1 cm from the edge. |

File names that end in the part (`_front`, `_back`, `_cd`) go into the right slot automatically.

## When Sleeve is in doubt

| Message | What to do |
|---|---|
| not scanned: … mm2 | Scan that corner again. |
| directions off the circle / edge of the record could not be seen | Put a dark or colored sheet behind the record. |
| front … and back … differ | One of them did not lie flat. Scan it again with a sheet behind it. |
| the … edge could not be seen | Put a contrasting sheet behind that side. |
| which way is up | Nothing is wrong with the scan. Choose the rotation yourself. |
