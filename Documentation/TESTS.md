# Reference test for the facts route (0.5.27, 12 November 2026)

Run `python3 Tests/facts/reference.py list` to locate source sets.
The reference, sorting and stitch comparisons require every input in the selected scope.
Missing or empty scans and empty comparisons cause a nonzero exit. Select specific
release names to run a subset. The stitch comparison only uses multi-scan parts.
It reads or creates a choice map even for identical stitch code.
The historical revision must contain the stitch script. Recording or
comparing a reference requires actual output for each selected part.
Every panel must be present, distinct and readable. Older multi-panel
references store an image fingerprint for the first panel only. New
reference recordings store one per panel.
The sorting test exits with 0 for a full match, 1 for errors and 2 for
intact scans that still need naming or regrouping.

`python3 Tests/facts/reference.py run` makes the recorded releases again through the bridge
(the same path as the app) and compares every part: verdict, size in mm (within 0.3 mm), upright
angle (within 1 degree) and a small image print. The scans are not in the repository; they are
read from `~/Desktop` (or `SLEEVE_TESTSCANS`). Twelve releases take about 1.5 hours on the
development Mac; nothing else should run meanwhile, because macOS text recognition falls back
to fast reading under load and the outcome then differs.

Baseline recorded with 0.5.26: 44 parts, 37 GOOD. 0.5.27 gives the same outcome on all 44
parts ("ALL THE SAME"). The recorded outcomes are what 0.5.26 made; they are not yet approved one
by one by the owner of the collection (`approved: false` in `reference.json`).

| Release | Parts | GOOD | In doubt |
|---|---|---|---|
| deena | 3 | 2 | front |
| deena_cd | 5 | 4 | inlay |
| fake | 4 | 4 | - |
| feet_on_the_ground_promo | 3 | 3 | - |
| hny | 4 | 3 | sidea |
| places_to_go_promo | 3 | 3 | - |
| pretending_promo | 3 | 3 | - |
| queen | 4 | 2 | sidea; sideb |
| queen_sleeve | 2 | 2 | - |
| ta | 4 | 4 | - |
| together_alone_cd | 5 | 5 | - |
| us | 4 | 2 | back; sideb |

Fire and GF (1200 dpi, tier `groot`) are in the set but not recorded yet.

Not covered by a real scan: a dark sheet behind a CD card (only simulated).

## 0.4.23 — English

- Full test suite passes with the English messages (tests updated where they checked Dutch text).
- TGHT and US processed with 0.4.23 and compared with the reference: both OK (the translated internal signals work).
