# Cd-indeling op feiten: implementatieplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sleeve deelt cd-scans in en snijdt ze uit op de feiten van `Documentation/CD-VERPAKKINGEN.md`, zonder dat er iets aan vinyl verandert.

**Architecture:** Een nieuw `Resources/Tools/scan_cd.py` met dezelfde CLI en JSON-uitvoer als `scan_vakken.py`; `studio_bridge.py` roept het alleen aan bij formaat `cd`. Inputs die Pillow niet kan laden krijgen een PNG-kopie (alleen bij die fout). Vormen en namen voor cd zitten in de cd-sleutels van `scan_feiten.SHAPES` en in cd-takken van `scan_release`/`scan_feitenroute`.

**Tech Stack:** Python 3.9 (Pillow, OpenCV, numpy), `sleeve_ocr` (Vision), `sips`, Swift (alleen de verpakkingskeuze), zsh-checks.

**Spec:** `docs/superpowers/specs/2026-11-29-cd-indeling-design.md`, met `Documentation/CD-VERPAKKINGEN.md` en het antwoordblad `../../onderzoek/cd-nulmeting-20261129/Antwoordblad.md`.

## Wijziging 29 nov (André): cd volledig apart

Alle cd-code komt in **eigen bestanden**; geen bestaand bestand wordt gewijzigd behalve één splitsing in
`studio_bridge.py` ("formaat cd → cd-bestanden") en de keuzelijst `Source/StudioRelease.swift` (digisleeve).
- Task 1: alleen het antwoordblad (`cd_antwoorden.py`); `vinyl_gelijk.py` vervalt.
- Task 2: `scan_cd_input.py`, alleen aangeroepen in de cd-tak.
- Task 3: `scan_cd.py` (indeling) - ongewijzigd plan.
- Task 4: `scan_cd_feiten.py` en `scan_cd_route.py` zijn cd-kopieën van `scan_feiten.py`/`scan_feitenroute.py`;
  daarin de kruisvorm, digisleeve, booklet/extra en `_NN`-nummering. Verpakking voor cd (incl. digisleeve)
  in `scan_cd.py`, niet in `scan_release.py`.
- Vinylbewijs: `git diff --stat <base>..HEAD` toont geen wijziging in `scan_vakken.py`, `scan_feiten.py`,
  `scan_feitenroute.py`, `scan_release.py`, en in `studio_bridge.py` alleen de splitsing.
Waar de taken hieronder iets anders zeggen, geldt deze paragraaf.

## Global Constraints

- Vinyl ongemoeid: `scan_vakken.py` niet wijzigen; elke andere wijziging in gedeelde code zit achter `fmt == 'cd'` / `fmt.startswith('cd')` of wordt alleen bereikt na een leesfout.
- Geen regels per album of bestand; geen bestandsnamen als feit (behalve het bestaande 'sticker'-in-naam).
- Namen exact: `front`, `back`, `insert`, `inlay`, `booklet_NN`, `tray`, `inside`/`inside_NN`, `outside`, `cd`/`cd1`/`cd2`, `extra_NN`, `slipcasefront`, `slipcaseback`, `spine`, `sticker`, `obi`, `innersleeve`, `poster`. Nummering met voorloopnul (`booklet_01`).
- Twijfel blijft zichtbaar: zonder feit `unknown` met reden, nooit een gok.
- Werk op branch `feiten`; commits met auteur reprise-labs; geen push zonder André's "ja". Geen code wijzigen tijdens een lopende bronrun.
- `zsh scripts/check.sh` en `zsh build.sh` (zsh, niet bash).

## Review Focus

1. Een cd-scan met een voorkaartje met flapje (maxi-single, ±160 × 120): moet `front` blijven, geen back/inlay door de breedte. Test in Task 3 (`test_flap_front_stays_front`).
2. Twee vierkante kaartjes zonder Discogs-foto (You And I): het kaartje mét code wordt `insert`, het andere `front`. Test in Task 3 (`test_front_without_photo_by_codes`).
3. Een vierkant kaartje van een super jewel (insert, 120 mm, afgeronde hoeken) mag geen `sticker` worden. Test in Task 3 (`test_square_card_never_sticker`).
4. Een TIFF die ook na `sips` niet leesbaar is: een duidelijke fout met de bestandsnaam, geen "No slots filled in". Test in Task 2 (`test_unreadable_reports_name`).
5. Een vinylproject dat een TIFF met dezelfde metadatafout bevat: wordt nu wél leesbaar via de kopie, verder byte-gelijk gedrag. Test in Task 2 (`test_fallback_only_on_error`).

---

### Task 1: Nulpunt vastleggen (antwoordblad als fixture, vinyl-referentie)

**Files:**
- Create: `Tests/fixtures/cd_antwoordblad.json`
- Create: `scripts/cd_antwoorden.py`
- Create: `scripts/vinyl_gelijk.py`

**Interfaces:**
- Produces: `cd_antwoordblad.json` = `[{"release": str, "discogs": str, "packaging": str, "files": {abs_path: part}}]` (13 releases, delen exact uit het antwoordblad). `scripts/cd_antwoorden.py [release ...]` draait suggestGroups (en scan) per release via `studio_bridge.py` en print per scan `GOED-NAAM` / `TWIJFEL` / `FOUT-NAAM`, exit 1 bij een `FOUT-NAAM`. `scripts/vinyl_gelijk.py maak|vergelijk <map>` draait 2 vinylsets (US wit, HNY rood met `SLEEVE_LICHTKOLOM`) en bewaart/vergelijkt sha256 van alle uitvoer-PNG's en de `groups`-JSON.

- [ ] **Step 1:** Zet het antwoordblad om naar `cd_antwoordblad.json` (paden: `~/Desktop/scans_2026/…`, `~/Desktop/dominique*.png`, `~/Desktop/2005_together_alone_cd_dino_emi_europe/…`, `onderzoek/cd-feiten/gf-superjewel-nl/…`, `onderzoek/tof-cd-20261129/bron/…`).
- [ ] **Step 2:** Run `python3 scripts/vinyl_gelijk.py maak onderzoek/vinyl-referentie-0561` met de huidige 0.5.61. Expected: twee sets, sha256-lijst geschreven.
- [ ] **Step 3:** Run `python3 scripts/cd_antwoorden.py`. Expected: exit 1; dezelfde uitkomsten als de nulmeting (`Overzicht.txt`) - dit is het nulpunt.
- [ ] **Step 4:** Commit `test: cd-antwoordblad en vinyl-referentie`.

### Task 2: Onleesbare invoer (TIFF-uitwijkroute)

**Files:**
- Create: `Resources/Tools/scan_input.py`
- Modify: `Resources/studio_bridge.py` (inputs vóór `suggestGroups` en `scan`)
- Test: `Tests/check_input_fallback.py`, fixture `Tests/fixtures/tiff_xmp_tuple.tif`

**Interfaces:**
- Produces: `readable(path: str, work: str) -> tuple[str, str | None]`: geeft `(path, None)` als Pillow het volledig laadt; anders `(png_copy, reason)` via `sips -s format png` met behoud van dpi; bij mislukken `ValueError(f'{basename}: cannot be read ({reason})')`.

- [ ] **Step 1: Tests:** `test_fallback_only_on_error` (een gewone PNG geeft hetzelfde pad terug, geen kopie), `test_tiff_xmp_tuple` (fixture: `Image.open(...).load()` gooit `TypeError`; `readable` geeft een PNG die laadt met dpi 1200), `test_unreadable_reports_name` (een kapot bestand geeft `ValueError` met de bestandsnaam). Fixture: kleine uitsnede (≤ 200 KB) die de fout van `front.tiff` (Trails of Fails) nadoet, door tag 700 van het origineel over te nemen.
- [ ] **Step 2:** Run `python3 Tests/check_input_fallback.py`. Expected: FAIL (module bestaat niet).
- [ ] **Step 3:** Bouw `scan_input.readable`. In de brug: elke input door `readable` halen; bij een kopie de kopie gebruiken en de oorspronkelijke naam bewaren voor namen en meldingen; bij `ValueError` `emit('error', message=...)` en stoppen.
- [ ] **Step 4:** Run de check. Expected: PASS. Voeg hem toe aan `scripts/check.sh`.
- [ ] **Step 5:** Commit `fix: onleesbare tiff via png-kopie en echte foutmelding`.

### Task 3: `scan_cd.py`: indeling op feiten

**Files:**
- Create: `Resources/Tools/scan_cd.py`
- Modify: `Resources/studio_bridge.py:876` (bij `fmt_=='cd'` `scan_cd.py` in plaats van `scan_vakken.py`)
- Test: `Tests/check_cd_indeling.py`

**Interfaces:**
- Consumes: `scan_vakken.small, thumb, barcodes, has_cd, features, same_barcode, card_size` (alleen importeren, niet wijzigen); `scan_discogs.matches`; `scan_release.info`.
- Produces:
  - CLI `scan_cd.py <discogs_url> <fmt> <slots> <scans…>` → laatste regel `{"groups":[{"part","files","why"}],"why":{}}` (zelfde vorm als `scan_vakken`).
  - `@dataclass Scan(path, w_mm, h_mm, disc_mm: float|None, codes: set[str], cover_match: int, shape: str)`, waarbij `shape` ∈ `square`, `back_card`, `cross`, `flap`, `spread`, `small`, `other`.
  - `read_codes(path) -> set[str]`: barcodes plus ISRC (`[A-Z]{2}-?[A-Z0-9]{3}-?\d{2}-?\d{5}`, genormaliseerd zonder streepjes) plus UPC/EAN (12–14 cijfers) uit `sleeve_ocr` in alle vier standen.
  - `same_card(a: Scan, b: Scan, tol_mm=2.0) -> bool`: zelfde maat binnen tol, ook 90° gedraaid.
  - `classify(scans: list[Scan], release: dict) -> list[list]`: `[part, [paths], why]`.

Maten (mm, gemeten kaart zonder scannerrand): `square` 115–125 in beide richtingen; `flap` 150–172 × 115–125 zonder ruggen en met Discogs-match; `back_card` 136–156 × 112–122; `cross` 148–158 × 126–138; `spread` 234–250 × 115–125; `small` max < 100. De cd heeft een diameter van 117–122 (of 78–82).

Regels in `classify`, in deze volgorde:
1. `cd` als `disc_mm`; meer schijven `cd1`, `cd2` in scanvolgorde.
2. `front`: de beste `cover_match` ≥ 40 op een `square`/`flap`. Zonder match: van twee `same_card` vierkanten is de kant zonder codes `front` en de kant met codes `insert`. Anders geen front.
3. `insert`: een `square` die `same_card` is met de front (en niet de front zelf).
4. Achterkaart (`back_card`/`cross`): met barcode van de release → `back`; de andere scan van dezelfde kaart → `inlay`. Is er één achterkaart zonder barcode, dan is die met de meeste tracklist-titels `back`, en anders geen naam.
5. Een losse kaart die niet `same_card` is met de front, bij `jewel`, `superjewel` of `unknown`, en geen achterkaart in de set → `back` (maxi-single: Together Alone IT).
6. Overige `square`/`spread` → `booklet_01`, `booklet_02`… in scanvolgorde.
7. `small` met de sticker-vorm (`scan_vakken.is_sticker`) → `sticker`; een `square` wordt nooit `sticker`.
8. De rest → `unknown`, reden `no fact for this part yet: choose it`.

- [ ] **Step 1: Tests:** gebruik synthetische `Scan`-records (geen beelden), elk met assert op de delen.
  - `test_promo_insert`: front-match, schijf, vierkant met codes → `front`, `cd`, `insert`.
  - `test_front_without_photo_by_codes`: twee vierkanten zonder match, één met ISRC → `front`, `insert`.
  - `test_flap_front_stays_front`: `flap` met match plus een los vierkant van 120 → `front`, `back`.
  - `test_superjewel_cross`: `cross` met barcode plus een tweede `cross` → `back`, `inlay`.
  - `test_square_card_never_sticker`.
  - `test_booklet_numbering`: vier `spread` → `booklet_01` … `booklet_04`.
  - `test_no_fact_unknown`.
- [ ] **Step 2:** Run `python3 Tests/check_cd_indeling.py`. Expected: FAIL.
- [ ] **Step 3:** Bouw `scan_cd.py`: `measure(path, work) -> Scan` (kaartmaat via `card_size` of de bounding box van het papier, schijf via `has_cd` en voor 80 mm een eigen `disc_80(im, px_mm) -> bool` naar het voorbeeld van `has_cd` met straal 38–41 mm), `read_codes`, `same_card`, `classify` en `main`. Zet de splitsing in de brug.
- [ ] **Step 4:** Run de check. Expected: PASS. Voeg hem toe aan `scripts/check.sh`.
- [ ] **Step 5:** Run `python3 scripts/cd_antwoorden.py`. Expected: geen `FOUT-NAAM`; elke scan `GOED-NAAM` of `TWIJFEL`.
- [ ] **Step 6:** Run `python3 scripts/vinyl_gelijk.py vergelijk onderzoek/vinyl-referentie-0561`. Expected: alles gelijk.
- [ ] **Step 7:** Commit `feat: cd-indeling op feiten (scan_cd)`.

### Task 4: Vormen en verpakkingen (super jewel, digisleeve, namen)

**Files:**
- Modify: `Resources/Tools/scan_feiten.py:37-62`, alleen de cd-sleutels:
  - `cd-superjewel` `back`/`inlay` worden kruisvorm `('cross', (148,158), (126,138), (118,126))` met alfamasker voor de afgeschuinde hoeken;
  - nieuw `SHAPES['cd-digisleeve']` (digipak zonder tray);
  - `booklet` (`_BOOKLET` en spread `('rect',(234,250),(115,125),False)`) en `extra` in alle cd-sleutels.
- Modify: `Resources/Tools/scan_release.py`: `('digisleeve',['digisleeve'])` vóór `digipak`; `slots_for` per verpakking zoals in `CD-VERPAKKINGEN.md`.
- Modify: `Resources/studio_bridge.py:209`: `digisleeve` toevoegen.
- Modify: `Resources/Tools/scan_feitenroute.py:580,1931,1965`: bij `fmt.startswith('cd')` `f'{name}_{n:02d}'`, met de eerste ook genummerd voor `booklet` en `extra`.
- Modify: `Source/StudioRelease.swift:13`: keuze `("digisleeve","Digisleeve")`.
- Test: `Tests/check_cd_shapes.py`.

- [ ] **Step 1: Tests:**
  - `test_superjewel_cross`: `scan_feiten.py` op `onderzoek/cd-feiten/gf-superjewel-nl/Scan 3.png` met `inlay --format cd-superjewel` geeft verdict GOED en `precise_mm` ≈ 153 × 132 (±2).
  - `test_digisleeve_key`: `scan_release.packaging_of(['cd'], ['Digisleeve'])` is `'digisleeve'`.
  - `test_cd_numbering`: twee booklet-uitvoeren heten `…_booklet_01.png` en `…_booklet_02.png`.
- [ ] **Step 2:** Run `python3 Tests/check_cd_shapes.py`. Expected: FAIL.
- [ ] **Step 3:** Bouw de wijzigingen uit de bestandslijst.
- [ ] **Step 4:** Run de check. Expected: PASS. Run `zsh scripts/check.sh`. Expected: "Controles geslaagd".
- [ ] **Step 5:** Run `scripts/cd_antwoorden.py`. Expected: GF CDX `back` en `inlay` GOED.
- [ ] **Step 6:** Run `scripts/vinyl_gelijk.py vergelijk`. Expected: gelijk.
- [ ] **Step 7:** Commit `feat: super jewel kruisvorm, digisleeve, cd-nummering`.

### Task 5: Afronden en versie 0.5.62

**Files:**
- Modify: `build.sh` (CFBundleVersion 79, 0.5.62), `Resources/Sleeve-testversie.json`, `README.md` ("## Version"), `Documentation/CHANGELOG.md`.

- [ ] **Step 1:** Run `zsh scripts/check.sh`, `scripts/cd_antwoorden.py` en `scripts/vinyl_gelijk.py vergelijk`. Expected: alle drie geslaagd. Schrijf de uitkomst per release in de CHANGELOG.
- [ ] **Step 2:** Run `zsh build.sh`. Installeer daarna met `rm -rf /Applications/Sleeve.app && ditto Sleeve.app /Applications/Sleeve.app`.
- [ ] **Step 3:** Draai de nulmeting opnieuw (`onderzoek/cd-nulmeting-20261129/run.py`) en maak een nieuw overzichtsbeeld naast het oude.
- [ ] **Step 4:** Commit `release: Sleeve 0.5.62 (cd-indeling op feiten)`. Een push, tag of release alleen na André's "ja".
