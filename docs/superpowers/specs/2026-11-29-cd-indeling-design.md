# Cd-indeling op feiten: ontwerp

29 november 2026. Status: concept, ter goedkeuring door André.
Basis: `Documentation/CD-VERPAKKINGEN.md` (namen, verpakkingen, feiten) en de nulmeting in
`onderzoek/cd-nulmeting-20261129/` (Sleeve 0.5.61).

## Waarom

Sleeve deelt cd-scans nu in op twee feiten: de barcode (`back`) en de Discogs-hoesfoto (`front`). Bij promo's
zonder barcode, releases zonder bruikbare Discogs-foto en een super jewelcase gaat het daardoor mis. Uit de
nulmeting van 11 releases:
- de cd wordt altijd gevonden;
- de front in 8 van de 11;
- de achterkant van het voorkaartje (`insert`) en een back zonder barcode nooit;
- GF CDX: insert gezien als sticker, back niet gemaakt (kruisvorm).

André wil cd's net zo betrouwbaar op feiten als vinyl, met namen die passen bij de fysieke release.

## Doelen

- Elke cd-scan krijgt op feiten de juiste naam uit `CD-VERPAKKINGEN.md`, of Sleeve vraagt het.
- De verpakkingsvorm bepaalt de maat en de uitsnede (super jewel: kruisvorm).
- Een TIFF die Pillow niet kan openen laat Sleeve niet stil vastlopen.

## Niet-doelen

- Vinyl: niets aan de vinylverwerking verandert. De vinyluitvoer blijft byte voor byte gelijk.
- Geen regels per album of per bestand.
- Geen nieuwe verpakkingssoorten bouwen buiten `CD-VERPAKKINGEN.md`. Digibook, box en multi-jewel komen later.

## Anti-doelen (dan is het mislukt, ook als het werkt)

- Sleeve noemt iets met zekerheid terwijl het geen feit heeft. Twijfel moet zichtbaar blijven.
- Een wijziging maakt een vinylresultaat anders.

## Gekozen aanpak

**B: eigen cd-indeling in een nieuw bestand** (`Resources/Tools/scan_cd.py`). De brug (`studio_bridge.py`)
roept die alleen aan als het formaat cd is; anders blijft alles zoals nu (`scan_vakken.py` voor vinyl
ongewijzigd).

Overwogen:
- A, de cd-regels in `scan_vakken.py` uitbreiden: minder code, maar cd en vinyl in één bestand. Elke wijziging
  is dan een risico voor vinyl. Afgewezen door André ("laat vinyl met rust").

## Feiten, in volgorde

1. **Cd:** rond, 120 mm (of 80 mm mini-cd).
2. **Front:** komt overeen met de Discogs-hoesfoto, of met een van de andere Discogs-foto's van de release
   als de buitenkant van het voorkaartje.
3. **Back:** de barcode van de release, op een kaart met de maat van een achterkaart (of een aparte kaart die
   niet de andere kant van het voorkaartje is). Een ISRC/UPC-code die gelijk is aan die op de cd bevestigt
   alleen dat de scan bij deze release hoort, niet dat het de back is: bij promo's staat hij op de `insert`.
   Wel geldt: **een voorkant draagt geen codes** - van twee kanten van één kaart is de kant met barcode,
   ISRC of UPC niet de `front`. (Bijgesteld bij het plannen, 29 nov, uit de nulmeting: You And I, Hold Me, Wigger.)
4. **Twee kanten van één kaart:** een scan met dezelfde maat en omtrek als een gevonden kaart is de andere kant:
   front ↔ `insert`, back ↔ `inlay` (bij jewel en super jewel).
5. **Maat en vorm per verpakking:** 120 × 120 (voorkaartje), ±150 × 118 met ruggen (jewel-achterkaart),
   kruisvorm ±153 × 132 met flappen van ±122 mm (super jewel), 240 × 120 (open boekje).
6. **Geen feit:** geen naam; Sleeve vraagt het.

Een ontbrekend feit (geen barcode, Discogs noemt geen code) telt nooit als tegenbewijs.

## Overige onderdelen

- **TIFF-crash:** een uitwijkroute die alleen gebruikt wordt als het openen misgaat (`exif_transpose`-fout),
  plus een echte foutmelding in plaats van "No slots filled in".
- **Verpakking:** `digisleeve` als eigen sleutel (nu valt hij onder `digipak`); super jewel krijgt eigen
  maat- en uitsnijregels.
- **Namen:** zoals `CD-VERPAKKINGEN.md`; nummering met voorloopnul (`booklet_01`, `extra_01`).

## Meten

Een antwoordblad (`onderzoek/cd-nulmeting-20261129/Antwoordblad.md`), goedgekeurd door André, met de juiste naam
voor elke scan van de testset. Klaar als:
- elke scan de naam van het antwoordblad krijgt, of TWIJFEL/vragen waar geen feit is (nooit een verkeerde naam);
- een vinyl-testrun byte voor byte gelijk is aan vóór de wijziging;
- `zsh scripts/check.sh` slaagt.

## Aan de bouwer

Waar in de brug de splitsing komt, de opbouw van `scan_cd.py`, en hoe de bestaande cd-uitsnijding
(`scan_release.py`, maten per verpakking) wordt hergebruikt of vervangen.
