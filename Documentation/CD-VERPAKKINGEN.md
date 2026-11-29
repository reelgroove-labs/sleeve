# Cd-verpakkingen: onderdelen, namen en feiten

Vastgelegd op 29 november 2026, met de keuzes van André. Dit document is de basis voor de cd-feiten in Sleeve.
Vinyl valt hier buiten en blijft ongewijzigd: elke cd-aanpassing raakt de vinylverwerking niet.

Uitgangspunt: Sleeve volgt de fysieke release, niet bestaande bestandsnamen in het archief. Twijfelt Sleeve,
dan vraagt het om bevestiging (TWIJFEL / "choose the part") en benoemt, snijdt of overschrijft het niets zelf.

## Soorten verpakking

| Soort | Sleutel | Feit |
|---|---|---|
| Jewelcase | `jewel` | Plastic doosje (±142 × 125 mm): transparant deksel, onderbak, los plastic binnendeel (de **tray**) dat de cd vasthoudt. Voorkaartje of boekje 120 × 120 mm in het deksel. Achterkaart ±150 × 118 mm met twee ruggen tussen onderbak en tray. |
| Super jewelcase | `superjewel` | Super Jewel Box. Voorkaartje zoals bij de jewelcase. Achterkaart heeft een **kruisvorm** met afgeschuinde hoeken: vier flappen (ruggen links en rechts, flappen met titel boven en onder). Gemeten op Graduated Fool CDX NL (600 dpi): kaart in totaal ±153 × 132 mm, boven- en onderflap ±122 mm breed. Gebruik niet de uitsnijregels van de gewone jewelcase. |
| Slim jewelcase | `slimjewel` | Dun plastic doosje zonder bedrukte rug. Meestal één gevouwen vel voor voor- en achterkant, zichtbaar door de achterkant. Vaak geen aparte achterkaart. |
| Digipak | `digipak` | Kartonnen hoes (dicht ±142 × 125 mm), altijd openklapbaar (2, 3 of meer panelen), met een vastgelijmde plastic tray. |
| Digisleeve | `digisleeve` | Volledig karton, openklapbaar zoals een mini-lp, de cd in een insteekvak. **Geen tray.** Eigen soort: nu rekent Sleeve hem als digipak (`scan_release.py`, PACKAGING); dat is fout. |
| Cardboard sleeve | `cardsleeve` | Kartonnen hoesje (±125 × 125 mm), niet openklapbaar, de cd schuift eruit. Geen tray. |
| Slipcase | (extra laag) | Geen eigen soort: een kartonnen hoes om een van de verpakkingen hierboven. |

**Maxi-cd-single** (vastgelegd met André, 29 nov; voorbeelden Hail, Together Alone promo IT): het doosje bevat **één kaart** en de cd, geen aparte achterkaart.
- buitenkant: de voorkant met een **flapje** (strook met rug-tekst, catalogusnummer, soms de barcode) - `front`, ±150-172 x 117-124 mm;
- binnenkant: de credits/tracks met een **smalle strook** aan de andere kant - `insert`, ±124-136 x 117-124 mm (Together Alone IT: 128 x 121).
Buiten en binnen zijn niet even breed (het flapje is binnen deels omgevouwen), dus "zelfde maat = zelfde kaart" geldt hier niet: een voorkaartje met flapje plus een kaartje van ±128 mm zijn samen die ene kaart.

Nog op te nemen als eigen soort of variant: multi-jewelcase (2cd e.m.), digibook, box, cd-single (maxi-single
jewelcase, slim) en de **8 cm mini-cd**. Sleeve zoekt nu alleen een schijf van 120 mm.

## Namen per verpakking

Nummering bij meer dan één: **met voorloopnul**: `booklet_01`, `booklet_02`, `extra_01`, `inside_01`, …
Bij één cd blijft het `cd`; bij meer cd's `cd1`, `cd2`.

### Jewelcase en super jewelcase

| Onderdeel | Naam | Feit om het te herkennen |
|---|---|---|
| Voorkaartje, buitenkant | `front` | 120 × 120 mm; komt overeen met de hoesfoto op Discogs |
| Voorkaartje of boekje, achterkant | `insert` | 120 × 120 mm; andere kant van dezelfde kaart als `front` (zelfde omtrek en maat) |
| Boekje, binnenpagina's | `booklet_01`, `booklet_02` … | 240 × 120 mm open, of 120 × 120 mm per pagina |
| Achterkaart, buitenkant | `back` | ±150 × 118 mm met 2 ruggen (super jewel: kruisvorm); barcode, tracks |
| Achterkaart, binnenkant (onder de tray) | `inlay` | zelfde kaart als `back`, andere kant |
| Plastic tray (alleen als gescand) | `tray` | |
| Schijf | `cd` / `cd1`, `cd2` | rond, 120 mm (of 80 mm bij een mini-cd) |
| Los extra vel (flyer, bon) | `extra_01` … | |

### Slim jewelcase

`front`, `back` (achterkant van het vel), `insert` (binnenkant van dat vel), `cd`.

### Digipak

| Onderdeel | Naam |
|---|---|
| Buitenkant voor | `front` |
| Buitenkant achter (barcode) | `back` |
| Volledig opengeklapte buitenkant (doorlopend artwork, rug) | `outside` |
| Binnenkant opengeklapt, met de tray | `inside` (meer panelen: `inside_01`, `inside_02`) |
| Boekje in een insteekvak | `booklet_01` … |
| Plastic tray (alleen als gescand) | `tray` |
| Schijf | `cd` |

### Digisleeve

Als de digipak, zonder `tray`.

### Cardboard sleeve

`front`, `back`, `cd`, `extra_01` …

### Slipcase

`slipcasefront`, `slipcaseback`.

### Overige typen (alle verpakkingen)

`spine` (rug apart gescand), `sticker` (originele (promo)sticker), `obi` (Japanse papieren band),
`innersleeve` (losse binnenhoes), `poster`.

## Betekenis van de woorden

Er is geen vaste, algemeen gebruikte benaming; deze definities zijn leidend voor Sleeve.

- **tray**: het plastic binnendeel dat de cd vasthoudt. (MusicBrainz gebruikt "Tray" ook voor het beeld onder de tray; hier niet.)
- **inlay**: alleen de binnenkant van de achterkaart.
- **insert**: de achterkant van het voorkaartje of boekje. (In de drukwereld betekent "front insert" meestal het hele voorkaartje; hier bewust anders.)
- **booklet**: binnenpagina's van een boekje.
- **extra**: los drukwerk dat niet aan front of back vastzit.

## Feiten voor de indeling (herkenning)

| Kenmerk | Leidt tot | Opmerking |
|---|---|---|
| Rond, 120 mm (of 80 mm) | `cd` | |
| Barcode van de release | `back` | barcode kan ontbreken |
| Komt overeen met de Discogs-hoesfoto | `front` | Discogs-foto kan afwijken |
| ±150 × 118 mm met ruggen (super jewel: kruisvorm ±153 × 132) | achterkaart | welke kant: barcode/tracks = `back`, andere kant = `inlay` |
| 120 × 120 mm, zelfde kaart als `front` | `insert` | nieuw feit: twee kanten van één kaart |
| 120 × 120 mm, verder geen feit | geen naam | vragen |
| 240 × 120 mm | open boekje: `booklet_NN` | |

## Promo's

Veel cd-singles in de collectie zijn promo's (vaak CDr) **zonder barcode**, en Discogs noemt de verpakking
vaak niet (dan `unknown`) of alleen in de notities ("Released in a transparent sleeve", "CDR in J-case with
front insert"). Het barcodefeit voor `back` ontbreekt dan; de indeling moet het zonder kunnen
(maat, Discogs-foto's, twee kanten van één kaart) en anders vragen.
Voorbeelden: Dominique (Discogs 8091366 en 14411564), New Day (8533880), Places To Go (6403780), Hold Me (6778004).

**Feit: de code op de cd.** Op promo-cd's staat vaak een ISRC- en/of UPC-code gedrukt, en Discogs noemt die
soms bij de identifiers ("Other: ISRC: …", "UPC: …"). Sleeve's OCR leest ze (29 nov, `sleeve_ocr`):
Dominique cd: `ISRC: NL-XA9-15-00003`, `UPC: 00602547489760`, gelijk aan Discogs 8091366 en 14411564
(onderscheidt die twee dus niet); New Day cd: `UPC: 00602547386038` (Discogs 8533880 noemt geen codes);
Hold Me en Places To Go: geen code gelezen.
**Feit: de Discogs-foto's per versie.** Versies met dezelfde codes hebben vaak ander drukwerk. Dominique 8091366:
witte bedrukte cd met "ANOUK" in sierletter, back met "Dominique 4:22"; 14411564: zilveren CDr met
"PROMOTION ONLY", back met "ANOUK" in blokletter. De scans in Desktop/scans_2026 horen bij 8091366.
Vergelijken met álle foto's van de release (niet alleen de hoesfoto) kiest dus de versie; Sleeve gebruikt nu
alleen de hoesfoto voor `front`.

Gebruik: een code op een ronde scan die met Discogs overeenkomt bevestigt de release (zoals de barcode bij
`back`); ontbreekt hij of noemt Discogs hem niet, dan telt dat niet als tegenbewijs.

## Waargenomen in runs (29 nov 2026)

- Together Alone cd EMI (Discogs 1377481, scans 1200 dpi): front, back, inlay GOED; cd TWIJFEL (stand); `inside.png`
  (achterkant voorkaartje) kreeg geen naam (`scan_vakken.py`, regel bij "Een vierkant kaartje van 120 mm").
- For Bitter Or Worse cd (Discogs 2258072): bron waren al bijgesneden jpg's van 72 dpi; back werd als sticker gezien.
- Trails of Fails cd (Discogs 23252102): TIFF's van 1200 dpi laten Pillow crashen in `exif_transpose`
  (`TypeError: expected string or bytes-like object`); Sleeve meldt alleen "No slots filled in".
