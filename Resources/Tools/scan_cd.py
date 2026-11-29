#!/usr/bin/env python3
"""Cd-scans indelen op feiten - alleen voor cd; vinyl gebruikt scan_vakken.py en merkt hier niets van.

Zelfde aanroep en uitvoer als scan_vakken.py:  scan_cd.py <discogs-url> <formaat> <vakken> <scans...>
laatste regel: {"groups": [{"part", "files", "why"}], "why": {scan: reden}}

Feiten (Documentation/CD-VERPAKKINGEN.md), in deze volgorde:
  1. cd: een schijf van 120 mm (of 80 mm)                                  -> cd, cd1, cd2 ...
  2. front: komt overeen met de Discogs-hoesfoto; zonder foto: van twee kanten van één kaart is de kant
     met een code (barcode, ISRC, UPC) niet de voorkant                    -> front
  3. de andere kant van het voorkaartje (zelfde maat)                       -> insert
  4. achterkaart (±150 x 118 met ruggen, of de kruisvorm van een super jewel ±155 x 133): met de barcode
     van de release, anders met de meeste titels van de tracklist          -> back; de andere kant -> inlay
  3b. maxi-single (voorkaartje met flapje): het kaartje van ±128 mm met een strook is de binnenkant -> insert
  5. een los kaartje dat niet de andere kant van het voorkaartje is, in een jewelcase zonder achterkaart -> back
  6. verdere pagina's naast een gevonden front                              -> booklet_01, booklet_02 ...
  7. een klein ding met de vorm van een sticker (nooit een kaartje)        -> sticker
  8. geen feit                                                              -> geen naam: jij kiest
Een ontbrekend feit (geen barcode, Discogs noemt geen code) is nooit tegenbewijs.
(Claude, 29 nov 2026; plan docs/superpowers/plans/2026-11-29-cd-indeling.md, taak 3.)
"""
import json, os, re, subprocess, sys, tempfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

# maten in mm, met de marge die een scan rond het papier heeft (Ruling taak 3)
SQUARE = (112, 136)
BACK_CARD = ((136, 162), (112, 126))
CROSS = ((145, 168), (127, 142))
SPREAD = ((228, 256), (112, 132))
SMALL = 100
SAME_CARD_MM = 8.0
MAXI_FRONT = ((150, 172), (115, 132))   # maxi-single: voorkaartje met flapje (Together Alone IT: 166 x 128 op de scan)
MAXI_INSIDE = ((124, 138), (115, 128))  # binnenkant van die kaart: vierkant + smalle strook (Together Alone IT: 132 x 126)
COVER_MIN = 40                    # overeenkomsten met de Discogs-hoesfoto (zoals scan_vakken)
NO_FACT = 'no fact for this part yet: choose it'


@dataclass
class Scan:
    path: str
    w: float                      # mm
    h: float
    disc: float = None            # diameter (mm) als er een schijf op ligt
    codes: set = field(default_factory=set)
    cover: int = 0                # overeenkomsten met de Discogs-hoesfoto
    tracks: int = 0               # titels van de tracklist gelezen
    sticker: bool = False         # stickervorm (scan_vakken.is_sticker)

    @property
    def long(self):
        return max(self.w, self.h)

    @property
    def short(self):
        return min(self.w, self.h)

    @property
    def shape(self):
        L, S = self.long, self.short
        if self.disc:
            return 'disc'
        if not L:
            return 'other'                            # geen dpi: maat onbekend
        if L < SMALL:
            return 'small'
        if SQUARE[0] <= S and L <= SQUARE[1] and L / max(S, 1) <= 1.08:
            return 'square'
        if CROSS[0][0] <= L <= CROSS[0][1] and CROSS[1][0] <= S <= CROSS[1][1]:
            return 'cross'
        if BACK_CARD[0][0] <= L <= BACK_CARD[0][1] and BACK_CARD[1][0] <= S <= BACK_CARD[1][1]:
            return 'back_card'
        if SPREAD[0][0] <= L <= SPREAD[0][1] and SPREAD[1][0] <= S <= SPREAD[1][1]:
            return 'spread'
        return 'other'


def same_card(a, b, tol=SAME_CARD_MM):
    return abs(a.long - b.long) <= tol and abs(a.short - b.short) <= tol


def _digits_equal(a, b):
    a, b = a.lstrip('0'), b.lstrip('0')
    return len(a) >= 8 and a == b


def has_barcode(s, release):
    return any(_digits_equal(c, b) for c in s.codes for b in release.get('barcodes') or [])


def codes_in(text):
    """ISRC (zonder streepjes) en UPC/EAN (12-14 cijfers, zonder voorloopnullen) uit tekst."""
    out = set()
    for m in re.finditer(r'\b([A-Z]{2})[- ]?([A-Z0-9]{3})[- ]?(\d{2})[- ]?(\d{5})\b', text.upper()):
        out.add(''.join(m.groups()))
    for m in re.finditer(r'(?<!\d)((?:\d[ ]?){12,14})(?!\d)', text):
        out.add(re.sub(r'\D', '', m.group(1)).lstrip('0'))
    return out


CD_PACKAGING = [  # (sleutel, woorden waarop Discogs hem noemt) - specifiek eerst; digisleeve is geen digipak (geen tray)
    ('superjewel', ['super jewel']), ('slimjewel', ['slim jewel', 'slimline']), ('digisleeve', ['digisleeve']),
    ('digipak', ['digipak', 'digipack', 'digifile']),
    ('cardsleeve', ['cardboard sleeve', 'card sleeve', 'paper sleeve', 'cardsleeve', 'card wallet', 'cardboard wallet']),
    ('jewel', ['jewel case', 'jewelcase', 'jewel box'])]


def cd_packaging(fmt_names, texts):
    """Verpakking uit de Discogs-tekst. Noemt de tekst er meer, dan telt die na "issued in / comes in / housed in /
    released in / packaged in" (Trails of Fails 23252102: "...following the misprinted Digipak release. Issued in a
    regular jewel case.")."""
    blob = ' '.join(texts).lower()
    found = [k for k, words in CD_PACKAGING if any(w in blob for w in words)]
    if len(found) > 1:
        m = re.search(r'(?:issued|comes|came|housed|released|packaged|presented)\s+in\s+(?:an?\s+|the\s+)?([^.;,]{0,40})', blob)
        if m:
            said = next((k for k, words in CD_PACKAGING if any(w in m.group(1) for w in words)), None)
            if said:
                return said
    return found[0] if found else 'unknown'


def release_packaging(url):
    """Verpakking van een Discogs-release voor de brug (cd)."""
    try:
        return release_facts(url, images=False)['packaging']
    except Exception:
        return 'unknown'


def classify(scans, release):
    """[part, [paden], reden] per vak, in scanvolgorde."""
    part, why = {}, {}

    def put(s, p, r):
        part[s.path], why[s.path] = p, r

    discs = [s for s in scans if s.disc]
    for n, s in enumerate(discs, 1):
        put(s, 'cd' if len(discs) == 1 else f'cd{n}', f'a {s.disc:.0f} mm disc lies on this scan')
    free = lambda: [s for s in scans if s.path not in part]

    # 2. front
    front = max((s for s in free() if s.cover >= COVER_MIN and s.shape in ('square', 'back_card', 'cross', 'other')),
                key=lambda s: s.cover, default=None)
    if front:
        put(front, 'front', f'matches the Discogs cover photo ({front.cover} points)')
    else:
        sq = [s for s in free() if s.shape == 'square']
        for a in sq:
            pair = [b for b in sq if b is not a and same_card(a, b)]
            if len(pair) == 1 and not a.codes and pair[0].codes:
                front = a
                put(a, 'front', 'the other side of this card carries the release codes; a front carries none')
                put(pair[0], 'insert', 'the side of the front card with the release codes (ISRC/UPC/barcode)')
                break
    # 3. insert: andere kant van het voorkaartje
    if front and not any(p == 'insert' for p in part.values()):
        other = [s for s in free() if s.shape == 'square' and same_card(s, front)]
        if other:
            put(other[0], 'insert', f'same size as the front ({other[0].long:.0f} x {other[0].short:.0f} mm): the other side of the front card')
    # 3b. maxi-single: één kaart; buiten de voorkant met flapje, binnen de credits met een smalle strook (André 29 nov)
    if front and not any(p == 'insert' for p in part.values()) and \
            MAXI_FRONT[0][0] <= front.long <= MAXI_FRONT[0][1] and MAXI_FRONT[1][0] <= front.short <= MAXI_FRONT[1][1]:
        inside = [s for s in free() if MAXI_INSIDE[0][0] <= s.long <= MAXI_INSIDE[0][1] and MAXI_INSIDE[1][0] <= s.short <= MAXI_INSIDE[1][1]]
        if len(inside) == 1:
            put(inside[0], 'insert', 'the inside of the maxi-single front card (flap on the front, narrow strip inside)')
    # 4. achterkaart
    cards = [s for s in free() if s.shape in ('back_card', 'cross')]
    back = next((s for s in cards if has_barcode(s, release)), None)
    if back:
        put(back, 'back', 'the release barcode is on this card')
    elif cards and max(s.tracks for s in cards) > 0:
        back = max(cards, key=lambda s: s.tracks)
        put(back, 'back', f'{back.tracks} track titles of the release are on this card')
    if back:
        mate = [s for s in free() if s.shape == back.shape]
        if len(mate) == 1:
            put(mate[0], 'inlay', 'the other side of the back card (same size): the inlay')
    # 5. los kaartje als achterkant (maxi-single)
    if front and not back and (release.get('packaging') or 'unknown') in ('jewel', 'superjewel', 'unknown'):
        loose = [s for s in free() if s.shape in ('square', 'back_card') and not same_card(s, front)]
        if len(loose) == 1:
            put(loose[0], 'back', 'a separate card, not the other side of the front card: the back')
    # 6. boekje naast een gevonden front
    if front:
        pages = [s for s in free() if s.shape in ('square', 'spread')]
        for n, s in enumerate(pages, 1):
            put(s, f'booklet_{n:02d}', 'a further page of the booklet')
    # 7. sticker
    for s in free():
        if s.sticker and s.shape == 'small':
            put(s, 'sticker', 'a small shape with rounded corners (a sticker)')
    out = []
    for s in scans:
        p = part.get(s.path, 'unknown')
        out.append([p, [s.path], why.get(s.path, NO_FACT)])
    return out


# ---------- metingen op echte scans ----------

def release_facts(url, images=True):
    """Barcodes, verpakking, tracktitels en de Discogs-hoesfoto van de release."""
    import scan_discogs as D, numpy as np, cv2
    if not url:
        return {'packaging': 'unknown', 'barcodes': [], 'tracks': [], 'cover': None}
    rid = re.search(r'/release/(\d+)', url); mid = re.search(r'/master/(\d+)', url)
    if not rid and mid:
        main_ = json.loads(D.get(f'https://api.discogs.com/masters/{mid.group(1)}')).get('main_release')
        rid = re.search(r'/release/(\d+)', f'/release/{main_}') if main_ else None
    rel = json.loads(D.get(f'https://api.discogs.com/releases/{rid.group(1)}')) if rid else {}
    fmts = rel.get('formats', [])
    texts = [d for f in fmts for d in (f.get('descriptions') or [])] + [f.get('text') or '' for f in fmts] + [rel.get('notes') or '']
    pk = cd_packaging([(f.get('name') or '').lower() for f in fmts], texts)
    cover = None
    imgs = rel.get('images', [])
    prim = next((i for i in imgs if i.get('type') == 'primary'), imgs[0] if imgs else None) if images else None
    if prim:
        try:
            cover = cv2.imdecode(np.frombuffer(D.get(prim['uri']), np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            cover = None
    return {'packaging': pk,
            'barcodes': [re.sub(r'\D', '', i.get('value', '')) for i in rel.get('identifiers', []) if i.get('type') == 'Barcode'],
            'tracks': [t['title'] for t in rel.get('tracklist', []) if t.get('title')], 'cover': cover}


def ocr_text(path):
    try:
        r = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), path], capture_output=True, text=True, timeout=180)
    except (subprocess.TimeoutExpired, OSError):
        return ''
    return '\n'.join(l.split('\t', 2)[-1] for l in r.stdout.splitlines())


def measure(path, work, release):
    import scan_dpi, scan_vakken as V, scan_discogs as D, cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        wpx, hpx = im.size
    dpi = scan_dpi.read(path)
    w, h = (wpx / dpi * 25.4, hpx / dpi * 25.4) if dpi else (0.0, 0.0)
    disc = None
    th, scale = V.thumb(path, work)                   # zoals scan_vakken: de cirkel op de miniatuur (±1600 px)
    if th is not None:
        if dpi and V.has_cd(th, dpi * scale / 25.4):
            disc = 120.0
        elif (not dpi or (max(w, h) <= SQUARE[1] and max(w, h) / max(min(w, h), 1) <= 1.08)) and \
                any(V.has_cd(th, min(th.shape[:2]) / d) for d in range(118, 133)):
            # schijf die 90-100% van een (bijna) vierkante scan vult: geen dpi (psd), of een al uitgesneden cd
            # waarvan de maat niet precies 120 mm is (Trails of Fails cd.psd als PNG-kopie: 116 mm)
            disc = 120.0
            if not dpi:
                w, h = 120.0, 120.0
    text = ocr_text(path)
    codes = codes_in(text) | set(V.barcodes(path))
    norm = lambda t: re.sub(r'[^a-z0-9]', '', t.lower())
    low = norm(text)
    tracks = sum(1 for t in release.get('tracks', []) if len(norm(t)) >= 4 and norm(t) in low)
    cover = 0
    if release.get('cover') is not None and not disc:
        if th is not None:
            found = [k for k, n, M in D.matches(th, [release['cover']]) if V.real(M)]
            cover = max(found, default=0)
    sticker = bool(w and max(w, h) < SMALL and V.is_sticker(path, work))
    return Scan(path, round(w, 1), round(h, 1), disc, codes, cover, tracks, sticker)


def main():
    url, scans = sys.argv[1], sys.argv[4:]
    release = release_facts(url)
    with tempfile.TemporaryDirectory() as work:
        measured = []
        for n, s in enumerate(scans):
            print(f'SLEEVE_STEP looking at scan {n + 1} of {len(scans)}', file=sys.stderr, flush=True)
            measured.append(measure(s, work, release))
    groups = classify(measured, release)
    print(json.dumps({'groups': [{'part': p, 'files': g, 'why': r} for p, g, r in groups],
                      'why': {g[0]: r for _, g, r in groups},
                      'measured': {m.path: [m.w, m.h, m.shape, sorted(m.codes), m.cover, m.tracks] for m in measured}},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
