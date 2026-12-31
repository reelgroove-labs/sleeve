#!/usr/bin/env python3
"""Sorts CD scans by facts. CD only; vinyl uses scan_slots.py and is not affected.

Same call and output as scan_slots.py:
  scan_cd.py <discogs-url> <format> <slots> <scans...>
  last line: {"groups": [{"part", "files", "why"}], "why": {scan: reason}}

Facts, in this order:
1. cd: a disc of 120 mm (or 80 mm) -> cd, cd1, cd2 ...
2. front: matches the Discogs sleeve photo; without a photo: of the two sides of one card, the side with a code
(barcode, ISRC, UPC) is not the front -> front
3. the other side of the front card (same size) -> insert
3b. maxi single (front card with flap): the card of about 128 mm with a strip, or a confirmed insert outline
when the full glass was measured instead of the card -> insert
4. back card (about 150 x 118 with spines, or the cross shape of a super jewel, about 155 x 133): the side with the
barcode of the release, otherwise with most titles of the tracklist -> back; the other side -> inlay
5. a loose card that is not the other side of the front card, in a jewel case without a back card -> back
6. more pages next to a front that was found -> booklet_01, booklet_02 ...
7. a small thing with the shape of a sticker (never a card) -> sticker
8. no fact -> no name: you choose
A missing fact (no barcode, Discogs mentions no code) is never counter-evidence. (Claude, 29 Nov 2026)"""
import hashlib, json, os, re, subprocess, sys, tempfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

# sizes in mm, with the margin a scan has around the paper
SQUARE = (112, 136)
BACK_CARD = ((136, 162), (112, 126))
CROSS = ((145, 168), (127, 142))
SPREAD = ((228, 256), (112, 132))
SMALL = 100
SAME_CARD_MM = 8.0
MAXI_FRONT = ((150, 172), (115, 132))   # maxi single: front card with flap (Together Alone IT: 166 x 128 on the scan)
MAXI_INSIDE = ((124, 138), (115, 128))  # inside of that card: square + narrow strip (Together Alone IT: 132 x 126)
MAXI_CANDIDATE_PACKAGING = ('maxi', 'auto', 'unknown', 'jewel', 'slimjewel', None)
MAXI_FLAP_MAX = 40                # the flap of that front card beyond the sleeve photo (Everything, Hail: about 36 mm)
COVER_MIN = 40                    # matches with the Discogs sleeve photo (as in scan_slots)
COVER_SIZE = 0.10                 # the sleeve photo covers the size of the card to within 10%
GLASS_MIN = 175                   # short side (mm) larger than any CD part: a scan of the whole glass plate
SHADOW_AB = 3.0                   # shadow on the lid: a, b at most this far from the lid model (OpenCV Lab, 8 bit)
SHADOW_L_MIN = 100                # darker than this is print, not shadow on a light lid
SHADOW_MIN_MM, SHADOW_MAX_MM = 0.3, 5.0
NO_FACT = 'no fact for this part yet: choose it'


@dataclass
class Scan:
    path: str
    w: float                      # mm
    h: float
    disc: float = None            # diameter (mm) if there is a disc
    codes: set = field(default_factory=set)
    cover: int = 0                # matches with the Discogs sleeve photo
    tracks: int = 0               # titles of the tracklist that were read
    sticker: bool = False         # sticker shape (scan_slots.is_sticker)
    cover_mm: tuple = None        # (long, short) mm covered by the Discogs sleeve photo on this scan
    on_glass: bool = False        # w, h is the card on the glass plate, not the whole scan
    opened: str = None     # a complete leaf identified from the fold and the available glass
    whole_cover_match: bool = False  # layout across the registered photo, including its blank areas
    booklet_mm: tuple = None   # a square measured from a filled paper outline
    duplicate_of: str = None   # another scan with the same disc pixels
    full_outside: bool = False   # complete folded sheet with a registered front on one panel
    repeat_print: bool = False   # same disc printing on a separate exposure
    dark_maxi: object = None   # measured long-edge profiles of a complete dark-backed card

    digipak_panel: bool = False   # four source-confirmed edges of a single panel
    compact_maxi: str = None     # 'front' or 'insert' by physical outline, independent of printed side
    maxi_mm: tuple = None        # dimensions of the complete paper measured from its outline
    print_credits: int = 0       # distinct production or publishing terms on the printed panel
    round_print: bool = False   # circular print outline with a centre unlike the outer backing

    frame_mm: tuple = None     # raster bounds, independent of the tentative paper detector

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
            return 'other'                            # no dpi: size unknown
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


def cover_fits(s):
    """The Discogs sleeve photo covers the size of the card on the scan (to within 10%): then it is the front. A flyer
    or booklet page with the same picture smaller on it covers less (Who's Your Momma flyer: 99 of 121 mm)."""
    if not s.cover_mm or not s.long:
        return True                                   # no size: no counter-evidence
    cl, cs = s.cover_mm
    if abs(cl - s.long) <= COVER_SIZE * s.long and abs(cs - s.short) <= COVER_SIZE * s.short:
        return True
    # Fact: a maxi-single front card has a flap beyond the sleeve photo (R U Kiddin' Me: photo 135 of a 159 mm card;
    # the flap about 36 mm at most, see MAXI_FRONT). The photo covers the full width and the card up to the flap.
    return (s.on_glass and MAXI_FRONT[0][0] <= s.long <= MAXI_FRONT[0][1] and MAXI_FRONT[1][0] <= s.short <= MAXI_FRONT[1][1]
            and abs(cs - s.short) <= COVER_SIZE * s.short and 0 <= s.long - cl <= MAXI_FLAP_MAX)


def _digits_equal(a, b):
    a, b = a.lstrip('0'), b.lstrip('0')
    return len(a) >= 8 and a == b


def expected_barcodes(release):
    # Discogs also accepts textual identifiers such as "none".
    return [b for b in release.get('barcodes') or [] if b.isdigit() and len(b.lstrip('0')) >= 8]


def has_barcode(s, release):
    return any(_digits_equal(c, b) for c in s.codes for b in expected_barcodes(release))


def unambiguous_barcode(scan, release):
    """A single check-digit-valid product code, consistent with any known edition."""
    from scan_release_advice import barcode_key

    keys = {barcode_key(code) for code in scan.codes} - {''}
    expected = expected_barcodes(release)
    return len(keys) == 1 and (not expected or any(barcode_key(b) in keys for b in expected))


def codes_in(text):
    """ISRC (without hyphens) and UPC/EAN (12-14 digits, without leading zeros) from text."""
    out = set()
    for m in re.finditer(r'\b([A-Z]{2})[- ]?([A-Z0-9]{3})[- ]?(\d{2})[- ]?(\d{5})\b', text.upper()):
        out.add(''.join(m.groups()))
    for m in re.finditer(r'(?<!\d)((?:\d[ ]?){12,14})(?!\d)', text):
        out.add(re.sub(r'\D', '', m.group(1)).lstrip('0'))
    return out


J_CARD = re.compile(r'\bj[\s\-‐‑–]*card\b(?:\s+sleeve\b)?', re.IGNORECASE)
CD_PACKAGING = [  # (key, words Discogs uses for it), specific first; a digisleeve is not a digipak (no tray)
    ('maxi', ['j-card']),
    ('superjewel', ['super jewel']), ('slimjewel', ['slim jewel', 'slimline']), ('digisleeve', ['digisleeve']),
    ('digipak', ['digipak', 'digipack', 'digifile']),
    ('cardsleeve', ['cardboard sleeve', 'card sleeve', 'paper sleeve', 'cardsleeve', 'card wallet', 'cardboard wallet']),
    ('jewel', ['jewel case', 'jewelcase', 'jewel box'])]


def cd_packaging(fmt_names, texts):
    """Packaging from the Discogs text. If the text mentions several, the one after "issued in / comes in / housed in
    / released in / packaged in" counts (Trails of Fails 23252102: "...following the misprinted Digipak release.
    Issued in a regular jewel case.")."""
    # Normalize J-card before looking for "card sleeve", which is otherwise
    # also a substring of the folded jewel-case insert's name.
    blob = J_CARD.sub('j-card', ' '.join(texts).lower())
    found = [k for k, words in CD_PACKAGING if any(w in blob for w in words)]
    if len(found) > 1:
        m = re.search(r'(?:issued|comes|came|housed|released|packaged|presented)\s+in\s+(?:an?\s+|the\s+)?([^.;,]{0,40})', blob)
        if m:
            said = next((k for k, words in CD_PACKAGING if any(w in m.group(1) for w in words)), None)
            if said:
                return said
    return found[0] if found else 'unknown'


def release_packaging(url):
    """Packaging of a Discogs release for the bridge (CD)."""
    try:
        return release_facts(url, images=False)['packaging']
    except Exception:
        return 'unknown'


def identify_duplicate_discs(scans):
    """Skip a repeated source only when the decoded disc pixels are identical."""
    import cv2
    from PIL import Image

    discs = [scan for scan in scans if scan.disc]
    if len(discs) < 2:
        return
    seen = {}
    for scan in sorted(discs, key=lambda scan: (os.path.basename(scan.path).casefold(), scan.path)):
        try:
            with Image.open(scan.path) as source:
                if getattr(source, 'n_frames', 1) != 1:
                    continue
                encoding = (source.mode, tuple(source.info.get('dpi') or ()),
                            source.info.get('icc_profile'), source.getexif().get(274, 1))
            image = cv2.imread(scan.path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            key = (encoding, image.shape, image.dtype, hashlib.sha256(image).digest())
        except (OSError, ValueError):
            continue
        if key in seen:
            scan.duplicate_of = seen[key]
        else:
            seen[key] = scan.path


def identify_repeat_exposures(scans, release, work):
    """Match the printing and physical spindle when one CD is documented."""
    if release.get('disc_count') != 1:
        return
    import cv2, numpy as np
    import scan_discogs as D, scan_dpi, scan_slots
    from cd_uitsnijden import fit_center_hole

    eligible = [s for s in scans if not s.duplicate_of and 117 <= s.short <= s.long <= 140
                and s.long <= 1.08*s.short and not s.cover and not s.opened and not s.round_print]
    known = [s for s in eligible if s.disc]
    if not known or len(eligible) < 2:
        return

    evidence = {}
    angles = np.arange(360)*np.pi/180
    directions = np.float32(np.column_stack((np.cos(angles), np.sin(angles))))
    for scan in eligible:
        preview, scale = scan_slots.thumb(scan.path, work)
        dpi = scan_dpi.read(scan.path)
        if preview is None or not dpi:
            continue
        ppm = dpi*scale/25.4
        try:
            gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
            hole = fit_center_hole(gray, np.array(preview.shape[1::-1])/2, 60*ppm, ppm*25.4, directions)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        # The scanner lid, barcode rulers and the variable reflective hub
        # cannot establish identity. Match only print inside the disc.
        yy, xx = np.ogrid[:preview.shape[0], :preview.shape[1]]
        radius = np.hypot(xx-hole[0], yy-hole[1])/ppm
        artwork = preview.copy()
        artwork[(radius < 23) | (radius > 56)] = 127
        evidence[scan.path] = (artwork, hole, ppm)

    for scan in sorted(eligible, key=lambda s: s.path):
        if scan.path not in evidence or scan.duplicate_of:
            continue
        if scan.disc and not any(s.disc and s.path < scan.path for s in eligible):
            continue
        artwork, hole, ppm = evidence[scan.path]
        matches = []
        for original in known:
            if original is scan or original.duplicate_of or original.path not in evidence:
                continue
            if (scan.disc and original.path >= scan.path) or not same_card(scan, original):
                continue
            other, other_hole, other_ppm = evidence[original.path]
            for count, _, matrix, coverage in D.matches(artwork, [other], with_coverage=True):
                mapped = matrix[:, :2] @ hole[:2] + matrix[:, 2]
                if (count >= 100 and coverage >= .24 and
                        abs(np.hypot(*matrix[0, :2])*ppm/other_ppm - 1) <= .015 and
                        np.linalg.norm(mapped-other_hole[:2]) <= .55*other_ppm):
                    matches.append(original.path)
        if len(matches) == 1:
            scan.duplicate_of, scan.repeat_print = matches[0], True


def is_exact_panel_crop(spread_path, panel_path):
    """Recognize a digital copy of one complete end of the same spread."""
    from PIL import Image, ImageChops

    try:
        with Image.open(spread_path) as spread, Image.open(panel_path) as panel:
            if spread.height != panel.height or not spread.width/3 <= panel.width <= spread.width*.68:
                return False
            if spread.mode != panel.mode or spread.mode not in ('RGB', 'RGBA'):
                return False
            if max(high-low for low, high in panel.convert('RGB').getextrema()) < 50:
                return False
            for x in (0, spread.width-panel.width):
                # Native pixels, including alpha. A second optical scan
                # of the same face is still independent source evidence.
                candidate = spread.crop((x, 0, x+panel.width, spread.height))
                changes = ImageChops.difference(candidate, panel)
                if all(high == 0 for _, high in changes.getextrema()):
                    return True
    except (OSError, ValueError):
        return False
    return False


def maxi_extra(scan, height):
    return (not scan.sticker and not scan.round_print and scan.on_glass and not scan.compact_maxi
            and 70 <= scan.short <= 106 and 100 <= scan.long <= 160 and scan.short <= height - 12)


def insert_text(scan):
    return scan.tracks >= 2 or scan.print_credits >= 3


def measured_faces(scans):
    """Require actual paper outlines when one of the opposite faces is absent."""
    return all(s.on_glass and s.compact_maxi and s.maxi_mm and not s.opened for s in scans)


def no_side_markers(scan):
    """A repeated photo or track list cannot establish an inside or loose extra."""
    return (scan.cover < COVER_MIN and not scan.whole_cover_match
            and not scan.codes and not scan.print_credits and not scan.tracks)


def measured_maxi_groups(scans, release):
    """Assign a measured flap, its facing insert and any confirmed reverse panels."""
    wide = [s for s in scans if s.compact_maxi == 'front']
    fronts = [s for s in wide if s.cover >= COVER_MIN and cover_fits_maxi_leaf(s)]
    if len(fronts) > 1 and release.get('packaging') == 'maxi':
        # Otherwise the generic same-size rule can turn a second exposure
        # of the front into an insert, depending on import order.
        return [(s, 'unknown', 'multiple wide panels match the front photo') for s in wide]
    # The insert can repeat the artwork. A matching barcode on the
    # notched, wider panel is independent evidence for the outer flap.
    coded = [s for s in wide if has_barcode(s, release)]
    if not fronts and len(coded) == 1 and not any(
            s.compact_maxi == 'insert' and has_barcode(s, release) for s in scans):
        fronts = coded
    if len(fronts) != 1:
        return []
    front = fronts[0]
    _, height = front.maxi_mm or (front.long, front.short)
    narrow = [s for s in scans if s.compact_maxi == 'insert'
              and abs((s.maxi_mm or (s.long, s.short))[1] - height) <= 1.5]
    if not narrow:
        # A separate, square track sheet can be smaller than the notched
        # insert, but must have the same height as the measured flap.
        narrow = [s for s in scans if not s.compact_maxi and s.maxi_mm and s.tracks >= 2
                  and abs(s.maxi_mm[1] - height) <= 1.5]
    wider_reverse = [s for s in wide if s is not front and s.cover < COVER_MIN
                     and maxi_panels_match(s, front)]
    credits = [s for s in narrow if insert_text(s)]
    if not credits:
        credits = [s for s in narrow if s.tracks > 0]
    # A missing fourth face need not invalidate a measured pair. In the
    # incomplete case the photo must identify the outside independently.
    partial = (release.get('packaging') == 'maxi' and release.get('disc_count') in (None, 1)
               and front.cover >= COVER_MIN and front.cover_mm is not None and cover_fits_maxi_leaf(front)
               and (not front.codes or unambiguous_barcode(front, release))
               and len(wide) + len(narrow) == 3 and len(scans) == 3
               and measured_faces(scans)
               and not any(s.codes or s.whole_cover_match or (s.cover >= COVER_MIN and cover_fits(s))
                           for s in scans if s is not front))
    reverse = []
    if len(narrow) == 1:
        insert = narrow[0]
        # With both faces of the wide leaf present, the only narrow
        # scan could be the inside. Shape alone cannot tell which face.
        if partial and len(wider_reverse) == 1 and no_side_markers(wider_reverse[0]):
            reverse.append((wider_reverse[0], 'inside_01', 'the matching wide panel is the reverse of the maxi front'))
        if wider_reverse and not credits:
            return [(front, 'front', 'the printed cover or barcode identifies the wide outer panel'),
                    (insert, 'unknown', 'one narrow panel remains, but its printed side is not confirmed'),
                    *(reverse or [(other, 'unknown', 'a second wide panel cannot be the narrow insert')
                                  for other in wider_reverse])]
    elif len(narrow) == 2:
        if len(credits) != 1 or not maxi_panels_match(*narrow):
            return []
        insert = credits[0]
        other = next(s for s in narrow if s is not insert)
        if len(wider_reverse) == 1:
            reverse.append((wider_reverse[0], 'inside_01', 'the matching wide panel is the reverse of the maxi front'))
        elif not (partial and insert_text(insert) and no_side_markers(other)):
            return []
        reverse.append((other, 'inside_02', 'the matching narrow panel is the reverse of the maxi insert'))
    elif not narrow and len(wide) > 1 and release.get('packaging') == 'maxi':
        # A second flap has the same size, but can never be the narrow insert.
        return [(front, 'front', 'the printed cover or barcode identifies the wide outer panel'),
                *((s, 'unknown', 'another wide panel cannot establish the insert')
                  for s in wide if s is not front)]
    else:
        return []
    insert_reason = ('the measured notched panel of the same height identifies the maxi insert'
                     if insert.compact_maxi else 'the separate square track sheet matches the height of the maxi front')
    if len(narrow) == 2:
        insert_reason = 'the production credits identify the insert among the two matching narrow maxi panels'
    front_reason = ('the release barcode matches the measured maxi flap' if front in coded
                    else 'the cover photo matches the measured maxi paper and its flap')
    groups = [(front, 'front', front_reason),
              (insert, 'insert', insert_reason), *reverse]
    extras = [s for s in scans if maxi_extra(s, height)]
    groups.extend((scan, 'extra', 'a separate piece of print, smaller than both measured maxi panels') for scan in extras)
    return groups


def padded_maxi_front(scan, release):
    """A full-width registered sleeve inside a larger raster with a printed barcode."""
    if (scan.compact_maxi or scan.opened or scan.on_glass or scan.sticker or scan.round_print
            or not scan.frame_mm or not scan.cover_mm or scan.cover < 100
            or not unambiguous_barcode(scan, release)):
        return False
    width, height = scan.cover_mm
    # The registered picture must itself span a complete flap and face.
    # A small inset printed on the back of a sleeve cannot establish this.
    return (MAXI_FRONT[0][0] <= width <= MAXI_FRONT[0][1]
            and MAXI_FRONT[1][0] <= height <= MAXI_FRONT[1][1]
            and all(0 <= frame - paper <= 22 for frame, paper in zip(scan.frame_mm, scan.cover_mm)))


def remaining_maxi_groups(scans, release, front):
    """Use independent paper and print evidence after the normal paired checks."""
    if not scans:
        return []
    if front:
        if (front.compact_maxi == 'front' and front.maxi_mm and len(scans) == 1 and no_side_markers(scans[0])
                and maxi_extra(scans[0], front.maxi_mm[1])):
            return [(scans[0], 'extra', 'a measured loose sheet is smaller than the maxi front')]
        return []

    narrow = [s for s in scans if s.compact_maxi == 'insert']
    if not measured_faces(narrow) or any(s.codes or s.whole_cover_match or
                                         (s.cover >= COVER_MIN and cover_fits(s)) for s in narrow):
        return []
    # A padded front may be the only scan left, or it may be accompanied
    # by its measured insert. Never substitute the frame for the paper.
    if len(scans) == 1 + len(narrow) and len(narrow) <= 1:
        candidate = next(s for s in scans if s.compact_maxi != 'insert')
        if padded_maxi_front(candidate, release):
            groups = [(candidate, 'front', 'the printed barcode and full-size maxi artwork identify the front')]
            if narrow:
                sheet = narrow[0]
                if (abs(sheet.maxi_mm[1] - candidate.cover_mm[1]) > 1.5
                        or candidate.cover < 2.5 * sheet.cover):
                    return []
                groups.append((sheet, 'insert', 'the notched insert matches the height of the registered maxi front'))
            return groups

    # With no front to pair against, the notch alone cannot distinguish
    # the track sheet from its reverse. Require independent printed details.
    printed = [s for s in narrow if insert_text(s)]
    if len(printed) != 1 or len(narrow) > 2 or len(scans) > len(narrow) + 1:
        return []
    insert = printed[0]
    groups = [(insert, 'insert', 'the notched outline and printed tracks or production credits identify the insert')]
    if len(narrow) == 2:
        other = next(s for s in narrow if s is not insert)
        if not maxi_panels_match(insert, other) or not no_side_markers(other):
            return []
        groups.append((other, 'inside_02', 'the matching narrow panel is the reverse of the printed insert'))
    for s in scans:
        if s.compact_maxi == 'insert':
            continue
        if maxi_extra(s, insert.maxi_mm[1]) and no_side_markers(s):
            groups.append((s, 'extra', 'a measured loose sheet is smaller than the maxi insert'))
        elif not (len(narrow) == 2 and len(scans) == 3 and s.compact_maxi == 'front'
                  and s.maxi_mm and abs(s.maxi_mm[1] - insert.maxi_mm[1]) <= 1.5):
            return []
    return groups


def frame_limited_maxi_pair(scans, release):
    """Recognize separate leaves when one or more edges touch a compact scan frame."""
    if len(scans) != 2 or not all(scan.frame_mm and not scan.sticker for scan in scans):
        return None
    front, insert = sorted(scans, key=lambda scan: scan.frame_mm[0], reverse=True)
    width, height = front.frame_mm
    inside_width, inside_height = insert.frame_mm
    if not (150 <= width <= 174 and 115 <= height <= 130 and 122 <= inside_width <= 141
            and abs(height-inside_height) <= 1.8 and 15 <= width-inside_width <= 42):
        return None
    if (front.cover < max(100, 2.5*insert.cover) or not front.cover_mm
            or abs(front.cover_mm[1]-height) > .12*height or not 8 <= width-front.cover_mm[0] <= MAXI_FLAP_MAX):
        return None
    expected = release.get('barcodes') or []
    if not expected or has_barcode(insert, release):
        return None
    from scan_loose_maxi import flap_barcodes
    if not any(_digits_equal(code, barcode) for code in flap_barcodes(front.path) for barcode in expected):
        return None
    return front, insert


def maxi_panels_match(a, b):
    return all(abs(x-y) <= 1.5 for x, y in zip(a.maxi_mm or (a.long, a.short), b.maxi_mm or (b.long, b.short)))


def cover_fits_maxi_leaf(scan):
    if not scan.cover_mm:
        return cover_fits(scan)
    width, height = scan.maxi_mm or (scan.long, scan.short)
    photo_width, photo_height = scan.cover_mm
    return abs(photo_height-height) <= COVER_SIZE*height and -1 <= width-photo_width <= MAXI_FLAP_MAX


def same_back_print(first, second):
    """Register the print across the panel, beyond the shared barcode."""
    import tempfile
    import numpy as np
    import scan_dpi
    import scan_discogs as D
    import scan_slots as V

    with tempfile.TemporaryDirectory() as work:
        a, a_scale = V.thumb(first.path, work)
        b, b_scale = V.thumb(second.path, work)
    if a is None or b is None:
        return False
    a_ppm = scan_dpi.read(first.path)*a_scale
    b_ppm = scan_dpi.read(second.path)*b_scale
    if not a_ppm or not b_ppm:
        return False
    for matches, _, transform, coverage in D.matches(a, [b], with_coverage=True):
        scale = np.hypot(transform[0, 0], transform[1, 0])*a_ppm/b_ppm
        if matches >= 80 and coverage >= .28 and .97 <= scale <= 1.03:
            return True
    return False


def separate_digipak_panels(scans, release):
    """Identify loose outer and inner panels from physical and printed evidence."""
    panels = [s for s in scans if s.digipak_panel]
    backs = [s for s in panels if has_barcode(s, release)]
    fronts = [s for s in panels if s not in backs and s.cover >= COVER_MIN and s.cover_mm
              and -4 <= s.long - s.cover_mm[0] <= 38
              and abs(s.short-s.cover_mm[1]) <= s.short*COVER_SIZE]
    if len(fronts) != 1 or not backs:
        return []
    front = fronts[0]
    back = max(backs, key=lambda s: s.long)
    other_backs = [s for s in backs if s is not back]
    if abs(front.short-back.short) > 2.5 or any(
            abs(s.short-back.short) > 2 or not same_back_print(s, back) for s in other_backs):
        return []
    insides = [s for s in panels if s not in backs and s is not front and s.cover < COVER_MIN
               and abs(s.short-back.short) <= 2.5]
    back_reason = 'a measured digipak panel carries the release barcode'
    if other_backs:
        back_reason += '; the widest exposure of the registered back print retains the spine strips'
    return [
        (front, 'front', 'the registered cover photo fills the measured panel up to the spine'),
        (back, 'back', back_reason),
        *((scan, 'reference', 'the same back print is registered on the wider exposure')
          for scan in other_backs),
        *((scan, f'inside_{n:02d}', 'a separate measured panel matches the outer panels in height')
          for n, scan in enumerate(insides, 1)),
    ]


def isolated_card_role(scan, release):
    """Distinguish a lone front from the same artwork repeated on a rear panel."""
    import scan_discogs as D, scan_slots as V
    from scan_release_advice import printed_barcode

    photo = release['cover']
    with tempfile.TemporaryDirectory() as work:
        image, _ = V.thumb(scan.path, work)
    if image is not None:
        for count, _, matrix, coverage in D.matches(image, [photo], with_coverage=True):
            if count < COVER_MIN or not V.real(matrix):
                continue
            if whole_cover_matches(image, photo, matrix):
                return 'front', 'the complete printed layout matches the cover photo'
            # A broad match can fail registration on a clipped reference.
            # Only a local patch plus a decoded barcode supports a back.
            if coverage < .10:
                code = printed_barcode([{'path': scan.path}])
                expected = expected_barcodes(release)
                if code and (not expected or any(_digits_equal(code, b) for b in expected)):
                    return 'back', 'printed barcode and only a local repeat of the cover artwork'
    return 'unknown', 'the full cover layout could not be confirmed on the single card'


def paper_opening_confirmed(path):
    """Verify a one-sided shadow from a paper opening on the original scan."""
    import cv2, scan_dpi
    from scan_round_print import round_print_opening, round_print_outline

    dpi = scan_dpi.read(path)
    if not dpi:
        return False
    source = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if source is None:
        return False
    ppm = dpi / 25.4
    outline = round_print_outline(source, ppm)
    return outline is not None and round_print_opening(source, outline, ppm) is not None


def classify(scans, release):
    """[part, [paths], reason] per slot, in scan order."""
    part, why = {}, {}
    inside = []

    def put(s, p, r):
        part[s.path], why[s.path] = p, r

    packaging = release.get('packaging')
    discs = [s for s in scans if s.disc and not s.duplicate_of]
    if packaging == 'cardsleeve' and release.get('disc_count') in (None, 1):
        confirmed_discs = [s for s in discs if not s.round_print]
        if len(confirmed_discs) == 1:
            discs = confirmed_discs
        elif not confirmed_discs:
            # A round paper insert may also be 120 mm with a 15 mm hole.
            # With no separate CD, require independent paper-edge evidence.
            for s in scans:
                if s.round_print and not s.duplicate_of and paper_opening_confirmed(s.path):
                    put(s, 'extra', 'the round print has a paper opening with a one-sided shadow')
            discs = [s for s in discs if s.path not in part]
    duplicates = {}
    for s in scans:
        if s.duplicate_of:
            duplicates.setdefault(s.duplicate_of, []).append(os.path.basename(s.path))
            reason = ('the printed layout and spindle match another exposure of the single CD'
                      if s.repeat_print else 'identical disc pixels')
            put(s, 'reference', f'{reason}: {os.path.basename(s.duplicate_of)}')
    for n, s in enumerate(discs, 1):
        evidence = f'a {s.disc:.0f} mm disc lies on this scan'
        if s.path in duplicates:
            evidence += '; repeated scan kept as reference: ' + ', '.join(duplicates[s.path])
        put(s, 'cd' if len(discs) == 1 else f'cd{n}', evidence)
    free = lambda: [s for s in scans if s.path not in part]

    # A measured overlay is stronger evidence than the cover underneath.
    for s in free():
        if s.opened == 'sticker':
            put(s, 'sticker', 'a closed round sticker over the cover, absent from the artwork')
        elif s.sticker and s.shape == 'small':
            # Separate stickers must not invalidate two-leaf measurements.
            put(s, 'sticker', 'a small shape with rounded corners (a sticker)')

    if packaging in MAXI_CANDIDATE_PACKAGING or packaging == 'cardsleeve':
        for s in free():
            if s.round_print and len(discs) == 1 and release.get('disc_count') in (None, 1):
                put(s, 'extra', 'a separate round piece of print with a measured outline')
            elif (packaging == 'maxi' and not discs and s.round_print and not s.disc
                  and release.get('disc_count') in (None, 1) and paper_opening_confirmed(s.path)):
                put(s, 'extra', 'the round print has a paper opening with a one-sided shadow')

    if packaging in ('digipak', 'digisleeve'):
        spreads = [s for s in free() if s.on_glass and 268 <= s.long <= 290 and 122 <= s.short <= 128]
        outside = [s for s in spreads if s.opened == 'outside']
        if len(spreads) == 2 and len(outside) == 1:
            put(outside[0], 'outside', 'the Discogs cover fills one half of the open outer spread')
            other = next(s for s in spreads if s is not outside[0])
            put(other, 'inside', 'the other full-width spread of the opened package')

        if discs and len(free()) > 2:
            separated = separate_digipak_panels(free(), release)
            if separated:
                for scan, role, evidence in separated:
                    put(scan, role, evidence)
                return [[part.get(s.path, 'unknown'), [s.path], why.get(s.path, NO_FACT)] for s in scans]

    if packaging in ('digipak', 'digisleeve') and len(discs) == 1 and len(free()) == 2:
        from scan_digipak import panel_size

        panels = [s for s in free() if s.digipak_panel]
        backs = [s for s in panels if panel_size(s.long, s.short, 'back') and has_barcode(s, release)]
        if len(panels) == 2 and len(backs) == 1:
            back = backs[0]
            front_panel = next(s for s in panels if s is not back)
            if abs(front_panel.short - back.short) <= 2 and back.long - 2 <= front_panel.long <= back.long + 16:
                put(back, 'back', 'a measured digipak panel carries the release barcode')
                put(front_panel, 'front', 'the other measured digipak panel matches the back height')

    if len(discs) == 1 and len(free()) == 1 and free()[0].full_outside:
        put(free()[0], 'outside', 'the complete folded outside is on one sheet: the registered front, spine and adjoining panel')

    # An opening can put an extra panel on the glass. Use the paired scans
    # only when they show opposite complete leaves of the same fold.
    front = None
    if (len(discs) == 1 or (not discs and packaging == 'maxi')) and packaging in MAXI_CANDIDATE_PACKAGING:
        for scan, role, evidence in measured_maxi_groups(free(), release):
            put(scan, role, evidence)
            if role == 'front':
                front = scan
    if not front and packaging in ('maxi', 'slimjewel', 'jewel', 'unknown', None):
        fronts = [s for s in free() if s.opened == 'front']
        measured_front = None
        if len(fronts) == 1:
            candidate = fronts[0]
            if (candidate.on_glass and candidate.cover >= 50 and candidate.cover_mm
                    and 180 <= candidate.long <= 300 and 112 <= candidate.short <= 130):
                measured_front = candidate
                for other in free():
                    if (other is not candidate and MAXI_INSIDE[0][0] <= other.long <= MAXI_INSIDE[0][1]
                            and abs(other.short-candidate.short) <= SAME_CARD_MM
                            and is_exact_panel_crop(candidate.path, other.path)):
                        put(other, 'reference', 'a pixel-identical panel cropped from the open cover scan')
        inserts = [s for s in free() if s.opened == 'insert']
        if len(fronts) == len(inserts) == 1:
            front = fronts[0]
            put(front, 'front', 'the cover photo and the continuation of the open card identify the front with its flap')
            put(inserts[0], 'insert', 'the full leaf beyond the fold is visible, and the cover leaf runs off the glass')
            extras = [s for s in free() if s.on_glass and 70 <= s.short <= 100 and 100 <= s.long <= 150]
            if len(extras) == 1:
                put(extras[0], 'extra', 'a separate piece of print, smaller than both leaves of the open card')
            reverse = [s for s in free() if s.on_glass and s.cover < COVER_MIN
                       and 180 <= s.long <= 290 and 110 <= s.short <= 133]
            if len(reverse) == 2:
                from scan_cd_sheet import reverse_spread
                paths = [s.path for s in reverse]
                if reverse_spread(paths):
                    inside = paths
                    for s in reverse:
                        put(s, 'inside', 'two scans of the reverse of the folded card share print and show opposite ends')
        elif measured_front is not None:
            front = measured_front
            put(front, 'front', 'the source and cover photo confirm the front of the open card; no second leaf was confirmed')

    if not front and packaging in ('maxi', 'slimjewel', 'unknown', None) and len(discs) == 1 and len(free()) == 2:
        from scan_cd_sheet import matching_dark_maxi_profiles

        first, second = sorted(free(), key=lambda s: s.cover, reverse=True)
        if (same_card(first, second, tol=1.5) and first.cover_mm and first.cover >= 80
                and first.cover >= 2.5 * second.cover and cover_fits(first)
                and matching_dark_maxi_profiles(first.dark_maxi, second.dark_maxi)):
            front = first
            put(first, 'front', 'the release photo fits the full maxi card; its notches match the other side')
            put(second, 'insert', 'the measured outline and mirrored notches match the reverse of the front card')
        elif first.dark_maxi is not None and second.dark_maxi is not None and same_card(first, second, tol=1.5):
            for scan in (first, second):
                put(scan, 'unknown', 'two maxi-sized scans, but opposite sides are not confirmed')

    # The paper measurements are independent of whether the CD is in
    # the import. Without a disc require the user-confirmed packaging.
    if (not front and packaging in ('maxi', 'auto', 'unknown', None) and len(free()) == 2
            and (len(discs) == 1 or (not discs and packaging == 'maxi'))):
        measured_pair = separate_maxi_pair(free(), release)
        if measured_pair is not None:
            front, insert = measured_pair
            put(front, 'front', 'both long edges confirm the wider maxi front and its flap')
            put(insert, 'insert', 'both long edges confirm the narrower folded insert paired with the maxi front')

    if not front and packaging == 'maxi' and len(discs) == 1:
        compact_pair = frame_limited_maxi_pair(free(), release)
        if compact_pair is not None:
            front, insert = compact_pair
            put(front, 'front', 'the matching release artwork and barcode on the flap identify the compact maxi front')
            put(insert, 'insert', 'the narrower scan has the same height as the confirmed maxi front')

    # A missing leaf must not turn a measured insert into a front, or
    # the barcode on an isolated notched flap into a jewel-case back.
    if not front and packaging == 'maxi':
        flaps = [s for s in free() if s.compact_maxi == 'front']
        if len(flaps) == 1 and has_barcode(flaps[0], release) and not any(
                s.compact_maxi == 'insert' and has_barcode(s, release) for s in free()):
            front = flaps[0]
            put(front, 'front', 'the measured maxi flap carries the release barcode')

    # 2. front
    cover = max((s for s in free() if s.cover >= COVER_MIN and s.shape in ('square', 'back_card', 'cross', 'other')
                 and s.compact_maxi != 'insert' and cover_fits(s)), key=lambda s: s.cover, default=None)
    if not front and not cover and any(s.shape == 'back_card' and has_barcode(s, release) for s in free()):
        # A cropped reference can repeat on an inside page. The entire registered picture,
        # including its blank areas, must agree on exactly one square card in this jewel set.
        verified = [s for s in free() if s.shape == 'square' and s.whole_cover_match]
        if len(verified) == 1:
            front = verified[0]
            put(front, 'front', 'the complete printed layout matches the release cover photo')
    if (not front and cover and packaging == 'cardsleeve' and len(free()) == 1
            and release.get('cover') is not None):
        role, evidence = isolated_card_role(cover, release)
        put(cover, role, evidence)
        if role == 'front':
            front = cover
    elif not front and cover:
        front = cover
        put(front, 'front', f'matches the Discogs cover photo ({front.cover} points)')
    if not front:
        sq = [s for s in free() if s.shape == 'square' and not s.compact_maxi]
        expected = expected_barcodes(release)
        candidates = []
        for reverse in sq:
            pair = [s for s in sq if s is not reverse and same_card(s, reverse)]
            if len(pair) != 1:
                continue
            other = pair[0]
            if expected:
                if has_barcode(reverse, release) and not has_barcode(other, release):
                    candidates.append((other, reverse))
            elif reverse.codes and not other.codes:
                candidates.append((other, reverse))
        if len(candidates) == 1:
            front, reverse = candidates[0]
            evidence = 'the matching release barcode' if expected else 'a printed code (ISRC/UPC/barcode)'
            put(front, 'front', 'the other side of the measured card carries ' + evidence)
            reverse_part = 'back' if packaging == 'cardsleeve' else 'insert'
            put(reverse, reverse_part, 'this side of the measured card carries ' + evidence)
        elif expected and packaging == 'cardsleeve' and len(sq) == 2 and same_card(*sq) and any(s.codes for s in sq):
            for scan in sq:
                put(scan, 'unknown', 'the release barcode does not identify a unique side of this card')
    if not front and release.get('packaging') == 'maxi' and len(discs) == 1 and len(free()) == 2:
        # The selected packaging and the two distinct measured sizes identify a complete folded maxi card.
        outside = [s for s in free() if MAXI_FRONT[0][0] <= s.long <= MAXI_FRONT[0][1]
                   and MAXI_FRONT[1][0] <= s.short <= MAXI_FRONT[1][1]]
        inside = [s for s in free() if MAXI_INSIDE[0][0] <= s.long <= MAXI_INSIDE[0][1]
                  and MAXI_INSIDE[1][0] <= s.short <= MAXI_INSIDE[1][1]]
        if not inside and len(outside) == 1:
            inside = [s for s in free() if can_show_open_insert(s) and has_maxi_insert_outline(s.path)]
        if len(outside) == len(inside) == 1:
            front = outside[0]
            put(front, 'front', 'the larger card matches the selected maxi-single cover with flap')
            put(inside[0], 'insert', 'the narrower card matches the insert of the selected maxi single')
    if not front and release.get('packaging') == 'maxi' and release.get('cover') is not None and len(discs) == 1 and len(free()) == 2:
        # An opened card can cover more than one panel and defeat the overall size measurement.
        # Use the unique measured insert and a physically sized Discogs cover match on the other scan.
        inserts = [s for s in free() if has_maxi_insert_outline(s.path)]
        if len(inserts) == 1:
            candidate = next(s for s in free() if s is not inserts[0])
            if maxi_cover_on_glass(candidate.path, release['cover']):
                front = candidate
                put(front, 'front', 'the printed sleeve matches the Discogs photo at maxi-single size')
                put(inserts[0], 'insert', 'the fold and notch outline match a maxi-single insert on the scanner glass')
    # 3. insert: other side of the front card
    if front and not any(p in ('insert', 'back') for p in part.values()):
        other = [s for s in free() if s.shape == front.shape and s.shape in ('square', 'back_card') and same_card(s, front)]
        if (not other and front.shape == 'square'
                and any(s.shape == 'back_card' and has_barcode(s, release) for s in free())):
            # Glass around the booklet can make its scan wider than the front.
            measured = [s for s in free() if s.shape == 'square' and s.booklet_mm
                        and same_card(Scan('', *s.booklet_mm), front)]
            if len(measured) == 1:
                other = measured
        if len(other) > 1:                            # more cards of that size: only the other side without the sleeve photo on it
            other = [s for s in other if s.cover < COVER_MIN] or other
        if release.get('packaging') == 'cardsleeve' and len(other) > 1:
            other = [s for s in other if has_barcode(s, release)]
            if len(other) > 1:
                other = []
        if other:
            reverse_part = 'back' if release.get('packaging') == 'cardsleeve' else 'insert'
            mate = other[0]
            size = sorted(mate.booklet_mm, reverse=True) if mate.booklet_mm and not same_card(mate, front) else (mate.long, mate.short)
            put(mate, reverse_part, f'same size as the front ({size[0]:.0f} x {size[1]:.0f} mm): the other side of the front card')
    # 3b. maxi single: one card; outside the front with flap, inside the credits with a narrow strip (owner, 29 Nov)
    if front and not any(p == 'insert' for p in part.values()) and \
            MAXI_FRONT[0][0] <= front.long <= MAXI_FRONT[0][1] and MAXI_FRONT[1][0] <= front.short <= MAXI_FRONT[1][1]:
        candidates = [s for s in free() if MAXI_INSIDE[0][0] <= s.long <= MAXI_INSIDE[0][1] and MAXI_INSIDE[1][0] <= s.short <= MAXI_INSIDE[1][1]]
        if len(candidates) == 1:
            put(candidates[0], 'insert', 'the inside of the maxi-single front card (flap on the front, narrow strip inside)')
        elif not candidates:
            # When the generic edge finder misses the card, its size is still
            # that of the glass. Check the insert outline before assigning it.
            outlines = [s for s in free() if can_show_open_insert(s) and has_maxi_insert_outline(s.path)]
            if len(outlines) == 1:
                put(outlines[0], 'insert', 'the fold and notch outline match a maxi-single insert on the scanner glass')
    # 4. back card
    cards = [s for s in free() if s.shape in ('back_card', 'cross') and not s.compact_maxi]
    back = next((s for s in cards if has_barcode(s, release)), None)
    if back:
        put(back, 'back', 'the release barcode is on this card')
    elif cards and max(s.tracks for s in cards) > 0:
        back = max(cards, key=lambda s: s.tracks)
        put(back, 'back', f'{back.tracks} track titles of the release are on this card')
    if back and release.get('packaging') != 'cardsleeve':
        mate = [s for s in free() if s.shape == back.shape]
        if len(mate) == 1:
            put(mate[0], 'inlay', 'the other side of the back card (same size): the inlay')
    # 5. loose card as back (maxi single)
    if front and not back and (release.get('packaging') or 'unknown') in ('jewel', 'superjewel', 'unknown'):
        loose = [s for s in free() if s.shape in ('square', 'back_card') and not same_card(s, front)]
        if len(loose) == 1:
            put(loose[0], 'back', 'a separate card, not the other side of the front card: the back')
    # 6. booklet next to a front that was found
    if front:
        pages = [s for s in free() if s.shape in ('square', 'spread')]
        # Number loose spreads in capture order when a unique scanner
        # counter is available. Folder order (including a reversed import)
        # says nothing about which of the two faces was scanned first.
        counters = [re.search(r'(?:^|[_ -])(\d+)$', os.path.splitext(os.path.basename(s.path))[0])
                    for s in pages]
        if len(pages) > 1 and all(counters):
            numbers = [int(m[1]) for m in counters]
            if len(set(numbers)) == len(pages):
                pages = [s for _, s in sorted(zip(numbers, pages))]
        for n, s in enumerate(pages, 1):
            put(s, f'booklet_{n:02d}', 'a further page of the booklet')
    # A slow Vision request can leave two measured sleeve sides unassigned.
    # Decode the printed barcode independently before asking for a manual role.
    if packaging == 'cardsleeve' and len(discs) == 1 and not front and not back:
        remaining = free()
        if len(remaining) == 1 and not discs[0].round_print and release.get('disc_count') in (None, 1):
            card = remaining[0]
            # A bare code or an ISRC is not sufficient on a lone scan.
            # Require the selected edition or separate rear-print evidence.
            if (card.shape == 'square' and card.on_glass and not card.whole_cover_match
                    and not card.compact_maxi and not card.opened and not card.round_print
                    and unambiguous_barcode(card, release)):
                if expected_barcodes(release):
                    put(card, 'back', 'the barcode on the measured card matches the selected release')
                elif card.print_credits >= 3:
                    put(card, 'back', 'a valid barcode and production credits identify the rear of the measured card')
        if (len(remaining) == 2 and all(s.shape == 'square' and not s.codes for s in remaining)
                and same_card(*remaining)):
            from scan_release_advice import printed_barcode

            decoded = [(s, printed_barcode([{'path': s.path}])) for s in remaining]
            matches = [(s, code) for s, code in decoded if code]
            if len(matches) == 1:
                reverse, code = matches[0]
                expected = expected_barcodes(release)
                if not expected or any(_digits_equal(code, value) for value in expected):
                    other = next(s for s in remaining if s is not reverse)
                    put(reverse, 'back', 'a second barcode reader found the printed barcode on this side of the sleeve')
                    put(other, 'front', 'the other side of the measured sleeve carries the barcode')
    if (packaging == 'maxi' and len(discs) <= 1 and release.get('disc_count') in (None, 1)
            and not any(p in ('insert', 'back', 'inside', 'outside', 'unknown') for p in part.values())):
        for scan, role, evidence in remaining_maxi_groups(free(), release, front):
            put(scan, role, evidence)
    out = []
    for s in scans:
        if s.path in inside[1:]:
            continue
        p = part.get(s.path, 'unknown')
        out.append([p, inside if s.path in inside else [s.path], why.get(s.path, NO_FACT)])
    return out


# ---------- measurements on real scans ----------

def separate_maxi_pair(scans, release):
    """Use the same physical panel checks as Process for two compact scans."""
    import cv2
    import scan_dpi
    from scan_loose_maxi import scanned_panel

    panels = {}
    for scan in scans:
        dpi = scan_dpi.read(scan.path)
        if not dpi:
            return None
        image = cv2.imread(scan.path, cv2.IMREAD_UNCHANGED)
        measured = scanned_panel(image, dpi)
        if measured is None:
            return None
        role, paper, _ = measured
        if role in panels:
            return None
        panels[role] = (scan, paper.shape[0] * 25.4 / dpi)
    front, front_height = panels['front']
    insert, insert_height = panels['insert']
    height_difference = abs(front_height - insert_height)
    if height_difference <= 1.5:
        return front, insert
    # A trimmed insert can be slightly shorter than the outer card. For that
    # extra tolerance require both the release image and its barcode.
    barcodes = release.get('barcodes')
    if height_difference <= 2.5 and release.get('packaging') == 'maxi' and front.cover >= COVER_MIN and barcodes:
        # Sorting normally skips barcode detection after finding a strong cover
        # match. Read it here only when it can corroborate the measured pair.
        if has_barcode(front, release) or any(_digits_equal(code, expected)
                                             for code in cd_barcodes(front.path) for expected in barcodes):
            return front, insert
    return None


def maxi_cover_on_glass(path, photo):
    import numpy as np
    import scan_dpi
    import scan_discogs as D
    import scan_slots as V
    dpi = scan_dpi.read(path)
    if not dpi:
        return False
    with tempfile.TemporaryDirectory() as work:
        preview, scale = V.thumb(path, work)
    if preview is None:
        return False
    for count, _, matrix in D.matches(preview, [photo]):
        if count < COVER_MIN or not V.real(matrix):
            continue
        ppm = dpi * scale / 25.4
        size = np.array(photo.shape[:2]) / (np.hypot(*matrix[0, :2]) * ppm)
        if 110 <= min(size) <= 132 and 118 <= max(size) <= 172:
            return True
    return False


def can_show_open_insert(scan):
    return scan.short >= MAXI_INSIDE[1][0] and scan.long >= 180


def has_maxi_insert_outline(path):
    import cv2, numpy as np
    import scan_cd_opencv, scan_dpi

    try:
        return scan_cd_opencv.crop(path, 'insert', 'cd-maxi', scan_dpi.read(path)) is not None
    except (ValueError, cv2.error, IndexError, np.linalg.LinAlgError):
        return False


def release_facts(url, images=True):
    """Barcodes, packaging, track titles and the Discogs sleeve photo of the release."""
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
    disc_counts = [str(f.get('qty') or '') for f in fmts if (f.get('name') or '').lower() == 'cd']
    disc_count = sum(int(q) for q in disc_counts) if disc_counts and all(q.isdigit() for q in disc_counts) else None
    return {'packaging': pk, 'disc_count': disc_count,
            'barcodes': [re.sub(r'\D', '', i.get('value', '')) for i in rel.get('identifiers', []) if i.get('type') == 'Barcode'],
            'tracks': [t['title'] for t in rel.get('tracklist', []) if t.get('title')], 'cover': cover}


def ocr_text(path):
    try:
        r = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), path], capture_output=True, text=True, timeout=180)
    except (subprocess.TimeoutExpired, OSError):
        return ''
    return '\n'.join(l.split('\t', 2)[-1] for l in r.stdout.splitlines())


def cd_barcodes(path):
    """Run Vision's barcode detector independently of text recognition."""
    try:
        result = subprocess.run([os.path.join(HERE, 'sleeve_ocr'), path, '--barcodes'],
                                capture_output=True, text=True, timeout=15, check=True)
        return {re.sub(r'\D', '', value) for value in json.loads(result.stdout)['barcodes']}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError):
        return set()


def card_box_on_glass(a, ppm, angle=None):
    """(long, short) mm and (x0, y0, x1, y1) px of the card that lies on a scan of the whole glass plate, or None.
    
    Lid: a smooth surface (2nd degree, per Lab channel) through the lid pixels, because the lid is not equally
    light everywhere. Content: what clearly deviates from that surface; angle from the content; then per side the
    first paper edge (Sobel profile) outside the content. White paper on a white lid has no colour, but it does
    have an edge."""
    import cv2, numpy as np
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = a.shape[:2]; b = max(3, int(.02 * min(h, w)))
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    lid = np.median(ring, 0)
    # Fact (owner, 5 Dec, R U Kiddin' Me): a card can lie on coloured paper that is smaller than the glass, with lid
    # around it. Then the paper is the background, not the lid: the card is what lies on the paper, and the lid
    # outside the paper is not part of it. Without coloured paper (white lid) nothing changes.
    import scan_cd_sheet
    paper_bg = scan_cd_sheet.sheet_colour(a)
    if paper_bg is not None:
        lid = paper_bg
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); xn, yn = xx / w - .5, yy / h - .5
    A = np.stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], -1).reshape(-1, 6)
    sel = (np.linalg.norm(lab - lid, axis=2) < 25).reshape(-1)
    if sel.sum() < 1000:
        return None
    model = np.empty_like(lab)
    for c in range(3):
        v = lab[:, :, c].reshape(-1)
        use = sel.copy()
        for _ in range(3):
            coef = np.linalg.lstsq(A[use][::7], v[use][::7], rcond=None)[0]
            res = np.abs(A @ coef - v); use = sel & (res < max(3.0, np.percentile(res[use], 80)))
        model[:, :, c] = (A @ coef).reshape(h, w)
    obj = (np.linalg.norm(lab - model, axis=2) > 14).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    obj[:b] = obj[-b:] = 0; obj[:, :b] = obj[:, -b:] = 0
    n, lbl, st, _ = cv2.connectedComponentsWithStats(obj, 8)
    keep = [k for k in range(1, n) if st[k, 4] >= 4 * ppm * ppm]
    if paper_bg is not None:
        # on the paper: inside its outline (the paper with the holes the cards make in it filled)
        paper = (np.linalg.norm(lab - paper_bg, axis=2) < 12).astype(np.uint8)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        out_ = np.pad(1 - paper, 1, constant_values=1)
        cv2.floodFill(out_, None, (0, 0), 2)
        on_paper = out_[1:-1, 1:-1] != 2
        keep = [k for k in keep if on_paper[lbl == k].mean() > .5]
        # the whole card differs from the coloured paper (white paper too), so it is one piece: the largest. Small
        # pieces are flaws in the paper (R U Kiddin' Me single back: a dent at the paper edge, 4 x 6 mm).
        keep = [max(keep, key=lambda k: st[k, 4])] if keep else keep
    if not keep:
        return None
    inside = np.isin(lbl, keep)
    pts = np.column_stack(np.nonzero(inside))[:, ::-1].astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    if rw < rh:
        ang -= 90
    ang = ((ang + 45) % 90) - 45
    if angle is not None:                             # image already straightened on the paper edges: keep that angle
        ang = angle
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    g = cv2.warpAffine(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32), M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    ys, xs = np.nonzero(cv2.warpAffine(inside.astype(np.uint8), M, (w, h)) > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    gb = cv2.GaussianBlur(g, (0, 0), 1.0)
    colp = np.abs(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3))[y0:y1 + 1].mean(0)
    rowp = np.abs(cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))[:, x0:x1 + 1].mean(1)
    # on coloured paper the content is the card itself: its own boundary is the edge, so start just inside it
    reach, inset = int(30 * ppm), (3 if paper_bg is not None else -3)

    def edge(prof, start, stop, step, fallback):
        band = [i for i in range(start, stop, step) if b <= i < len(prof) - b]
        if not band:
            return fallback
        thr = max(np.median(prof[band]) * 3.0, np.percentile(prof, 50) * 3.0, 1.5)
        return next((i for i in band if prof[i] >= thr), fallback)
    # Fact (maxi; owner, 3 Dec): the flap (about 36 mm of 157) is 1-2 mm narrower than the main panel. Averaged over
    # the full length, that inner edge can already be strong enough (Hail inside: card 118.5 instead of 120.5 mm). So
    # measure each side in 8 strips; the edge of the main panel is in most strips, so take the median.
    sx = np.abs(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3))[y0:y1 + 1]
    sy = np.abs(cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))[:, x0:x1 + 1]

    def edge8(sob, ax, start, stop, step, fallback):
        e_ = [edge(p_.mean(ax), start, stop, step, None) for p_ in np.array_split(sob, 8, axis=ax)]
        e_ = [v_ for v_ in e_ if v_ is not None]
        return int(round(float(np.median(e_)))) if e_ else edge((sob.mean(ax)), start, stop, step, fallback)
    L = edge8(sx, 0, x0 + inset, x0 - reach, -1, x0); R = edge8(sx, 0, x1 - inset, x1 + reach, 1, x1)
    T = edge8(sy, 1, y0 + inset, y0 - reach, -1, y0); B = edge8(sy, 1, y1 - inset, y1 + reach, 1, y1)
    # Fact: a thick card lifts the lid, which casts a shadow on the lid along one side (Graduated Fool promo, Girl:
    # 1.5-3.7 mm at the right). That shadow has the colour of the lid (a, b equal to the lid model), is darker, and
    # gets darker towards the paper. The paper starts where that band ends: the colour deviates, it gets lighter
    # again, or there is a sharp step to dark print. That band is lid, not paper.
    rl = cv2.warpAffine(lab, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    rm = cv2.warpAffine(model, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def shadow(pos, step, horiz):
        lo, hi = (T, B) if horiz else (L, R)
        q = (hi - lo) // 4
        if q < 5:
            return 0
        k, lmin, far, first = 0, 1e9, int(SHADOW_MAX_MM * ppm), 0.0
        while k < far:
            i = pos + step * (k + 1)               # from the outer edge inwards
            if not (0 <= i < (w if horiz else h)):
                return 0
            sl = (slice(lo + q, hi - q), i) if horiz else (i, slice(lo + q, hi - q))
            px, md = np.median(rl[sl], 0), np.median(rm[sl], 0)
            # on a narrow crop the shadow drags the lid model along (GF promo insert: model L down, b +3 at the edge):
            # take the light from the lightest of model and lid edge, the hue from the lid edge (the lid is equally
            # colourless everywhere)
            mL = max(float(md[0]), float(lid[0]))
            if (np.hypot(px[1] - lid[1], px[2] - lid[2]) > SHADOW_AB or px[0] > mL - 4
                    or px[0] > lmin + 3 or px[0] < SHADOW_L_MIN):
                break
            if k == 0:
                first = float(px[0])
            lmin = min(lmin, px[0]); k += 1
        # a shadow band really gets darker; plain grey paper does not
        if k and first - lmin < 10:
            return 0
        return k if int(SHADOW_MIN_MM * ppm) <= k < far else 0   # no end found: no shadow band
    sh = {'l': shadow(L, 1, True), 'r': shadow(R, -1, True), 't': shadow(T, 1, False), 'b': shadow(B, -1, False)}
    L += sh['l']; R -= sh['r']; T += sh['t']; B -= sh['b']
    W, H = (R - L) / ppm, (B - T) / ppm
    Mi = cv2.invertAffineTransform(M)                 # the rectangle back on the scan (not straightened)
    c = np.array([[L, T, 1], [R, T, 1], [R, B, 1], [L, B, 1]], np.float32) @ Mi.T
    # fourth: per side (l, t, r, b) the shadow band in mm left out as lid (on the straightened image)
    return (max(W, H), min(W, H), (float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())),
            {k: round(v / ppm, 2) for k, v in sh.items()}, float(ang))   # fifth: the angle of the paper (degrees, getRotationMatrix2D)


def card_on_glass(a, ppm):
    """(long, short) mm of the card on a scan of the whole glass plate, or None."""
    r = card_box_on_glass(a, ppm)
    return r[:2] if r else None


def whole_cover_matches(scan, photo, transform):
    """Compare the complete registered image, including areas with no feature points."""
    import cv2, numpy as np
    h, w = photo.shape[:2]
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    source = cv2.transform(corners[None], cv2.invertAffineTransform(transform))[0]
    if np.any(source < 0) or np.any(source > np.array(scan.shape[1::-1])-1):
        return False
    registered = cv2.warpAffine(scan, transform, (w, h))
    def tones(image):
        return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.float32)
    reference = tones(photo)
    if reference.std() < 5:
        return False
    return cv2.matchTemplate(tones(registered), reference, cv2.TM_CCOEFF_NORMED)[0, 0] >= .85


def square_booklet_size(preview, ppm):
    """A closed, filled square can give the booklet size independently of its scan margins."""
    import cv2
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        outline = max(contours, key=cv2.contourArea)
        width, height = cv2.minAreaRect(outline)[1]
        if (116*ppm <= min(width, height) and max(width, height) <= 123*ppm
                and cv2.contourArea(outline) >= .95*width*height):
            return round(width/ppm, 1), round(height/ppm, 1)
    return None


def tray_print_spans_frame(preview, ppm):
    """Printed edges must extend over a tray card before trusting the scan frame over an interior island."""
    import cv2, numpy as np
    gray = cv2.GaussianBlur(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    ys, xs = np.nonzero(cv2.Canny(gray, 40, 100))
    if not len(xs):
        return False
    spans = [np.diff(np.quantile(axis, [.005, .995]))[0]/ppm for axis in (xs, ys)]
    return Scan('', *spans).shape == 'back_card'


def compact_cd_with_spindle(path):
    """Corroborate a missed circle using the native CD crop and a measured centre opening."""
    from cd_uitsnijden import crop_disc
    import cv2, numpy as np
    import scan_dpi

    dpi = scan_dpi.read(path)
    if not dpi:
        return False
    source = cv2.imread(path, cv2.IMREAD_COLOR)
    if source is None or any(not 119 <= side*25.4/dpi <= 151 for side in source.shape[:2]):
        return False
    try:
        cut, _ = crop_disc(source, dpi)
    except (ValueError, cv2.error):
        return False
    if any(not 115 <= side*25.4/dpi <= 121 for side in cut.shape[:2]):
        return False
    mask = np.uint8(cut[:, :, 3] < 128)
    h, w = mask.shape
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    hole = labels[h//2, w//2]
    if not hole:
        return False
    x, y, width, height, area = stats[hole]
    return bool(np.linalg.norm(centers[hole] - (w/2, h/2)) <= .7*dpi/25.4
            and all(13 <= side*25.4/dpi <= 16 for side in (width, height))
            and x > 0 and y > 0 and .73 <= area/(width*height) <= .84)


def measure(path, work, release):
    import scan_dpi, scan_slots as V, scan_discogs as D, cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        wpx, hpx = im.size
    dpi = scan_dpi.read(path)
    w, h = (wpx / dpi * 25.4, hpx / dpi * 25.4) if dpi else (0.0, 0.0)
    disc = None
    th, scale = V.thumb(path, work)                   # as in scan_slots: the circle on the thumbnail (about 1600 px)
    if th is not None:
        if dpi and V.has_cd(th, dpi * scale / 25.4):
            disc = 120.0
        elif (not dpi or (max(w, h) <= SQUARE[1] and max(w, h) / max(min(w, h), 1) <= 1.08)) and \
                any(V.has_cd(th, min(th.shape[:2]) / d) for d in range(118, 133)):
            # disc that fills 90-100% of an (almost) square scan: no dpi (psd), or a CD that was already cut out and
            # is not exactly 120 mm (Trails of Fails cd.psd as a PNG copy: 116 mm)
            disc = 120.0
            if not dpi:
                w, h = 120.0, 120.0
    if disc is None and release.get('packaging') == 'cardsleeve' and compact_cd_with_spindle(path):
        disc = 120.0
    packaging = release.get('packaging')
    can_be_round_print = ((not disc and packaging in MAXI_CANDIDATE_PACKAGING)
                          or (packaging == 'cardsleeve' and release.get('disc_count') in (None, 1)))
    if th is not None and dpi and can_be_round_print:
        from scan_round_print import round_print_outline

        if round_print_outline(th, dpi * scale / 25.4) is not None:
            if not disc:
                return Scan(path, round(w, 1), round(h, 1), round_print=True)
            from scan_round_print import round_print_without_hub

            # Keep the disc candidate until a separate CD is found in the set.
            source = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            outline = round_print_outline(source, dpi / 25.4) if source is not None else None
            if outline is not None and round_print_without_hub(source, outline, dpi):
                return Scan(path, round(w, 1), round(h, 1), disc=disc, round_print=True)
    if disc:
        # Any text on the disc is read later when setting it upright.
        return Scan(path, round(w, 1), round(h, 1), disc=disc)
    on_glass = open_panel = False
    compact_maxi = None
    dark_maxi = None
    digipak_panel = False
    scan_long, scan_short = sorted((w, h), reverse=True)
    trimmed_spread = scan_long >= 180 and scan_short >= 115
    trimmed_maxi = (release.get('cover') is not None and MAXI_FRONT[0][0] <= scan_long < 180
                    and MAXI_FRONT[1][0] <= scan_short <= 150)
    compact_print = (release.get('packaging') in ('maxi', 'slimjewel', 'jewel', 'unknown', None)
                     and release.get('cover') is not None and 70 <= scan_short <= 106
                     and 100 <= scan_long <= 160)
    trimmed_sleeve = (release.get('packaging') == 'cardsleeve' and scan_short >= SQUARE[0]
                      and SQUARE[1] < scan_long <= SQUARE[1] + 20 and scan_long <= 1.12 * scan_short)
    if (th is not None and dpi and release.get('packaging') in MAXI_CANDIDATE_PACKAGING
            and 124 <= scan_long <= 190 and 115 <= scan_short <= 155):
        import scan_cd_sheet
        compact_maxi = scan_cd_sheet.compact_maxi_outline(th, dpi * scale / 25.4)
        if compact_maxi is None:
            # A JPEG thumbnail can blur a shallow notch into the stock.
            source = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if source is not None:
                native_scale = min(1., 1280 / max(source.shape[:2]))
                preview = cv2.resize(source, None, fx=native_scale, fy=native_scale,
                                     interpolation=cv2.INTER_AREA)
                compact_maxi = scan_cd_sheet.compact_maxi_outline(preview, dpi * native_scale / 25.4)
    explicit_maxi_size = (release.get('packaging') == 'maxi'
                          and 124 <= scan_long <= 190 and 115 <= scan_short <= 155)
    compact_digipak = (release.get('packaging') in ('digipak', 'digisleeve')
                       and 119 <= scan_short <= 175 and 132 <= scan_long <= 215)
    if th is not None and dpi and (scan_short > GLASS_MIN or trimmed_spread or trimmed_maxi
                                   or trimmed_sleeve or compact_print or explicit_maxi_size or compact_digipak):
        # Measure the card even when unused glass around it was removed.
        import scan_cd_sheet
        open_card = None
        ppm = dpi * scale / 25.4
        if release.get('packaging') in ('maxi', 'slimjewel', 'unknown', None) and trimmed_maxi:
            dark_maxi = scan_cd_sheet.dark_maxi_outline(th, ppm)
        if dark_maxi is None and release.get('cover') is not None and scan_cd_sheet.sheet_colour(th) is not None:
            # opened card on coloured paper: the free panel counts, not the front attached to it
            open_card = scan_cd_sheet.panel(path, [release['cover']], dpi)
        if release.get('packaging') in ('digipak', 'digisleeve'):
            from scan_digipak import measure as measure_digipak

            panel = measure_digipak(path, dpi)
            if panel is not None:
                w, h = panel
                digipak_panel = True
        if digipak_panel:
            card = w, h
        elif dark_maxi is not None:
            card = dark_maxi[0]
        elif compact_maxi and explicit_maxi_size:
            card = compact_maxi[1]
            open_card = None
        elif open_card:
            card = open_card['mm']
        else:
            card = card_on_glass(th, ppm)
            if card is None and release.get('packaging') == 'cardsleeve':
                from kartonnen_single import card_on_coloured_backing
                corners = card_on_coloured_backing(th, ppm)
                if corners is not None:
                    sides = cv2.norm(corners[0]-corners[1])/ppm, cv2.norm(corners[1]-corners[2])/ppm
                    card = tuple(sorted(sides, reverse=True))
        if card:
            w, h = card; on_glass = True; open_panel = open_card is not None
    cover, cover_mm = 0, None
    opened = 'insert' if open_panel else None
    if release.get('cover') is not None and not open_panel:
        if th is not None:
            found = [(k, M) for k, n, M in D.matches(th, [release['cover']]) if V.real(M)]
            if found:
                cover, M = max(found, key=lambda f: f[0])
                if dpi:                               # the photo back on the scan: how many mm does it cover
                    import numpy as np
                    s = float(np.hypot(M[0, 0], M[1, 0])); ppm = dpi * scale / 25.4
                    ch, cw = release['cover'].shape[:2]
                    cover_mm = (max(cw, ch) / s / ppm, min(cw, ch) / s / ppm)
                    if cover >= 50 and on_glass and 180 <= max(w, h) <= 291 and 112 <= min(w, h) <= 130:
                        from scan_cd_sheet import cover_corners, open_maxi_part, open_maxi_reference, panel_extent
                        corners = cover_corners(M, release['cover'])
                        if release.get('packaging') in ('digipak', 'digisleeve'):
                            long, short, before, _ = panel_extent(corners, th.shape, ppm)
                            if (130 <= long <= 147 and 119 <= short <= 132 and before >= long
                                    and np.all(corners >= 0) and np.all(corners < th.shape[1::-1])):
                                opened = 'outside'
                        else:
                            opened = open_maxi_part(open_maxi_reference(corners, ppm, min(w, h)), th.shape, ppm)
                    elif (cover >= 50 and not on_glass and 181 < scan_long <= 300 and 115 <= scan_short <= 150
                          and release.get('packaging') in ('maxi', 'slimjewel', 'jewel', 'unknown', None)):
                        from scan_cd_sheet import cover_corners, crop_open_maxi, open_maxi_part
                        leaf = open_maxi_part(cover_corners(M, release['cover']), th.shape, ppm)
                        if leaf:
                            try:
                                measured = crop_open_maxi(path, [release['cover']], dpi, leaf)
                            except (ValueError, cv2.error, IndexError, np.linalg.LinAlgError):
                                measured = None
                            if measured is not None:
                                h, w = (n * 25.4 / dpi for n in measured.shape[:2])
                                on_glass, opened = True, leaf
                    elif cover >= 60:
                        from scan_cd_sheet import cover_corners, round_sticker_on_cover, sticker_case_format
                        if sticker_case_format(scan_long, scan_short) and round_sticker_on_cover(
                                th, cover_corners(M, release['cover']), release['cover'], ppm):
                            opened = 'sticker'
    scan = Scan(path, round(w, 1), round(h, 1), disc=disc, cover=cover,
                cover_mm=tuple(round(x, 1) for x in cover_mm) if cover_mm else None,
                on_glass=on_glass, opened=opened,
                compact_maxi=compact_maxi[0] if compact_maxi else None,
                maxi_mm=compact_maxi[1] if compact_maxi else None,
                frame_mm=(scan_long, scan_short) if dpi else None)
    if (opened in (None, 'front') and cover >= 50 and trimmed_spread and release.get('packaging') in ('maxi', 'slimjewel', 'unknown', None)
            and scan_long >= 258 and scan_short <= 150 and cover_mm and 112 <= min(cover_mm) <= 132):
        from scan_cd_sheet import cover_corners, foldout_outline, front_on_foldout
        outline = foldout_outline(th, ppm)
        if outline is None:
            # At sorting resolution a thin boundary can be interrupted by
            # JPEG thumbnail artefacts. Measure it at the crop's resolution.
            source = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if source is not None and source.shape[:2] == (hpx, wpx):
                edge_scale = min(1., 15 * 25.4 / dpi)
                edge_image = cv2.resize(source, None, fx=edge_scale, fy=edge_scale,
                                        interpolation=cv2.INTER_AREA)
                native = foldout_outline(edge_image, dpi * edge_scale / 25.4)
                if native is not None:
                    mm, contour, centre, angle = native
                    ratio = scale / edge_scale
                    outline = mm, contour.astype(np.float32) * ratio, tuple(v * ratio for v in centre), angle
        if outline is not None and front_on_foldout(cover_corners(M, release['cover']), outline, ppm):
            scan.full_outside = True
            scan.w, scan.h = map(lambda value: round(value, 1), outline[0])
            scan.on_glass = True
    if dark_maxi is not None:
        scan.dark_maxi = scan_cd_sheet.dark_maxi_profile(dark_maxi, ppm)
    if dpi and th is not None and not opened and scan.shape == 'square':
        ppm = dpi * scale / 25.4
        if cover < COVER_MIN:
            scan.booklet_mm = square_booklet_size(th, ppm)
        elif (not cover_fits(scan) and scan.short*.70 <= min(cover_mm)
              and scan.long*.70 <= max(cover_mm)):
            scan.whole_cover_match = whole_cover_matches(th, release['cover'], M)
    scan.digipak_panel = digipak_panel
    # Prefer measurements that resolve the slot without text recognition.
    wide_card = on_glass and max(w, h) >= 180 and 110 <= min(w, h) <= 133
    front_photo = cover >= COVER_MIN and cover_fits(scan)
    if digipak_panel or (opened is None and not wide_card and not front_photo):
        scan.codes = cd_barcodes(path)
    if opened is None and not wide_card and not front_photo and not has_barcode(scan, release):
        text = ocr_text(path)
        scan.codes.update(codes_in(text))
        norm = lambda t: re.sub(r'[^a-z0-9]', '', t.lower())
        low = norm(text)
        scan.tracks = sum(1 for t in release.get('tracks', []) if len(norm(t)) >= 4 and norm(t) in low)
        scan.print_credits = sum(bool(re.search(pattern, text, re.IGNORECASE)) for pattern in (
            r'\bpublish(?:ed|ing)\b', r'\bproduc(?:ed|tion)\b', r'\bmix(?:ed|ing)\b',
            r'\brecord(?:ed|ing)\b', r'\bmaster(?:ed|ing)\b'))
    if (dpi and not scan.compact_maxi and scan.tracks >= 2 and release.get('packaging') in MAXI_CANDIDATE_PACKAGING
            and 115 <= scan_short <= scan_long <= 155):
        from scan_loose_maxi import paper_seed

        source = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if source is not None:
            try:
                outline, _ = paper_seed(source)
                _, (width, height), _ = cv2.minAreaRect(outline)
                longer, shorter = sorted((width * 25.4 / dpi, height * 25.4 / dpi), reverse=True)
                if 115 <= shorter <= longer <= 128 and longer - shorter <= 3 and cv2.contourArea(outline) >= .96 * width * height:
                    scan.maxi_mm = (longer, shorter)
            except (ValueError, cv2.error):
                pass
    if (opened is None and scan.on_glass and scan.shape == 'small' and has_barcode(scan, release)
            and Scan('', scan_long, scan_short).shape == 'back_card'
            and tray_print_spans_frame(th, dpi * scale / 25.4)):
        # An interior photo or barcode can be the only region separated from the lid model.
        # The print extends across the card-sized frame, so it cannot fit inside that island.
        scan.w, scan.h = round(scan_long, 1), round(scan_short, 1)
        scan.on_glass = False
    scan.sticker = bool(scan.shape == 'small' and V.is_sticker(path, work))
    return scan


def main():
    url, scans = sys.argv[1], sys.argv[4:]
    release = release_facts(url)
    if scans and scans[0] == '--local-cover':
        import cv2
        release['cover'] = cv2.imread(scans[1], cv2.IMREAD_COLOR)
        if release['cover'] is None:
            raise ValueError('The local front cover photo could not be read.')
        scans = scans[2:]
    if scans and scans[0] in ('--maxi', '--cardsleeve', '--digipak', '--digisleeve'):
        release['packaging'] = scans[0][2:]
        scans = scans[1:]
    with tempfile.TemporaryDirectory() as work:
        measured = []
        for n, s in enumerate(scans):
            print(f'SLEEVE_STEP looking at scan {n + 1} of {len(scans)}', file=sys.stderr, flush=True)
            measured.append(measure(s, work, release))
        identify_duplicate_discs(measured)
        identify_repeat_exposures(measured, release, work)
    groups = classify(measured, release)
    print(json.dumps({'groups': [{'part': p, 'files': g, 'why': r} for p, g, r in groups],
                      'why': {g[0]: r for _, g, r in groups},
                      'measured': {m.path: [m.w, m.h, m.shape, sorted(m.codes), m.cover, m.tracks, m.cover_mm, m.on_glass, m.opened]
                                   for m in measured}},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
