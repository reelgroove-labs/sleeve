#!/usr/bin/env python3
"""Release data from Discogs for the confirmation window in the app.

Fetches the release and summarises what Sleeve needs: artist, title, year, country, label, catalogue number, format
(cd/vinyl), number of discs, colour, packaging and the sides from the tracklist. The slots that belong to this
release follow from that.

Packaging (a Discogs fact, from the format description and the notes):
  jewel       Jewel Case (normal CD case)
  slimjewel   Slim Jewel Case
  superjewel  Super Jewel Box
  digipak     Digipak / Digipack / Digifile
  cardsleeve  Cardboard / Card / Paper Sleeve
  gatefold    Gatefold (fold-out sleeve, vinyl)
  sleeve      normal record sleeve (vinyl, does not fold out)
  unknown     not mentioned: the user chooses"""
import json, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import scan_name as N

PACKAGING = [  # (key, words Discogs uses for it), in order: specific first
    ('superjewel', ['super jewel']),
    ('slimjewel', ['slim jewel', 'slimline']),
    ('digipak', ['digipak', 'digipack', 'digifile', 'digisleeve']),
    ('cardsleeve', ['cardboard sleeve', 'card sleeve', 'paper sleeve', 'cardsleeve', 'card wallet', 'cardboard wallet']),
    ('jewel', ['jewel case', 'jewelcase', 'jewel box']),
    ('gatefold', ['gatefold']),
]
LABELS = {'jewel': 'Jewel case', 'slimjewel': 'Slim jewel case', 'superjewel': 'Super Jewel Box',
          'digipak': 'Digipak', 'cardsleeve': 'Cardboard sleeve', 'gatefold': 'Gatefold sleeve',
          'maxi': 'Maxi single', 'sleeve': 'Sleeve', 'unknown': 'Unknown'}

def release_id(url):
    m = re.search(r'/(release|master)/(\d+)', url or '')
    if not m:
        raise ValueError('This is not a Discogs release link.')
    if m[1] == 'master':
        return N.get(f'https://api.discogs.com/masters/{m[2]}')['main_release']
    return int(m[2])


def packaging_of(fmt_names, texts):
    if 'cd' in fmt_names or 'cdr' in fmt_names:
        from scan_cd import J_CARD, cd_packaging

        if any(J_CARD.search(text) for text in texts):
            packaging = cd_packaging(fmt_names, texts)
            return 'digipak' if packaging == 'digisleeve' else packaging
    blob = ' '.join(texts).lower()
    for key, words in PACKAGING:
        if any(w in blob for w in words):
            return key
    if 'vinyl' in fmt_names:
        return 'sleeve'
    return 'unknown'


def slots_for(fmt, qty, packaging, sides):
    """Slots that belong to this release (fact: format, number of discs, packaging, sides)."""
    if fmt == 'vinyl':
        out = ['front', 'back']
        if packaging == 'gatefold':
            out.append('inside')
        # fact: every record has two sides (also a side without tracks, such as an etched or picture disc)
        n = max(len(sides), 2 * qty)
        out += ['side' + c for c in 'abcdefghijkl'[:n]]
        return out
    if fmt == 'cd':
        discs = ['cd'] if qty <= 1 else [f'cd{i}' for i in range(1, qty + 1)]
        if packaging in ('jewel', 'superjewel', 'unknown'):
            return ['front', 'back', 'inlay'] + discs + ['insert']
        if packaging == 'slimjewel':
            return ['front', 'back'] + discs
        if packaging == 'maxi':
            return ['front', 'insert'] + discs
        return ['front', 'back', 'inside'] + discs   # cardboard sleeve, digipak
    return ['front', 'back']


SEE_THROUGH = r'transparent|translucent|clear|crystal|see[- ]?through'
OPAQUE = r'black|white|silver|gold|opaque|solid|metallic|picture disc'


def transparency(fmt, formats, notes):
    """Fact from Discogs: is the record transparent? 'yes', 'no' or 'unknown' (then Sleeve asks), with the text that
    was found. Format text ('Transparent Green', 'Clear') always counts; in the notes only a colour right before
    'vinyl' counts ('on transparent yellow vinyl'), so 'clear sound' and the like do not. Without colour text the
    vinyl is black."""
    if fmt != 'vinyl':
        return 'no', ''
    text = ' / '.join(N.vinyl_description(f.get('text')) for f in formats if (f.get('name') or '').lower() == 'vinyl').strip(' /')
    near = [m.group(0).strip() for m in re.finditer(r'(?:\b[\w\[\]-]+ ){1,4}vinyl\b', notes or '', re.I)]
    for source in [text] + near:
        hit = re.search(SEE_THROUGH, source, re.I)
        if hit:
            return 'yes', source
    for source in [text] + near:
        if re.search(OPAQUE, source, re.I):
            return 'no', source
    colours = [k for k in N.COLOURS if re.search(r'\b' + k + r'\b', text, re.I)]
    if not colours and not re.search(r'[a-z]', re.sub(r'\d+ ?(gram|gr|g)\b|180|audiophile|limited|numbered|edition|,', '', text, flags=re.I), re.I):
        return 'no', 'no colour on Discogs (black vinyl)'
    return 'unknown', text


def info(url):
    rid = release_id(url)
    r = N.get(f'https://api.discogs.com/releases/{rid}')
    formats = r.get('formats') or []
    names = {(f.get('name') or '').lower() for f in formats}
    fmt = 'cd' if names & {'cd', 'cdr'} else ('vinyl' if 'vinyl' in names else (sorted(names)[0] if names else ''))
    qty = sum(int(f.get('qty') or 1) for f in formats if (f.get('name') or '').lower() in ({'cd', 'cdr'} if fmt == 'cd' else {'vinyl'})) or 1
    texts = [d for f in formats for d in (f.get('descriptions') or [])] + [f.get('text') or '' for f in formats] + [r.get('notes') or '']
    packaging = packaging_of(names, texts)
    sides = sorted({(t.get('position') or ' ')[0].lower() for t in r.get('tracklist', []) if (t.get('position') or ' ')[0].isalpha()}) if fmt == 'vinyl' else []
    if fmt == 'vinyl':
        colour = N.vinyl_colour(next(f for f in formats if (f.get('name') or '').lower() == 'vinyl'))
    else:
        colour = ''
        try:
            name = N.release_name(f'https://www.discogs.com/release/{rid}', 'front')
            colour = next((k for k in N.COLOURS if f'_{k}_' in name + '_'), '')
        except Exception:
            pass
    see = transparency(fmt, formats, r.get('notes') or '')
    images = [im.get('uri150') or im.get('uri') for im in (r.get('images') or [])][:4]
    return {
        'id': rid, 'url': f'https://www.discogs.com/release/{rid}',
        'artist': ', '.join(a.get('name', '') for a in r.get('artists', [])),
        'title': r.get('title', ''), 'year': str(r.get('year') or ''), 'country': r.get('country') or '',
        'label': ', '.join(sorted({l.get('name', '') for l in r.get('labels', [])})),
        'catno': ', '.join(sorted({l.get('catno', '') for l in r.get('labels', []) if l.get('catno')})),
        'format': fmt, 'formatText': ', '.join(f'{f.get("qty", "1")} x {f.get("name", "")}' + (', ' + ', '.join(f.get('descriptions') or []) if f.get('descriptions') else '') + (f' ({f["text"]})' if f.get('text') else '') for f in formats),
        'qty': qty, 'colour': colour, 'transparent': see[0], 'transparentWhy': see[1][:80], 'packaging': packaging, 'packagingLabel': LABELS[packaging],
        'packagingFromDiscogs': packaging not in ('unknown', 'sleeve') or fmt == 'vinyl',
        'sides': [s.upper() for s in sides], 'slots': slots_for(fmt, qty, packaging, sides), 'images': images,
    }


if __name__ == '__main__':
    print(json.dumps(info(sys.argv[1]), ensure_ascii=False, indent=1))
