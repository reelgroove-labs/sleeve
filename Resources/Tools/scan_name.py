#!/usr/bin/env python3
"""File name in the collection scheme, from a Discogs link.

python3 scan_name.py <discogs-link> <side> [variant]
  -> for example 2016_graduated_fool_vinyl_musiconvinyl_silver_sidea
variant (optional, before the side): for example remixes, radio, v2, when two releases would get the same name

Scheme: year_title_format_label_country[_variant]_side
- year = year of this release, country in full (usa is allowed); vinyl gets no country
- variant = colour of the vinyl (from the format description), or promo"""
import json, re, sys, unicodedata, urllib.request

UA = 'Sleeve/0.3.1'
COUNTRIES = {'US': 'usa', 'USA': 'usa', 'UK': 'uk', 'Europe': 'europe', 'Netherlands': 'netherlands',
          'Germany': 'germany', 'Belgium': 'belgium', 'France': 'france', 'Japan': 'japan'}
COLOURS = ['black', 'white', 'red', 'orange', 'yellow', 'gold', 'silver', 'green', 'blue', 'pink', 'purple',
           'magenta', 'clear', 'transparent', 'grey', 'gray', 'brown', 'turquoise', 'cream', 'marbled', 'splatter']


DEFAULT_TEMPLATE = 'year_title_format_label_country_variant_part'
TOKENS = ('year', 'title', 'format', 'label', 'country', 'colour', 'variant', 'catno', 'date', 'artist', 'part')


def template():
    """The name template from Settings (SLEEVE_NAME_TEMPLATE). Unknown parts do not count; without 'part' the part is
    added at the end (otherwise front and back get the same name)."""
    import os
    t = [x for x in (os.environ.get('SLEEVE_NAME_TEMPLATE') or DEFAULT_TEMPLATE).strip().lower().replace(' ', '_').split('_') if x in TOKENS]
    if not t:
        return DEFAULT_TEMPLATE
    if 'part' not in t:
        t.append('part')
    return '_'.join(t)


def slug(t):
    t = t or ''                                       # Discogs sometimes returns null (for example no country)
    t = unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode().lower()
    t = re.sub(r"['’]", '', t)
    return re.sub(r'[^a-z0-9]+', '_', t).strip('_')


def get(url):
    return json.loads(fetch(url))


def fetch(url):
    """Fetches through scan_net: once per address, remembered, retried on 'too many requests'."""
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scan_net
    return scan_net.fetch(url)


_PRINT_COLOUR = re.compile(
    r'\b(?:' + '|'.join(map(re.escape, COLOURS)) +
    r')[\s-]+(?:foil[\s-]+)?(?:text|lettering|typography|typeface|printing|print|ink|letters)\b',
    re.I)


def vinyl_description(text):
    """Exclude ink colours from the medium description, preserving Discogs display text."""
    return _PRINT_COLOUR.sub('', text or '').strip(' ,/;')


def vinyl_colour(fm):
    fields = [*(fm.get('descriptions') or []), fm.get('text')]
    words = {token for field in fields for token in
             re.split(r'[\s,/;]+', vinyl_description(field).lower())}
    return next((k for k in COLOURS if k in words), 'black')


def release_name(url, part, extra='', year=''):
    m = re.search(r'/release/(\d+)', url)
    if not m:
        mm = re.search(r'/master/(\d+)', url)
        if not mm:
            sys.exit('no Discogs release in the link')
        rid = get(f'https://api.discogs.com/masters/{mm.group(1)}')['main_release']
    else:
        rid = m.group(1)
    r = get(f'https://api.discogs.com/releases/{rid}')
    formats = {(item.get('name') or '').lower() for item in r.get('formats',[])}
    if part.startswith('cd') and 'vinyl' in formats and not formats.intersection({'cd','cdr'}):
        raise ValueError('This Discogs link is for vinyl, but the scan is a CD. Use the link of the CD release.')
    if part.startswith('side') and formats.intersection({'cd','cdr'}) and 'vinyl' not in formats:
        raise ValueError('This Discogs link is for a CD, but the scan is vinyl. Use the link of the vinyl release.')
    release_year = str(year).strip() if str(year or '').strip().isdigit() else str(r.get('year') or (r.get('released') or '0000')[:4])   # the user can correct the year
    title = slug(r.get('title'))
    fm = (r.get('formats') or [{}])[0]
    fname = (fm.get('name') or '').lower()
    desc = [(d or '').lower() for d in (fm.get('descriptions') or [])] + [w.lower() for w in re.split(r'[\s,/]+', fm.get('text') or '')]
    if fname == 'vinyl':
        fmt = 'vinyl'
    elif fname in ('cd', 'cdr'):
        fmt = 'cdsingle' if 'single' in desc else ('maxicd' if 'maxi-single' in desc else 'cd')
    else:
        fmt = slug(fname) or 'unknown'
    labels = [slug((l.get('name') or '').split('(')[0]).replace('_', '') for l in (r.get('labels') or [])]
    preferred = ['musiconvinyl', 'goldilox', 'dino', 'emi', 'bmg', 'sony', 'columbia']   # labels from the scheme
    label = next((v for v in preferred if any(v in l for l in labels)), labels[0] if labels else '')
    if label.startswith('universal') and release_year.isdigit() and int(release_year) >= 2009 and any((a.get('name') or '').split('(')[0].strip().casefold()=='anouk' for a in r.get('artists',[])):
        label = 'goldilox'                              # Anouk on Universal = own label Goldilox
    country = '' if fmt == 'vinyl' else (COUNTRIES.get(r.get('country') or '', slug(r.get('country'))) or 'netherlands')   # empty = netherlands
    colour = next((k for k in COLOURS if k in desc), '')
    if fmt == 'vinyl':
        colour = vinyl_colour(fm)
    promo = 'promo' in desc
    if promo and fmt in ('cd', 'cdsingle', 'maxicd', 'cdr'):
        fmt, promo = 'promocd', False               # as in the existing names
    variant = '_'.join(x for x in [colour, 'promo' if promo else ''] if x)
    # Sleeve 0.5.60: own name template (Settings, SLEEVE_NAME_TEMPLATE), parts joined with _. The default is the
    # collection scheme below; empty parts are left out.
    values = {'year': release_year, 'title': title, 'format': fmt, 'label': label, 'country': country, 'colour': colour,
               'variant': '_'.join(x for x in [variant, slug(extra)] if x), 'catno': slug((r.get('labels') or [{}])[0].get('catno')),
               'date': (r.get('released') or '').replace('-', '') if re.fullmatch(r'\d{4}-\d{2}-\d{2}', r.get('released') or '') else '',
               'artist': slug(' '.join(a.get('name', '') for a in r.get('artists', [])[:1]).split('(')[0]), 'part': part}
    chosen = template()
    if chosen != DEFAULT_TEMPLATE:
        return '_'.join(values[t] for t in chosen.split('_') if values.get(t))
    fields = [release_year, title, fmt, label, country, variant, slug(extra), part]
    return '_'.join(x for x in fields if x)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    print(release_name(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ''))
