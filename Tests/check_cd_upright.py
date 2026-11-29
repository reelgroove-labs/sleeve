"""Stand van cd-onderdelen op feiten (cd-route): barcode/catalogusnummer als bekende tekst, leesbare woorden in
één stand, foto's van andere versies. (Na 0.5.62, 29 nov 2026)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Resources/Tools'))
import scan_cd_route as R

REL = {'artists': [{'name': 'Anouk'}], 'title': 'Graduated Fool', 'tracklist': [{'title': 'Too Long'}],
       'labels': [{'name': 'EMI', 'catno': '7243 5811702 8'}, {'name': 'Dino Music', 'catno': 'none'}],
       'identifiers': [{'type': 'Barcode', 'value': '7 24358 11702 8'}, {'type': 'Matrix / Runout', 'value': 'X 1'}]}
R.release_data = lambda url: REL

# test_codes_are_known_text: barcode en catalogusnummer van de release tellen als bekende tekst (niet 'none',
# niet de matrix); niet voor de schijf (rand-tekst draait los)
w = R.release_words('https://www.discogs.com/release/9911549')
assert '7 24358 11702 8' in w and '7243 5811702 8' in w and 'none' not in w and 'X 1' not in w, w
assert '7 24358 11702 8' not in R.release_words('https://www.discogs.com/release/9911549', disc=True)

# test_dictionary_words_one_rotation: echte woorden in precies één stand bepalen de stand
lines = {0: ['You', '&I', 'tn(DU]t'], 90: ['20'], 180: ['x] tn (D LO tL<', 'AOA'], 270: []}
assert R.word_orientation(lines) == 0
assert R.word_orientation({0: ['You'], 180: ['Hello']}) is None          # twee standen met woorden: geen feit
assert R.word_orientation({0: ['tn', 'LO'], 180: []}) is None            # geen echt woord: geen feit

# test_other_versions_orientation: geeft de release zelf geen duidelijke foto, dan de foto's van andere versies
import numpy as np, cv2
rng = np.random.default_rng(1)
art = cv2.resize((rng.random((60, 60, 3)) * 255).astype(np.uint8), (600, 600), interpolation=cv2.INTER_NEAREST)
cv2.putText(art, 'ANOUK', (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 12)
scan = cv2.rotate(art, cv2.ROTATE_90_COUNTERCLOCKWISE)                 # onze scan ligt een kwartslag gedraaid
assert R.orient_by_photos(scan, [art])[0] == 90
assert R.orient_by_photos(scan, [cv2.resize(art, (40, 40))]) is None   # te kleine foto: geen feit
calls = []
R.release_photos = lambda url: calls.append('release') or [cv2.resize(art, (40, 40))]
R.version_photos = lambda url: calls.append('versions') or [art]
got = R.discogs_orientation(scan, 'https://www.discogs.com/release/9911549')
assert got and got[0] == 90 and calls == ['release', 'versions'] and got[2] == 'other versions', (got, calls)

# test_cd_version_filter: een cd-versie herkennen aan major_formats (Discogs zet 'CD' niet in 'format'); geen bootleg
assert R.cd_version({'id': 7680168, 'format': 'Album, Copy Protected', 'major_formats': ['CD']})
assert not R.cd_version({'id': 35991697, 'format': 'Album, Unofficial Release', 'major_formats': ['CD']})
assert not R.cd_version({'id': 1, 'format': 'LP, Album', 'major_formats': ['Vinyl']})

print('Cd-stand: barcode/catalogusnummer als bekende tekst; echte woorden in één stand; foto’s van andere versies.')
