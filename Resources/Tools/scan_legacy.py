"""Names that Sleeve wrote before 0.5.70. They are only read, never written, so older projects and folders keep working."""
import json, os

FILES = {'.sleeve-references.json': '.anouk-referenties.json', '.sleeve-decisions.json': '.sleeve-beslissingen.json',
         '.sleeve-glass.json': '.sleeve-glas.json', 'Studio-processing.json': 'Studio-verwerking.json'}
PARTS_FILE = 'Studio-onderdelen.json'
VALUES = {'GOED': 'GOOD', 'TWIJFEL': 'DOUBT', 'FOUT': 'FAILED', 'LEESBAAR': 'READABLE', 'feiten': 'facts'}
COLOUR_COPY = r'_(?:color|kleur)'          # end of the name of a colour copy


def find(path):
    """The file itself, or the file with the old name when only that one exists."""
    path = os.fspath(path)
    old = FILES.get(os.path.basename(path))
    if old and not os.path.exists(path):
        other = os.path.join(os.path.dirname(path), old)
        if os.path.exists(other):
            return other
    return path


def load(path):
    """The JSON of this file, with old verdicts and routes in today's words."""
    with open(find(path)) as f:
        data = json.load(f)
    for row in [data] + list(data.get('results') or []) if isinstance(data, dict) else []:
        for key in ('verdict', 'route'):
            if isinstance(row, dict) and row.get(key) in VALUES:
                row[key] = VALUES[row[key]]
    return data
