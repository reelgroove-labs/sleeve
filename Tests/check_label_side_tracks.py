"""Side of a record scan (0.5.56): the tracks on a label are the tracks of that side according to Discogs. "SIDE TWO"
was underlined and read as "SIDP. ONF", so the label of side B landed with side A. Now (1) a side word that only
misses its last letters counts when the beginning is unambiguous; (2) with at least two titles of one side on the
label and none of another, it is that side."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Resources', 'Tools'))
import scan_vakken as V
V.SIDE_TRACKS.clear()
V.SIDE_TRACKS.update({'sidea': [V.norm_title(t) for t in ["If I Go", "Might As Well", "Make It Rain", "Modern World", "I Don't Wanna Hurt"]],
                      'sideb': [V.norm_title(t) for t in ["Good God", "The Difference", "Whatever You Say", "Ball And Chain", "Daze", "If You Were Mine"]]})
# lines read from the label of side B, with the errors text recognition made
b = ['ANOUK', "WHO'S YOUR MOMMA", "I GOOD GOD 2.'36", '2 THE DIFFERENCE 3:05', '3 WHATEVER YOU SAY 3..15', '5 DAZE 3..36']
a = ['SIDE ONF', 'IIFIGO424', '2 MIGHT AS WELL 3:09', '4 MODERN WORLD']
assert V.tracks_side(b) == 'sideb', V.tracks_side(b)
assert V.tracks_side(a) == 'sidea', V.tracks_side(a)
assert V.tracks_side(['ANOUK', '1 GOOD GOD']) is None                    # one title is not enough
assert V.tracks_side(b + ['4 MODERN WORLD']) is None                     # titles of two sides: no side
V.SIDE_TRACKS.clear()
assert V.tracks_side(b) is None                                          # without a Discogs tracklist no side
print('side of a record scan: the tracklist on the label shows the side (Discogs), also if SIDE cannot be read')
