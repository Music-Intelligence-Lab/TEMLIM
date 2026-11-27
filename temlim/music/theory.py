"""Music theory for the chord lane: diatonic triads in a key, root-motion quality, inversions, voice leading and
neo-Riemannian (P, L, R) transformations on the Tonnetz.

Pitch classes are integers 0..11 (C = 0). A triad is (root pc, quality) with quality in {"maj", "min", "dim"}.

Root-motion quality Q (common-practice tendencies: the dominant progressions, descending fifth, descending third and
ascending second, score highest, their reverses lower):
    interval (semitones, root to root, mod 12):  5 (up 4th = down 5th) 1.00 | 9/8 (down 3rd) 0.75 |
    2 (up 2nd) 0.70 | 7 (up 5th) 0.60 | 3/4 (up 3rd) 0.45 | 10 (down 2nd) 0.40 | 6 (tritone) 0.25 | 0 0.20
Neo-Riemannian transformations (Cohn 1998): P (parallel: C -> c), L (leading-tone exchange: C -> e),
R (relative: C -> a). Each keeps two common tones, which is what makes them smooth modulations.
"""
import itertools

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUAL = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6)}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)          # natural minor; V is raised to major (harmonic-minor dominant)
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"]
ROOT_MOTION = {0: 0.20, 1: 0.40, 2: 0.70, 3: 0.45, 4: 0.45, 5: 1.00, 6: 0.25, 7: 0.60, 8: 0.75, 9: 0.75,
               10: 0.40, 11: 0.40}


def triad_pcs(root, quality):
    return tuple((root + x) % 12 for x in QUAL[quality])


def triad_name(root, quality):
    return NAMES[root] + ("" if quality == "maj" else ("m" if quality == "min" else "dim"))


class Key:
    def __init__(self, tonic=0, mode="major"):
        self.tonic, self.mode = int(tonic) % 12, mode

    @property
    def scale(self):
        return tuple((self.tonic + x) % 12 for x in (MAJOR if self.mode == "major" else MINOR))

    def degree_triad(self, d):
        """Diatonic triad on degree d (0..6) -> (root, quality)."""
        sc = self.scale
        root, third, fifth = sc[d], sc[(d + 2) % 7], sc[(d + 4) % 7]
        if self.mode == "minor" and d == 4:          # harmonic-minor dominant
            third = (root + 4) % 12
        q3, q5 = (third - root) % 12, (fifth - root) % 12
        quality = "maj" if (q3, q5) == (4, 7) else ("min" if (q3, q5) == (3, 7) else "dim")
        return root, quality

    def roman(self, d):
        root, q = self.degree_triad(d)
        r = ROMAN[d]
        return r if q == "maj" else (r.lower() + ("o" if q == "dim" else ""))

    def name(self):
        return NAMES[self.tonic] + (" major" if self.mode == "major" else " minor")

    def tonic_triad(self):
        return self.tonic, "maj" if self.mode == "major" else "min"

    @classmethod
    def from_triad(cls, root, quality):
        return cls(root, "major" if quality == "maj" else "minor")


def progression_quality(key, d_from, d_to):
    r1, _ = key.degree_triad(d_from)
    r2, q2 = key.degree_triad(d_to)
    q = ROOT_MOTION[(r2 - r1) % 12]
    return q * (0.5 if q2 == "dim" else 1.0)


# ---------------------------------------------------------------- neo-Riemannian
def nrt(op, root, quality):
    """P, L, R on a major/minor triad (root, quality) -> (root, quality)."""
    if quality not in ("maj", "min"):
        raise ValueError("neo-Riemannian transforms act on major/minor triads")
    if op == "P":
        return root, ("min" if quality == "maj" else "maj")
    if op == "R":
        return ((root + 9) % 12, "min") if quality == "maj" else ((root + 3) % 12, "maj")
    if op == "L":
        return ((root + 4) % 12, "min") if quality == "maj" else ((root + 8) % 12, "maj")
    raise ValueError(op)


def nrt_path(start, goal, max_len=6):
    """Shortest P/L/R word from triad start to goal (breadth-first)."""
    frontier = [(start, "")]
    seen = {start}
    while frontier:
        nxt = []
        for tri, word in frontier:
            if tri == goal:
                return word
            if len(word) >= max_len:
                continue
            for op in "PLR":
                t2 = nrt(op, *tri)
                if t2 not in seen:
                    seen.add(t2)
                    nxt.append((t2, word + op))
        frontier = nxt
    return None


def tonnetz_coords(root, quality):
    """(x, y) of a triad's centre on the Tonnetz (fifths horizontal, major thirds diagonal), for display."""
    # place pitch class p at x = 7*p mod 12 interpreted via fifths/thirds lattice: solve p = 7a + 4b (mod 12)
    for a, b in itertools.product(range(-6, 7), range(-3, 4)):
        if (7 * a + 4 * b) % 12 == root:
            x, y = a + 0.5 * b, b * 0.866
            return (x + 0.5, y + 0.29) if quality == "maj" else (x + 0.5, y - 0.29)
    return 0.0, 0.0


# ---------------------------------------------------------------- voicing
TOP_LO = 67        # soprano window [67, 79) (G4-F#5); octave slot 1 = [79, 91)


def voice(pcs, inversion, prev=None, low=48, high=72, top=None, top_lo=TOP_LO):
    """MIDI notes for a triad (pcs = root, third, fifth) in the given inversion (0 root, 1 first, 2 second):
    the bass is pcs[inversion] in [low, low+12).
    top None: the upper voices are the three chord tones placed to minimise total movement from the previous upper
    voices prev (smooth voice leading), within (bass, high].
    top = (tone, octave): letter-specific soprano. The top voice is chord tone pcs[tone] in
    [top_lo + 12 octave, top_lo + 12 octave + 12); the other two chord tones sit directly below it (close
    position), above the bass. Letters that share a chord thus differ in their top voice (engine.MusicEngine).
    A four-note chord is voiced by chords.voice_slot."""
    bass_pc = pcs[inversion % 3]
    bass = low + ((bass_pc - low) % 12)
    if top is not None:
        tone, octave = int(top[0]) % 3, max(0, int(top[1]))
        lo = top_lo + 12 * octave
        sop = lo + ((pcs[tone] - lo) % 12)
        inner = []
        for p in pcs:
            if p == pcs[tone]:
                continue
            n = sop - ((sop - p) % 12 or 12)                # highest instance of p below the soprano
            while n <= bass:
                n += 12
            inner.append(n)
        return [bass] + sorted(inner) + [sop]
    uppers = list(pcs)                                   # three upper voices = the three chord tones
    cands = []
    for p in uppers:
        notes = [n for n in range(bass + 1, high + 1) if n % 12 == p]
        cands.append(notes or [bass + 12 + ((p - bass) % 12)])
    best, best_cost = sorted(c[0] for c in cands), None
    # prev holds the sounding upper voices (3 notes; a full voicing [bass, u, u, u] is accepted too)
    up = sorted(prev)[-3:] if prev and len(prev) >= 3 else None
    target = up if up is not None else [bass + 7, bass + 12, bass + 16]
    for combo in itertools.product(*cands):
        if len(set(combo)) < len(combo):
            continue
        c = sorted(combo)
        cost = sum(abs(a - b) for a, b in zip(c, target)) + 0.2 * (c[-1] - c[0])
        if best_cost is None or cost < best_cost:
            best, best_cost = c, cost
    return [bass] + list(best)


def voice_leading_distance(a, b):
    """Total semitone movement between two voicings (matched in sorted order)."""
    if not a or not b:
        return 0
    return sum(abs(x - y) for x, y in zip(sorted(a), sorted(b)))
