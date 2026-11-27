"""Chord set of the chord lane: the diatonic triads, their diatonic seventh chords, and the triads borrowed from the
parallel mode, with the progression score between two chords and their voicing.

A ChordSlot is (degree 0..6, kind):
  triad     the diatonic triad on the degree (Key.degree_triad)                      code: the integer degree
  seventh   the same triad plus the diatonic seventh above its root                  code: "s<degree>"
            major key: Imaj7 ii7 iii7 IVmaj7 V7 vi7 (vii half-diminished only with allow_dim)
  borrowed  the triad on the same degree of the parallel mode (modal mixture)        code: "b<degree>"
            major key, from the parallel natural minor: bIII, iv, v, bVI, bVII (ii diminished only with allow_dim)
            the tonic is never borrowed (a minor tonic in a major key is a change of mode, not a colour)
A slot is defined relative to the key, so it follows the key through the neo-Riemannian modulations.

Progression score Q(a -> b), directed, in [0, 1.1]:
  base      theory.ROOT_MOTION[root interval] * (0.5 if the target triad is diminished)
            (common-practice root motion; see theory.py)
  adjustments when a seventh or borrowed chord is involved:
  +0.10     a dominant seventh (major triad + minor seventh) moving by descending fifth: the tritone resolves
  +0.03     per common tone beyond the first, when a seventh chord is involved (four-note chords share more
            tones; a held tone is the smoothest voice leading)
  0.70 min  a borrowed minor triad moving up a fifth to a major triad (iv -> I, the minor plagal cadence: the
            flat sixth degree falls a semitone to the fifth)
  x 0.90    entering a borrowed chord from a diatonic one (mixture is a marked colour)
  x 0.80    borrowed -> borrowed (two mixture chords in a row leave the key)
The score is directed: V -> I (1.0) and I -> V (0.6) differ, so the progression keeps its harmonic function.

Voicing (voice_slot): four sounding notes for every slot. Triad: theory.voice (bass + the three chord tones).
Seventh: bass = the chord tone chosen by the inversion, upper voices = the other three tones, so the chord is
complete and nothing is doubled. Finger closure selects one of three levels: open = root position, half = first
inversion (6/5), closed = second inversion (4/3). The third inversion (seventh in the bass) is not used, because it
must resolve down by step and the next chord is not known in advance. Registers are those of theory.voice: bass note
in [48, 60) (sounded an octave lower on the bass channel, C2-B2), upper voices in (bass, 72].
"""
from dataclasses import dataclass
import itertools

from .theory import MAJOR, MINOR, NAMES, ROOT_MOTION, TOP_LO, Key, triad_name, triad_pcs, voice

TRIAD, SEVENTH, BORROWED = "triad", "seventh", "borrowed"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"]


def _quality(root, third, fifth):
    q3, q5 = (third - root) % 12, (fifth - root) % 12
    return "maj" if (q3, q5) == (4, 7) else ("min" if (q3, q5) == (3, 7) else ("dim" if (q3, q5) == (3, 6) else "aug"))


@dataclass(frozen=True)
class ChordSlot:
    degree: int
    kind: str = TRIAD

    @property
    def code(self):
        return int(self.degree) if self.kind == TRIAD else f"{'s' if self.kind == SEVENTH else 'b'}{self.degree}"

    @classmethod
    def from_code(cls, code):
        """Integers 0..6 are triads; 's4', 'b5' are seventh and borrowed chords."""
        if isinstance(code, str) and code[:1] in ("s", "b"):
            return cls(int(code[1:]), SEVENTH if code[0] == "s" else BORROWED)
        return cls(int(code), TRIAD)

    def triad(self, key):
        """(root pc, quality) of the slot's triad in the key."""
        if self.kind != BORROWED:
            return key.degree_triad(self.degree)
        sc = tuple((key.tonic + x) % 12 for x in (MINOR if key.mode == "major" else MAJOR))   # parallel mode, natural
        d = self.degree
        return sc[d], _quality(sc[d], sc[(d + 2) % 7], sc[(d + 4) % 7])

    def pcs(self, key):
        """Pitch classes root, third, fifth (, seventh)."""
        root, q = self.triad(key)
        p = triad_pcs(root, q)
        if self.kind == SEVENTH:
            p = p + (key.scale[(self.degree + 6) % 7],)
        return p

    def seventh_interval(self, key):
        return (self.pcs(key)[3] - self.pcs(key)[0]) % 12 if self.kind == SEVENTH else None

    def is_dominant(self, key):
        return self.kind == SEVENTH and self.triad(key)[1] == "maj" and self.seventh_interval(key) == 10

    def name(self, key):
        root, q = self.triad(key)
        if self.kind != SEVENTH:
            return triad_name(root, q)
        iv = self.seventh_interval(key)
        suffix = {("maj", 11): "maj7", ("maj", 10): "7", ("min", 10): "m7", ("dim", 10): "m7b5", ("min", 11): "mMaj7",
                  ("dim", 9): "dim7"}.get((q, iv), "7")
        return NAMES[root] + suffix

    def roman(self, key):
        root, q = self.triad(key)
        r = ROMAN[self.degree]
        r = r if q == "maj" else (r.lower() + ("o" if q == "dim" else ""))
        if self.kind == BORROWED:
            dia = key.degree_triad(self.degree)[0]
            r = ("b" if (root - dia) % 12 == 11 else ("#" if (root - dia) % 12 == 1 else "")) + r
        if self.kind == SEVENTH:
            r += "7"
        return r


def slot_set(key=None, allow_dim=False):
    """Candidate slots in a fixed order (the order breaks ties, so it is part of the method): triads by degree,
    then sevenths by degree, then borrowed triads by degree. In a major key without diminished chords: 6 + 6 + 5."""
    key = key or Key(0, "major")
    ok = lambda s: allow_dim or s.triad(key)[1] not in ("dim", "aug")
    out = [s for s in (ChordSlot(d) for d in range(7)) if ok(s)]
    out += [s for s in (ChordSlot(d, SEVENTH) for d in range(7)) if ok(s)]
    out += [s for s in (ChordSlot(d, BORROWED) for d in range(1, 7))
            if ok(s) and s.triad(key) != key.degree_triad(s.degree)]
    return out


def slot_quality(key, a, b):
    """Q(a -> b); for two triads it equals theory.progression_quality(key, a.degree, b.degree)."""
    ra, qa = a.triad(key)
    rb, qb = b.triad(key)
    iv = (rb - ra) % 12
    q = ROOT_MOTION[iv] * (0.5 if qb == "dim" else 1.0)
    if a.kind == TRIAD and b.kind == TRIAD:
        return q
    if a.kind == BORROWED and b.kind != BORROWED and qa == "min" and qb == "maj" and iv == 7:
        q = max(q, 0.70)
    if b.kind == BORROWED:
        q *= 0.80 if a.kind == BORROWED else 0.90
    if a.is_dominant(key) and iv == 5:
        q += 0.10
    if SEVENTH in (a.kind, b.kind):
        q += 0.03 * max(0, len(set(a.pcs(key)) & set(b.pcs(key))) - 1)
    return float(min(max(q, 0.0), 1.1))


def voice_slot(pcs, inversion, prev=None, low=48, high=72, top=None, top_lo=TOP_LO):
    """MIDI notes [bass, upper, upper, upper] of a slot. Three tones: theory.voice.
    top = (tone, octave): letter-specific soprano as in theory.voice; for a seventh the soprano is one of the three
    upper tones (tone indexes them), the other two sit directly below it."""
    pcs = tuple(pcs)
    if len(pcs) == 3:
        return voice(pcs, inversion, prev, low, high, top=top, top_lo=top_lo)
    inv = int(inversion) % 3                              # root position, 6/5, 4/3 (see the module text)
    bass = low + ((pcs[inv] - low) % 12)
    rest = [p for i, p in enumerate(pcs) if i != inv]
    if top is not None:
        lo = top_lo + 12 * max(0, int(top[1]))
        sp = rest[int(top[0]) % 3]
        sop = lo + ((sp - lo) % 12)
        inner = []
        for p in rest:
            if p == sp:
                continue
            n = sop - ((sop - p) % 12 or 12)
            while n <= bass:
                n += 12
            inner.append(n)
        return [bass] + sorted(inner) + [sop]
    cands = []
    for p in rest:
        notes = [n for n in range(bass + 1, high + 1) if n % 12 == p]
        cands.append(notes or [bass + 12 + ((p - bass) % 12)])
    up = sorted(prev)[-3:] if prev and len(prev) >= 3 else None
    target = up if up is not None else [bass + 7, bass + 12, bass + 16]
    best, best_cost = sorted(c[0] for c in cands), None
    for combo in itertools.product(*cands):
        c = sorted(combo)
        cost = sum(abs(x - y) for x, y in zip(c, target)) + 0.2 * (c[-1] - c[0])
        if best_cost is None or cost < best_cost:
            best, best_cost = c, cost
    return [bass] + list(best)
