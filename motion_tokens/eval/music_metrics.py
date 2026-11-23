"""Objective music metrics of one run (chord log + MIDI actions), against the choreography where needed.

Mapping consistency   the same sequence should sound the same progression. Chord symbol = (chord slot, inversion),
                      relative to the key, so a modulated repeat counts as the same progression.
                      chord_ler / chord_nn: letter-error-rate and 1-NN retrieval on chord-symbol strings
                      chord_root_ler / chord_root_nn: the same on root strings (12 symbols)
Harmonic syntax       root_motion: mean common-practice root-motion score (theory.ROOT_MOTION) of consecutive chords
                      of different letters inside occurrences, against the same letters under 1000 random
                      letter -> root maps
Voice leading         semitones moved per chord change (sum over voices), common tones per change
Harmonic rhythm       chord changes per minute, share of strokes that change / hold the chord / sound a passing tone
Tonal material        degrees and inversions used, entropy of the degree distribution, keys visited
Structure -> music    with measured rests (spaced sections): share of rests after which the tonic sounds (cadence),
                      cadences that fall inside an occurrence; share of section breaks that modulate
Controls              per controller: messages per second, 5th-95th percentile range, share at 0 / 127
"""
import numpy as np

from ..music.theory import NAMES, ROOT_MOTION, Key
from .metrics import distance_matrix, letter_error_rate, nn_accuracy

CHANGING = ("letter", "cadence", "modulation")


def _key(name):
    tonic, mode = name.split(" ")
    return Key(NAMES.index(tonic), mode)


def _entropy(counts):
    p = np.asarray(counts, float)
    p = p[p > 0] / p.sum() if p.sum() > 0 else p
    return float(-(p * np.log2(p)).sum()) if len(p) else float("nan")


def music_metrics(run, occurrences=None, structure=None, seed=11, shuffles=500, null_draws=1000, pad=0.15):
    chords, acts, times = run["chords"], run["actions"], run["times"]
    ev = [c for c in chords if c["kind"] == "letter"]
    out = dict(events={k: sum(c["kind"] == k for c in chords) for k in sorted({c["kind"] for c in chords})})
    n_lab = int((run["raw"] >= 0).sum())
    dur_min = max(run["duration"], 1.0) / 60
    out.update(chord_changes=len(ev), chord_changes_per_min=len(ev) / dur_min,
               chord_slots_used=len({str(c.get("slot", c["degree"])) for c in ev}),
               rich_chord_share=float(np.mean([isinstance(c.get("slot"), str) for c in ev])) if ev else 0.0,
               stroke_outcome=dict(change=len(ev) / max(n_lab, 1),
                                   hold=out["events"].get("hold", 0) / max(n_lab, 1),
                                   passing=out["events"].get("passing", 0) / max(n_lab, 1)),
               modulations=out["events"].get("modulation", 0), cadences=out["events"].get("cadence", 0),
               keys_visited=len({c["key"] for c in chords}) if chords else 0)
    if not ev:
        return out
    deg = np.array([c["degree"] for c in ev])
    inv = np.array([c["inversion"] for c in ev])
    out.update(degrees_used=sorted(set(deg.tolist())), degree_entropy_bits=_entropy(np.bincount(deg, minlength=7)),
               inversion_share=(np.bincount(inv, minlength=3) / len(inv)).tolist(),
               velocity_p5_p95=[float(np.percentile([a[4] for a in acts if a[1] == "on"], q)) for q in (5, 95)]
               if any(a[1] == "on" for a in acts) else None)
    vl = [sum(abs(x - y) for x, y in zip(sorted(a["notes"]), sorted(b["notes"]))) for a, b in zip(ev[:-1], ev[1:])]
    ct = [len({n % 12 for n in a["notes"]} & {n % 12 for n in b["notes"]}) for a, b in zip(ev[:-1], ev[1:])]
    out.update(voice_leading_semitones=float(np.mean(vl)) if vl else None, common_tones=float(np.mean(ct)) if ct else None)
    # controls
    span = max(run["duration"], 1.0)
    cc = {}
    for num, name in ((11, "cc11_expression"), (74, "cc74_brightness"), (16, "cc16_instrument")):
        v = np.array([a[4] for a in acts if a[1] == "cc" and a[3] == num], float)
        cc[name] = dict(n=int(len(v)), per_s=len(v) / span,
                        p5=float(np.percentile(v, 5)) if len(v) else None, p95=float(np.percentile(v, 95)) if len(v) else None,
                        extreme_share=float(np.mean((v == 0) | (v == 127))) if len(v) else None)
    out["controls"] = cc
    out["accents"] = int(sum(1 for a in acts if a[1] == "on" and a[2] == 3))
    out["accents_per_stroke"] = out["accents"] / max(len(times), 1)
    if not occurrences:
        return out
    # ------------------------------------------------------------------ against the choreography
    t_ev = np.array([c["t"] for c in ev])
    sym = [f"{c.get('slot', c['degree'])}{c['inversion']}" for c in ev]
    voc = {x: i for i, x in enumerate(sorted(set(sym)))}
    strings = [[voc[sym[i]] for i in np.flatnonzero((t_ev >= o.start) & (t_ev < o.end + pad))] for o in occurrences]
    types = [o.type for o in occurrences]
    keep = [i for i, s in enumerate(strings) if len(s)]
    if len(keep) >= 4:
        st_, ty_ = [strings[i] for i in keep], [types[i] for i in keep]
        mixed = np.array([occurrences[i].phase == "mixed" for i in keep])
        D = distance_matrix(st_)
        try:
            a, p, null = nn_accuracy(D, ty_, mixed if mixed.any() else np.ones(len(ty_), bool), shuffles=shuffles, seed=seed)
            out.update(chord_nn=a, chord_nn_p=p, chord_nn_chance=null)
        except ValueError:
            pass
        out["chord_ler"] = letter_error_rate(st_, ty_)[0]
        out["chord_symbols"] = len(voc)
        # the same on chord roots only (interval above the tonic)
        rsym = [(c["root"] - _key(c["key"]).tonic) % 12 if "root" in c else (_key(c["key"]).degree_triad(c["degree"])[0]
                                                                              - _key(c["key"]).tonic) % 12 for c in ev]
        rstr = [[rsym[i] for i in np.flatnonzero((t_ev >= occurrences[k].start) & (t_ev < occurrences[k].end + pad))] for k in keep]
        try:
            a, p, null = nn_accuracy(distance_matrix(rstr), ty_, mixed if mixed.any() else np.ones(len(ty_), bool),
                                     shuffles=shuffles, seed=seed)
            out.update(chord_root_nn=a, chord_root_nn_p=p)
        except ValueError:
            pass
        out["chord_root_ler"] = letter_error_rate(rstr, ty_)[0]
    in_occ = np.zeros(len(ev), bool)
    for o in occurrences:
        in_occ |= (t_ev >= o.start) & (t_ev < o.end + pad)
    letters = [c["letter"] for c in ev]
    roots = [c["root"] if "root" in c else _key(c["key"]).degree_triad(c["degree"])[0] for c in ev]
    pairs = [(i, i + 1) for i in range(len(ev) - 1) if in_occ[i] and in_occ[i + 1] and ev[i]["key"] == ev[i + 1]["key"]
             and letters[i] != letters[i + 1]]
    if pairs:
        obs = float(np.mean([ROOT_MOTION[(roots[j] - roots[i]) % 12] for i, j in pairs]))
        k0 = Key(0, "major")                                          # root relative to the tonic (key-independent)
        root_of = {l: ((c["root"] - _key(c["key"]).tonic) % 12 if "root" in c else k0.degree_triad(c["degree"])[0])
                   for l, c in zip(letters, ev)}
        uniq = sorted(root_of)
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(null_draws):
            perm = dict(zip(uniq, rng.permutation([root_of[u] for u in uniq])))
            r = [perm[l] for l in letters]
            null.append(np.mean([ROOT_MOTION[(r[j] - r[i]) % 12] for i, j in pairs]))
        null = np.array(null)
        out.update(root_motion=obs, root_motion_null=float(null.mean()), root_motion_null_sd=float(null.std()),
                   root_motion_p=float((1 + np.sum(null >= obs)) / (1 + len(null))), root_motion_pairs=len(pairs))
    # ------------------------------------------------------------------ structure -> music (measured rests)
    meas = [o for o in occurrences if getattr(o, "measured", False)]
    if structure is not None and len(meas) >= 2:
        raw_secs = structure["raw"]["sections"]
        act = {}
        k = 0
        for sec in raw_secs:
            for o in sec["occurrences"]:
                if "active_start_s" in o:
                    act[k] = (o["active_start_s"], o["active_end_s"])
                k += 1
        changing = [(c["t"], c["degree"], c["kind"]) for c in chords if c["kind"] in CHANGING]
        tc = np.array([c[0] for c in changing])

        def sounding_degree(tau):
            i = int(np.searchsorted(tc, tau, side="right")) - 1
            return changing[i][1] if i >= 0 else None

        rests_, resolved, false_cad = 0, 0, 0
        allo = structure["occurrences"]
        for a, b in zip(allo[:-1], allo[1:]):
            if a.index in act and b.index in act and a.section == b.section:
                rests_ += 1
                resolved += sounding_degree(act[b.index][0] - 1e-3) == 0
        cad_t = np.array([c["t"] for c in chords if c["kind"] == "cadence"])
        for i, (a0, a1) in act.items():
            false_cad += int(np.sum((cad_t > a0 + 0.05) & (cad_t < a1 - 0.05)))
        out.update(rests_between_words=rests_, rest_resolved_share=resolved / max(rests_, 1),
                   cadences_inside_words=false_cad, cadences_inside_words_per_word=false_cad / max(len(act), 1))
        mod_t = np.array([c["t"] for c in chords if c["kind"] == "modulation"])
        breaks = [(sa[1], sb[0]) for sa, sb in zip(structure["sections"][:-1], structure["sections"][1:])]
        hit = sum(bool(np.any((mod_t >= a) & (mod_t <= b + 0.5))) for a, b in breaks)
        out.update(section_breaks=len(breaks), break_modulated_share=hit / max(len(breaks), 1),
                   modulations_outside_breaks=int(len(mod_t) - sum(int(np.sum((mod_t >= a) & (mod_t <= b + 0.5)))
                                                                    for a, b in breaks)))
    return out
