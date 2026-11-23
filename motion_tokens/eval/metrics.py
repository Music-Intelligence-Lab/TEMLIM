"""Letter evaluation against the choreography ground truth (sequences A/B/C with declared sub-movement counts).

Each occurrence of a sequence type is the same choreography, so an ideal tokenizer emits the same letter string for
every occurrence of a type. Metrics (all on letter strings of the strokes whose midpoint lies in an occurrence):
  LER      letter error rate: edit distance to the leave-one-out medoid string of the same type, divided by the
           medoid length (the analogue of a character error rate; 0 = every occurrence spelled identically)
  NED      normalized edit distance d(a,b) = lev(a,b) / max(|a|,|b|); within-type vs between-type means
  1-NN     each scoped occurrence takes the type of its nearest other occurrence (adjacent occurrences excluded so
           boundary leakage cannot match a neighbour); permutation p-value by shuffling types
  hist1NN  the same 1-NN on the cosine distance of letter histograms (order-free)
  count    letters per occurrence / declared sub-movements
  tokens   strokes of count-matched occurrences carry a position label (type, index of the sub-movement); letters
           are scored against it as a clustering: NMI, adjusted MI, adjusted Rand index, homogeneity, completeness,
           V-measure and majority purity (Rosenberg & Hirschberg 2007; Vinh et al. 2010)
  online   causal 1-NN: each occurrence is compared only with earlier occurrences (what a listener could know)
  cross    1-NN against the occurrences of OTHER recordings (trained, fixed letters only: ids are shared)
A low LER alone can come from a collapsed alphabet, so it is always reported with K, the largest letter share and
the between/within distance ratio.
"""
import numpy as np


def levenshtein(a, b):
    a, b = list(a), list(b)
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return int(prev[-1])


def ned(a, b):
    m = max(len(a), len(b))
    return 0.0 if m == 0 else levenshtein(a, b) / m


def occurrence_strings(stroke_times, labels, occurrences, min_conf=None, conf=None):
    """Letter string per occurrence (strokes ordered by time, midpoint inside the occurrence)."""
    mids = np.asarray(stroke_times).mean(axis=1) if len(stroke_times) else np.zeros(0)
    out = []
    for o in occurrences:
        sel = np.flatnonzero((mids >= o.start) & (mids < o.end))
        if min_conf is not None and conf is not None:
            sel = sel[np.asarray(conf)[sel] >= min_conf]
        out.append([int(labels[i]) for i in sel])
    return out


def distance_matrix(strings):
    n = len(strings)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = ned(strings[i], strings[j])
    return D


def hist_distance_matrix(strings, k=None):
    k = k or (max((max(s) for s in strings if s), default=0) + 1)
    H = np.zeros((len(strings), max(k, 1)))
    for i, s in enumerate(strings):
        for x in s:
            if x >= 0:
                H[i, x] += 1
    nrm = np.linalg.norm(H, axis=1, keepdims=True)
    Hn = np.divide(H, nrm, out=np.zeros_like(H), where=nrm > 0)
    return 1 - Hn @ Hn.T


def nn_accuracy(D, types, scope, exclude_adjacent=True, shuffles=1000, seed=0):
    types = np.asarray(types)
    n = len(types)
    scope = np.flatnonzero(scope)
    for i in scope:
        candidates = [j for j in range(n) if j != i and (not exclude_adjacent or abs(j-i) > 1)
                      and np.isfinite(D[i, j])]
        if not candidates:
            raise ValueError(f'Occurrence {i} has no eligible neighbour; accuracy is undefined')

    def acc(tt):
        hits = 0
        for i in scope:
            d = D[i].copy()
            d[i] = np.inf
            if exclude_adjacent:
                for j in (i - 1, i + 1):
                    if 0 <= j < n:
                        d[j] = np.inf
            hits += tt[int(np.argmin(d))] == tt[i]
        return hits / max(len(scope), 1)

    a = acc(types)
    rng = np.random.default_rng(seed)
    null = np.array([acc(rng.permutation(types)) for _ in range(shuffles)])
    p = (1 + np.sum(null >= a)) / (1 + shuffles)
    return float(a), float(p), float(null.mean())


def boundary_scores(predicted, reference, tolerance=1):
    """One-to-one temporal matching; several detections near one boundary count as false positives."""
    pr, gt = sorted(set(predicted)), sorted(set(reference))
    i = j = tp = 0
    while i < len(pr) and j < len(gt):
        if pr[i] < gt[j] - tolerance:
            i += 1
        elif gt[j] < pr[i] - tolerance:
            j += 1
        else:
            tp += 1
            i += 1
            j += 1
    p, r = tp / max(len(pr), 1), tp / max(len(gt), 1)
    return dict(boundary_p=p, boundary_r=r, boundary_f1=2*p*r/max(p+r, 1e-12),
                boundary_tp=tp, boundary_fp=len(pr)-tp, boundary_fn=len(gt)-tp)


def letter_error_rate(strings, types):
    """Per occurrence: lev(s, LOO medoid of same type) / |medoid|. Returns (mean LER, per-occurrence list)."""
    types = np.asarray(types)
    D = distance_matrix(strings)
    per = np.full(len(strings), np.nan)
    for i in range(len(strings)):
        same = [j for j in np.flatnonzero(types == types[i]) if j != i and len(strings[j])]
        if not same:
            continue
        sub = D[np.ix_(same, same)]
        med = same[int(np.argmin(sub.sum(axis=1)))]
        ref = strings[med]
        per[i] = levenshtein(strings[i], ref) / max(len(ref), 1)
    return float(np.nanmean(per)), per


def within_between(D, types):
    types = np.asarray(types)
    same = types[:, None] == types[None, :]
    off = ~np.eye(len(types), dtype=bool)
    w = D[same & off]
    b = D[~same]
    return float(w.mean()) if len(w) else np.nan, float(b.mean()) if len(b) else np.nan


def position_scores(stroke_times, labels, occurrences):
    """Letters vs choreography position (type, stroke index) on occurrences whose letter count equals the declared
    sub-movement count (stroke-aligned ground truth). Returns (NMI, mean majority purity, n strokes used)."""
    from sklearn.metrics import normalized_mutual_info_score
    mids = np.asarray(stroke_times).mean(axis=1)
    pos, lab = [], []
    for o in occurrences:
        sel = np.flatnonzero((mids >= o.start) & (mids < o.end))
        if len(sel) != int(o.submovements):
            continue
        for k, i in enumerate(sel):
            pos.append(f"{o.type}{k}")
            lab.append(int(labels[i]))
    if len(pos) < 10:
        return np.nan, np.nan, len(pos)
    pos, lab = np.array(pos), np.array(lab)
    pur = [np.bincount(lab[pos == p_] - lab.min()).max() / np.sum(pos == p_) for p_ in np.unique(pos)]
    return float(normalized_mutual_info_score(pos, lab)), float(np.mean(pur)), len(pos)


def position_labels(stroke_times, occurrences):
    """(stroke indices, position labels 'A3', share of occurrences whose stroke count equals the declared count)."""
    mids = np.asarray(stroke_times).mean(axis=1) if len(stroke_times) else np.zeros(0)
    idx, pos, ok = [], [], 0
    for o in occurrences:
        sel = np.flatnonzero((mids >= o.start) & (mids < o.end))
        if len(sel) != int(o.submovements):
            continue
        ok += 1
        idx.extend(sel.tolist())
        pos.extend(f"{o.type}{k}" for k in range(len(sel)))
    return np.array(idx, int), np.array(pos), ok / max(len(occurrences), 1)


def token_scores(stroke_times, labels, occurrences):
    """Letters as a clustering of choreography positions (count-matched occurrences only)."""
    from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, homogeneity_completeness_v_measure,
                                 normalized_mutual_info_score)
    idx, pos, cov = position_labels(stroke_times, occurrences)
    out = dict(position_strokes=int(len(idx)), position_coverage=float(cov))
    if len(idx) < 10:
        return out
    lab = np.asarray(labels)[idx]
    h, c, v = homogeneity_completeness_v_measure(pos, lab)
    pur = np.mean([np.unique(lab[pos == q], return_counts=True)[1].max() / np.sum(pos == q) for q in np.unique(pos)])
    out.update(position_nmi=float(normalized_mutual_info_score(pos, lab)),
               position_ami=float(adjusted_mutual_info_score(pos, lab)), position_ari=float(adjusted_rand_score(pos, lab)),
               position_homogeneity=float(h), position_completeness=float(c), position_v=float(v),
               position_purity=float(pur), positions=int(len(np.unique(pos))))
    return out


def online_nn(D, types, exclude_adjacent=True):
    """Causal recognition: occurrence i takes the type of its nearest EARLIER occurrence. Returns a list with one
    dict(correct, seen) per occurrence that has an eligible earlier occurrence (None otherwise)."""
    out = []
    for i in range(len(types)):
        prev = list(range(0, i - 1 if exclude_adjacent else i))
        prev = [j for j in prev if np.isfinite(D[i, j])]
        if not prev:
            out.append(None)
            continue
        j = prev[int(np.argmin(D[i, prev]))]
        out.append(dict(correct=int(types[j] == types[i]), seen=int(types[i] in {types[q] for q in prev})))
    return out


def cross_nn(strings, types, ref_strings, ref_types, shuffles=1000, seed=0):
    """1-NN of each occurrence among the occurrences of other recordings (same letter ids). Returns
    (accuracy, permutation p, chance)."""
    ref = [(s, t) for s, t in zip(ref_strings, ref_types) if len(s)]
    q = [(s, t) for s, t in zip(strings, types) if len(s)]
    if not ref or not q:
        return float("nan"), float("nan"), float("nan")
    D = np.array([[ned(a, b) for b, _ in ref] for a, _ in q])
    near = D.argmin(axis=1)
    rt, qt = np.array([t for _, t in ref]), np.array([t for _, t in q])
    acc = float(np.mean(rt[near] == qt))
    rng = np.random.default_rng(seed)
    null = np.array([np.mean(rng.permutation(rt)[near] == qt) for _ in range(shuffles)])
    return acc, float((1 + np.sum(null >= acc)) / (1 + shuffles)), float(null.mean())


def reliability(conf, correct, bins=10):
    """Reliability of a confidence against a binary correctness: expected calibration error and the bin table."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    ok = np.isfinite(conf)
    conf, correct = conf[ok], correct[ok]
    if not len(conf):
        return dict(ece=float("nan"), bins=[])
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()), conf=float(conf[m].mean()),
                             acc=float(correct[m].mean())))
            ece += abs(correct[m].mean() - conf[m].mean()) * m.mean()
    return dict(ece=float(ece), bins=rows, n=int(len(conf)))


def position_correct(stroke_times, labels, occurrences):
    """(stroke indices, correct flags): a stroke is 'correct' when its letter is the majority letter of its
    choreography position over the count-matched occurrences. A consistency proxy, not a semantic label."""
    idx, pos, _ = position_labels(stroke_times, occurrences)
    lab = np.asarray(labels)[idx] if len(idx) else np.zeros(0, int)
    correct = np.zeros(len(idx), bool)
    for q in np.unique(pos):
        m = pos == q
        vals, cnt = np.unique(lab[m], return_counts=True)
        correct[m] = lab[m] == vals[np.argmax(cnt)]
    return idx, correct


def boot_ci(values, n=10000, seed=20261116, q=(2.5, 97.5)):
    """Percentile bootstrap interval of the mean (descriptive; resamples the given units)."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.percentile(m, q[0])), float(np.percentile(m, q[1]))


def evaluate(stroke_times, labels, occurrences, conf=None, shuffles=1000, seed=0):
    """All letter metrics for one recording. occurrences: list of Occurrence (structure.load_structure)."""
    strings = occurrence_strings(stroke_times, labels, occurrences)
    types = [o.type for o in occurrences]
    mixed = np.array([o.phase == "mixed" for o in occurrences])
    if not mixed.any():
        mixed = np.ones(len(types), bool)
    D = distance_matrix(strings)
    H = hist_distance_matrix(strings)
    a_mix, p_mix, null_mix = nn_accuracy(D, types, mixed, shuffles=shuffles, seed=seed)
    a_all, p_all, _ = nn_accuracy(D, types, np.ones(len(types), bool), shuffles=shuffles, seed=seed)
    h_mix, hp_mix, _ = nn_accuracy(H, types, mixed, shuffles=shuffles, seed=seed)
    h_all, hp_all, _ = nn_accuracy(H, types, np.ones(len(types), bool), shuffles=shuffles, seed=seed)
    ler, per = letter_error_rate(strings, types)
    w, b = within_between(D, types)
    counts = np.array([len(s) / o.submovements for s, o in zip(strings, occurrences)])
    lab = np.asarray(labels)
    k = len(set(lab[lab >= 0].tolist()))
    share = (np.bincount(lab[lab >= 0]).max() / max((lab >= 0).sum(), 1)) if (lab >= 0).any() else np.nan
    out = dict(nn_mixed=a_mix, nn_mixed_p=p_mix, nn_mixed_null=null_mix, nn_all=a_all, nn_all_p=p_all,
               hist_nn_mixed=h_mix, hist_nn_mixed_p=hp_mix, hist_nn_all=h_all, hist_nn_all_p=hp_all,
               ler=ler, ned_within=w, ned_between=b, ned_ratio=(b / w) if w else np.nan,
               count_ratio=float(np.mean(counts)), count_abs_err=float(np.mean(np.abs(counts - 1))),
               k=k, max_share=float(share), n_occ=len(strings),
               unlabelled_share=float(np.mean(lab < 0)) if len(lab) else np.nan)
    if conf is not None and len(conf):
        out["mean_conf"] = float(np.nanmean(conf))
    nmi, pur, npos = position_scores(stroke_times, labels, occurrences)
    out.update(position_nmi=nmi, position_purity=pur, position_strokes=npos)
    out.update(token_scores(stroke_times, labels, occurrences))
    on = [h for h in online_nn(D, types) if h is not None and h["seen"]]
    out.update(online_nn=float(np.mean([h["correct"] for h in on])) if on else float("nan"), online_n=len(on),
               nn_chance=float(null_mix), n_mixed=int(mixed.sum()),
               mean_len=float(np.mean([len(x) for x in strings])) if strings else float("nan"))
    out["per_occurrence_ler"] = per.tolist()
    out["strings"] = ["".join(letter_name(x) for x in s)
                      for s in strings]
    out["types"] = types
    return out


ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def letter_name(x):
    """Letter id -> printable symbol (lower case, then digits); '?' for an unassigned stroke."""
    return ALPHABET[x] if 0 <= x < len(ALPHABET) else "?"
