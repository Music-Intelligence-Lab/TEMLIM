"""Label-free repetition pairs, used to set the confidence temperature (model/letters.py).

A performer who repeats a choreography produces diagonal runs in the stroke recurrence matrix: stroke i of one
repetition matches stroke j of another, and so do their neighbours (i-1, j-1), (i+1, j+1). A pair is two strokes
that are mutual nearest neighbours in the embedding together with their preceding and following strokes, within one
recording. Such pairs are found without labels.
"""
import numpy as np


def diagonal_scores(Y, context=1):
    Yn = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)
    S = Yn @ Yn.T
    n = len(Y)
    D = np.full_like(S, -np.inf)
    for k in range(-context, context + 1):
        a0, a1 = max(0, -k), n - max(0, k)
        sh = np.full_like(S, np.nan)
        sh[a0:a1, a0:a1] = S[a0 + k:a1 + k, a0 + k:a1 + k]
        D = np.where(np.isfinite(D), D, 0) + np.nan_to_num(sh, nan=-1.0)
    return D / (2 * context + 1), S


def mine_pairs(Y, context=1, min_lag=3, top=2, quantile=0.9, groups=None):
    """Context-consistent mutual nearest neighbours. groups (optional) = recording id per stroke: diagonals are
    only meaningful inside one recording, so pairs never cross recordings."""
    pairs = []
    if groups is None:
        groups = np.zeros(len(Y), int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 10:
            continue
        D, _ = diagonal_scores(Y[idx], context)
        n = len(idx)
        for i in range(n):
            lo, hi = max(0, i - min_lag + 1), min(n, i + min_lag)
            D[i, lo:hi] = -np.inf
        thr = np.quantile(D[np.isfinite(D)], quantile)
        nn = np.argsort(-D, axis=1)[:, :top]
        for i in range(n):
            for j in nn[i]:
                if j > i and D[i, j] >= thr and i in nn[j]:
                    pairs.append((idx[i], idx[j]))
    return np.array(pairs, int).reshape(-1, 2)
