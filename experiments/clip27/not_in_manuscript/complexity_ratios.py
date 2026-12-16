"""Is "the harmony is as complex as the movement" true by measures of sequence complexity, not only by entropy?
Not in the manuscript, which reports the entropy ratio only (Table 5, column Information, from ../mapping_ablation.py).

For each evaluation performance (stored Perform replays) the token stream x and the chord stream sigma(x) are
compared with three measures, each reported as chords / tokens:

  H0   entropy of the symbol distribution (the "Information" of Table 5)
  H1   entropy rate estimate: conditional entropy of a symbol given the previous one
  LZ   Lempel-Ziv (1976) complexity: number of phrases in the parsing of the sequence

for the full chord assignment, the assignment without the crowding term, and random assignments.

Run from the repository root:  python -B experiments/clip27/not_in_manuscript/complexity_ratios.py     (prints a table)
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # experiments/clip27
import continuous_decode as CD  # noqa: E402
import mapping_ablation as MA  # noqa: E402
from temlim.eval import replay as RP  # noqa: E402


def h0(x):
    c = np.array(list(Counter(x).values()), float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def h1(x):
    pairs = Counter(zip(x[:-1], x[1:]))
    first = Counter(x[:-1])
    n = len(x) - 1
    return float(-sum(c / n * np.log2(c / first[a]) for (a, _), c in pairs.items()))


def lz76(x):
    s, n, i, c = list(x), len(x), 0, 0
    while i < n:
        k = 1
        while i + k <= n and any(s[j:j + k] == s[i:i + k] for j in range(0, i)) and i + k <= n:
            k += 1
            if i + k > n:
                break
        c += 1
        i += k
    return c


def ratios(sigma, seed):
    out = []
    for t in MA.TEST:
        _, lab = CD.load(t, seed)
        x = [int(k) for k in lab if int(k) in sigma]
        ch = [sigma[k] for k in x]
        out.append((h0(ch) / h0(x), h1(ch) / h1(x), lz76(ch) / lz76(x)))
    return np.array(out)


res = {"full": [], "without U": [], "random": []}
for seed in range(5):
    model = RP.train(MA.TRAIN, seed, cache_dir=MA.RES / "cache", model_cache=MA.RES / "models")
    sig, counts = MA.placement(model)
    res["full"].append(ratios(sig, seed))
    sig, _ = MA.placement(model, U=False)
    res["without U"].append(ratios(sig, seed))
    rng = np.random.default_rng(seed)
    res["random"].append(np.mean([ratios({k: int(rng.integers(MA.S)) for k in counts}, seed) for _ in range(30)], axis=0))
print("chords / tokens        H0 (entropy)   H1 (entropy rate)   LZ complexity")
for name, r in res.items():
    m = np.mean(r, axis=0)                                   # mean over seeds, per performance
    print(f"{name:20s}  " + "      ".join(f"{m[:, i].mean():.2f} ± {m[:, i].std(ddof=1):.2f}" for i in range(3)))
