"""Letter pipeline: recording -> grid -> strokes -> descriptors -> embedding -> letters, plus caching.

Everything here is label-free. Ground truth enters only through motion_tokens.eval.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json

import numpy as np

from .data.recordings import load_recording
from .paths import OUT_ROOT
from .signal.descriptors import PCA95, StrokeFeatures, describe
from .signal.frontend import Grid
from .signal.strokes import StrokeParams, segment
from .model.vocab import VocabParams, Vocabulary, run_online


SEGMENTER_REV = "causal-onset-timeout"


@dataclass
class L1Config:
    fs: float = 100.0
    stroke: StrokeParams = field(default_factory=StrokeParams)
    n_points: int = 8             # points per stroke in the trajectory descriptor
    energy: float = 0.95
    vocab: VocabParams = field(default_factory=VocabParams)
    sigma_w: str = "gmm-cv"       # gmm-cv: pooled within-component covariance of a GMM whose size is chosen by held-out
    #                               likelihood over the training takes (one-SE rule; a single take, i.e. the fresh-space
    #                               bootstrap, uses the BIC size); gmm: size by BIC; frac:<c>: c times the total covariance

    def key(self):
        # 'seg' names the segmenter state machine: caches made with other segmenter rules are never read back
        return hashlib.sha1(json.dumps(dict(fs=self.fs, stroke=asdict(self.stroke), n=self.n_points, seg=SEGMENTER_REV),
                                       sort_keys=True).encode()).hexdigest()[:10]


def session_strokes(session, cfg=None, cache=True):
    """Strokes + trajectory descriptors of a development recording (cached; depends only on fs, stroke params and
    n_points). A 'P' array in a cache file is not read."""
    cfg = cfg or L1Config()
    path = OUT_ROOT / "cache" / f"strokes_{session}_{cfg.key()}.npz"
    if cache and path.exists():
        with np.load(path, allow_pickle=False) as a:
            return {k: a[k] for k in a.files if k != "P"}
    rec = load_recording(session)
    g = Grid(fs=cfg.fs).run(rec)
    strokes = segment(g, cfg.stroke)
    T, times, meta = [], [], []
    for s in strokes:
        traj = describe(g["X"], g["t"], s.i0, s.i1, cfg.n_points)
        if not np.isfinite(traj).all():
            continue
        T.append(traj)
        times.append((s.start, s.end))
        meta.append((s.peak_t, s.peak, s.commit_t, s.i0, s.i1))
    out = dict(T=np.array(T), times=np.array(times), meta=np.array(meta),
               t0=np.array(g["t"][0]), t1=np.array(g["t"][-1]))
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


CV_SIZES = (4, 6, 8, 12, 16, 24, 32, 48, 64)


def heldout_size(Z, groups=None, seed=0, sizes=CV_SIZES):
    """GMM size for the prior covariance by held-out log-likelihood per stroke, label-free.
    Folds: leave one take out when there are at least 3 takes, otherwise 3 contiguous blocks in time order. Rule:
    the smallest size whose mean held-out log-likelihood is within one standard error (over folds) of the best size.
    -> (size, {size: (mean, standard error)}). A full-covariance component costs d + d(d+1)/2 parameters, which BIC
    penalises heavily on recordings of a few hundred strokes (comparison: experiments/prior_size.py)."""
    from sklearn.mixture import GaussianMixture
    n = len(Z)
    g = np.asarray(groups) if groups is not None else None
    if g is None or len(np.unique(g)) < 3:
        g = np.minimum(np.arange(n) * 3 // n, 2)
    folds = [(g != u, g == u) for u in np.unique(g)]
    curve = {}
    for k in sizes:
        if any(3 * k > int(tr.sum()) for tr, _ in folds):
            break
        ll = [GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=1, random_state=seed)
              .fit(Z[tr]).score(Z[te]) for tr, te in folds]
        curve[k] = (float(np.mean(ll)), float(np.std(ll) / np.sqrt(len(ll))))
    if not curve:
        raise ValueError(f'Too few strokes ({n}) for the held-out size of the covariance estimator')
    best = max(curve, key=lambda k: curve[k][0])
    return min(k for k in curve if curve[k][0] >= curve[best][0] - curve[best][1]), curve


def estimate_sigma_w(Z, how="gmm-cv", seed=0, groups=None, info=None):
    """Expected within-letter covariance, label-free. groups: take id per stroke (folds of the held-out size).
    info: optional dict that receives the chosen size, the rule used and the held-out curve.
    gmm-cv needs at least two takes; with one take (the fresh-space bootstrap) the BIC size is used, because
    blocks of a single 96-stroke take are not independent replicates."""
    if len(Z) < 18:
        raise ValueError(f'Training needs at least 18 valid strokes for the covariance estimator; got {len(Z)}')
    if how.startswith("frac:"):
        return float(how.split(":")[1]) * np.cov(Z.T)
    from sklearn.mixture import GaussianMixture
    if how == "gmm-cv":
        if groups is not None and len(np.unique(groups)) >= 2:
            k, curve = heldout_size(Z, groups, seed)
            gm = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=2, random_state=seed).fit(Z)
            if info is not None:
                info.update(sigma_w_size=int(k), sigma_w_rule="held-out one-SE",
                            sigma_w_curve={str(a): b for a, b in curve.items()})
            return np.einsum("k,kij->ij", gm.weights_, gm.covariances_)
        how = "gmm"                                    # one take: no independent replicate for a held-out size
    if how != "gmm":
        raise ValueError(f"unknown prior covariance estimator {how!r}")
    best = None
    for k in (6, 8, 10, 12, 16, 20, 24):
        if k * 3 > len(Z):
            break
        gm = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=2, random_state=seed).fit(Z)
        bic = gm.bic(Z)
        if best is None or bic < best[0]:
            best = (bic, gm)
    gm = best[1]
    if info is not None:
        info.update(sigma_w_size=int(gm.n_components), sigma_w_rule="BIC")
    return np.einsum("k,kij->ij", gm.weights_, gm.covariances_)


class Embedder:
    """Fitted feature scaling + PCA (95 % energy by default)."""

    def fit(self, T, cfg):
        self.feat = StrokeFeatures(cfg.n_points).fit(T)
        Z = self.feat.transform(T)
        self.pca = PCA95().fit(Z, cfg.energy)
        return self

    def transform(self, T):
        return self.pca.transform(self.feat.transform(T))


def build_vocab(Y_train, cfg, seed=0, groups=None):
    sw = estimate_sigma_w(Y_train, cfg.sigma_w, seed, groups)
    return Vocabulary(Y_train.shape[1], cfg.vocab, mu0=Y_train.mean(axis=0), sigma_w=sw)
