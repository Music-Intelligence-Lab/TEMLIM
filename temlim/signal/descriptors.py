"""Fixed-length description of a variable-length stroke (event-synchronous window).

The descriptor is the trajectory of the stroke, computed only from the samples inside [i0, i1] (causal at the
commit time): the 32 smoothed channels resampled at n_points equally spaced instants of the stroke (time-normalised;
the 'shape' of the letter regardless of tempo) -> 32 * n_points values.
Scaling: per feature robust centre/scale (median, 1.4826 MAD with physical floors) learned on training strokes,
then each family is weighted by 1/sqrt(family size) so no family dominates by its dimension count, and the block is
normalised to unit mean squared norm on the training strokes.
"""
import math

import numpy as np

FAM_TRAJ = (["acc"] * 3 + ["gyro"] * 3 + ["flex"] * 5 + ["fsr"] * 5) * 2
FLOOR = {"acc": 0.5, "gyro": 0.2, "flex": 0.05, "fsr": 0.05}


def stroke_slices(X, t, i0, i1, n_points):
    q = np.linspace(t[i0], t[i1], n_points)
    seg_t, seg = t[i0:i1 + 1], X[i0:i1 + 1]
    return np.stack([np.interp(q, seg_t, seg[:, j]) for j in range(X.shape[1])], axis=1)   # (n_points, 32)


def describe(X, t, i0, i1, n_points=8):
    """Trajectory descriptor (32 * n_points,) of one stroke. X (n, 32) smoothed grid, t (n,) s."""
    return stroke_slices(X, t, i0, i1, n_points).ravel()


def family_weights(fams):
    from collections import Counter
    c = Counter(fams)
    return np.array([1.0 / math.sqrt(c[f]) for f in fams])


class Scaler:
    """Robust per-feature scaling + family weights (fit on training strokes only)."""

    def fit(self, F, fams):
        self.med = np.nanmedian(F, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(F - self.med), axis=0)
        self.scale = np.maximum(mad, np.array([FLOOR[f] for f in fams]))
        self.w = family_weights(fams)
        return self

    def transform(self, F):
        return np.clip((F - self.med) / self.scale, -8, 8) * self.w

    def arrays(self, p):
        return {p + "med": self.med, p + "scale": self.scale, p + "w": self.w}

    @classmethod
    def load(cls, a, p):
        s = cls()
        s.med, s.scale, s.w = a[p + "med"], a[p + "scale"], a[p + "w"]
        return s


def traj_families(n_points):
    return [FLAM for _ in range(n_points) for FLAM in FAM_TRAJ]


class StrokeFeatures:
    """Trajectory descriptors -> robustly scaled, family-weighted vector with unit mean squared norm."""

    def __init__(self, n_points=8):
        self.n_points = n_points

    def fit(self, T):
        self.st = Scaler().fit(T, traj_families(self.n_points))
        zt = self.st.transform(T)
        self.nt = math.sqrt(max(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)), 1e-9))
        return self

    def transform(self, T):
        return self.st.transform(T) / self.nt


class PCA95:
    """PCA keeping the smallest number of axes whose cumulative explained variance (energy) >= energy."""

    def fit(self, Z, energy=0.95, max_dims=None):
        Z = np.asarray(Z, float)
        if Z.ndim != 2 or len(Z) < 2 or not np.isfinite(Z).all():
            raise ValueError('PCA requires at least two finite descriptor rows')
        if not 0 < energy <= 1:
            raise ValueError('PCA energy must be in (0, 1]')
        self.mean = Z.mean(axis=0)
        U, s, Vt = np.linalg.svd(Z - self.mean, full_matrices=False)
        if np.sum(s ** 2) <= 1e-20:
            raise ValueError('PCA training material has zero variance; record varied movements')
        ev = s ** 2 / max(np.sum(s ** 2), 1e-300)
        cum = np.cumsum(ev)
        d = int(np.searchsorted(cum, energy - 1e-12) + 1)
        if max_dims:
            if max_dims < d:
                raise ValueError(f'{max_dims} PCA axes cannot retain {energy:.1%} energy; need {d}')
        self.comps, self.explained, self.ev = Vt[:d], float(cum[d - 1]), ev
        return self

    @property
    def dims(self):
        return int(self.comps.shape[0])

    def transform(self, Z):
        return (Z - self.mean) @ self.comps.T
