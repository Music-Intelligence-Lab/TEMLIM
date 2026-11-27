"""Online letter vocabulary: Dirichlet-process Gaussian mixture (DP-GMM, in its Chinese-restaurant-process form)
with a conjugate Normal-Inverse-Wishart prior (full covariance; a Normal-Inverse-Gamma diagonal form is available),
assigned one stroke at a time by maximum a posteriori.

For a stroke embedding x in R^d and letters k with n_k members, the MAP assignment is
    k* = argmax { log n_k + log p(x | k) ,  log alpha + log p(x | new) }
where p(x | k) is the posterior predictive of letter k (multivariate Student-t) and p(x | new) the prior predictive.
A birth is therefore a Bayes-factor decision between 'one of the known letters' and 'a new letter', with the prior
(mu0, kappa0, nu0, Psi0) carrying the expected within-letter covariance Sigma_w:
    E[Sigma] = Psi0 / (nu0 - d - 1) = Sigma_w,   nu0 = d + 2 + prior_strength.
The full covariance keeps the correlations between embedding axes (a stroke changes several channels together).

Probation and expiry:
  probation  a newborn letter is tentative; it becomes permanent once it has min_members members within
             probation_strokes strokes (it recurred). A tentative letter already has an id, flagged tentative.
  expiry     a tentative letter that does not recur is retired: its strokes are re-assigned to the best permanent
             letter (a logged correction; the music already played is not rewritten).
  frozen     no births and no updates: assignment only (Perform mode).
Confidence of a stroke = posterior probability of its letter among {known letters, new letter}.
"""
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.special import gammaln


@dataclass
class VocabParams:
    cov: str = "full"              # full | diag
    alpha: float = 1.0             # concentration (expected births grow ~ alpha log n)
    kappa0: float = 0.05           # prior strength on the mean (mu0 = training mean)
    prior_strength: float = 4.0    # nu0 = d + 2 + prior_strength
    min_members: int = 2           # probation: members required to become permanent
    probation_strokes: int = 40    # ... within this many subsequent strokes
    max_letters: int = 36
    update: bool = True            # refine letter statistics with confident strokes
    update_min_conf: float = 0.0
    temperature: float = 1.0       # confidence temperature (calibrated label-free; does not change assignments)


def _student_logpdf_full(x, mu, scale_chol, df, d):
    """log multivariate t density with location mu, scale matrix S = L L^T, df."""
    z = np.linalg.solve(scale_chol, x - mu)
    maha = float(z @ z)
    logdet = 2.0 * np.sum(np.log(np.diag(scale_chol)))
    return (gammaln((df + d) / 2) - gammaln(df / 2) - d / 2 * math.log(df * math.pi) - logdet / 2
            - (df + d) / 2 * math.log1p(maha / df))


def _student_logpdf_diag(x, mu, scale_var, df):
    z2 = (x - mu) ** 2 / scale_var
    return float(np.sum(gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * math.pi * scale_var)
                        - (df + 1) / 2 * np.log1p(z2 / df)))


@dataclass
class Letter:
    id: int
    n: float
    s1: np.ndarray                 # sum of x
    s2: np.ndarray                 # sum of x x^T (full) or x^2 (diag)
    born: int                      # stroke index of birth
    tentative: bool = True
    members: list = field(default_factory=list)
    cache: tuple = None


class Vocabulary:
    def __init__(self, d, params=None, mu0=None, sigma_w=None):
        self.p = params or VocabParams()
        self.d = int(d)
        self.mu0 = np.zeros(d) if mu0 is None else np.asarray(mu0, float)
        sw = np.eye(d) if sigma_w is None else np.asarray(sigma_w, float)
        self.k0 = self.p.kappa0
        self.nu0 = d + 2 + self.p.prior_strength
        if self.p.cov == "diag":
            sw = np.diag(np.diag(sw))
        self.psi0 = sw * (self.nu0 - d - 1)
        self.letters = []
        self.next_id = 0
        self.frozen = False
        self.n_strokes = 0
        self.assign_log = []               # per stroke: dict(id, conf, new, tentative, corrected_from)
        self.events = []                   # births, confirmations, expiries (corrections)
        self.bigram = {}                   # (prev id, id) -> count of emitted letter pairs (read by the chord
        self.prev = None                   # placement only, never by the letter assignment)
        self._prior_cache = self._predictive(0.0, np.zeros(d), np.zeros((d, d)) if self.p.cov == "full" else np.zeros(d))

    # ---------------------------------------------------------------- posterior predictive
    def _predictive(self, n, s1, s2):
        d, k0, nu0 = self.d, self.k0, self.nu0
        kn, nun = k0 + n, nu0 + n
        xbar = s1 / n if n > 0 else self.mu0
        mun = (k0 * self.mu0 + s1) / kn
        df = nun - d + 1
        if self.p.cov == "full":
            S = (s2 - n * np.outer(xbar, xbar)) if n > 0 else np.zeros((d, d))
            dm = xbar - self.mu0
            psin = self.psi0 + S + (k0 * n / kn) * np.outer(dm, dm)
            scale = psin * (kn + 1) / (kn * df)
            L = np.linalg.cholesky(scale + 1e-9 * np.eye(d))
            return ("full", mun, L, df)
        S = (s2 - n * xbar ** 2) if n > 0 else np.zeros(d)
        dm = xbar - self.mu0
        psin = np.diag(self.psi0) + S + (k0 * n / kn) * dm ** 2
        scale = psin * (kn + 1) / (kn * df)
        return ("diag", mun, np.maximum(scale, 1e-9), df)

    def _logpred(self, x, cache):
        kind, mu, sc, df = cache
        if kind == "full":
            return _student_logpdf_full(x, mu, sc, df, self.d)
        return _student_logpdf_diag(x, mu, sc, df)

    def _cache(self, L):
        if L.cache is None:
            L.cache = self._predictive(L.n, L.s1, L.s2)
        return L.cache

    # ---------------------------------------------------------------- scoring
    def scores(self, x):
        """log scores of [letters..., new] (unnormalised posterior)."""
        sc = [math.log(max(L.n, 1e-9)) + self._logpred(x, self._cache(L)) for L in self.letters]
        sc.append(math.log(self.p.alpha) + self._logpred(x, self._prior_cache))
        return np.array(sc)

    def reset_context(self):
        self.prev = None

    def posterior(self, x, temperature=None):
        s = self.scores(x) / (temperature or self.p.temperature)
        s = s - s.max()
        p = np.exp(s)
        return p / p.sum()

    def mahalanobis_nearest(self, x):
        best = math.inf
        for L in self.letters:
            kind, mu, sc, df = self._cache(L)
            if kind == "full":
                z = np.linalg.solve(sc, x - mu)
                best = min(best, float(z @ z))
            else:
                best = min(best, float(np.sum((x - mu) ** 2 / sc)))
        return best

    # ---------------------------------------------------------------- online step
    def observe(self, x, stroke_index=None):
        """Assign one stroke; may birth / confirm / expire letters. Returns the assignment record."""
        x = np.asarray(x, float)
        i = self.n_strokes if stroke_index is None else stroke_index
        self.n_strokes += 1
        post = self.posterior(x) if (self.letters or not self.frozen) else None
        if post is None:
            rec = dict(id=-1, conf=0.0, new=False, tentative=False, index=i)
            self.assign_log.append(rec)
            return rec
        if self.frozen:
            post = post[:-1] / max(post[:-1].sum(), 1e-300) if self.letters else post
        j = int(np.argmax(post))
        new = (not self.frozen) and j == len(self.letters)
        if new and len(self.letters) >= self.p.max_letters:
            j = int(np.argmax(post[:-1]))
            new = False
        if new:
            L = Letter(self.next_id, 0.0, np.zeros(self.d), np.zeros((self.d, self.d)) if self.p.cov == "full" else np.zeros(self.d), i)
            self.next_id += 1
            self.letters.append(L)
            self.events.append(dict(kind="birth", id=L.id, stroke=i))
        L = self.letters[j]
        conf = float(post[j])
        if not self.frozen and self.p.update and (new or conf >= self.p.update_min_conf):
            self._add(L, x, i)
        rec = dict(id=L.id, conf=conf, new=new, tentative=L.tentative, index=i, p_new=float(post[-1]) if not self.frozen else 0.0)
        if self.prev is not None and not self.frozen:
            self.bigram[(self.prev, L.id)] = self.bigram.get((self.prev, L.id), 0.0) + 1.0
        self.prev = L.id
        self.assign_log.append(rec)
        if not self.frozen:
            self._probation(i)
        return rec

    def _add(self, L, x, i):
        L.n += 1
        L.s1 = L.s1 + x
        L.s2 = L.s2 + (np.outer(x, x) if self.p.cov == "full" else x ** 2)
        L.members.append(i)
        L.cache = None

    def _remove(self, L, x, i):
        L.n -= 1
        L.s1 = L.s1 - x
        L.s2 = L.s2 - (np.outer(x, x) if self.p.cov == "full" else x ** 2)
        if i in L.members:
            L.members.remove(i)
        L.cache = None

    def _probation(self, i):
        for L in list(self.letters):
            if not L.tentative:
                continue
            if L.n >= self.p.min_members:
                L.tentative = False
                self.events.append(dict(kind="confirm", id=L.id, stroke=i))
            elif i - L.born >= self.p.probation_strokes:
                self.events.append(dict(kind="expire", id=L.id, stroke=i, members=list(L.members)))
                self.letters.remove(L)

    # ---------------------------------------------------------------- batch helpers
    def fit_batch(self, Xs, sweeps=3):
        """Sequential pass + MAP re-assignment sweeps (deterministic order). Used to train a vocabulary offline."""
        labels = np.array([self.observe(x)["id"] for x in Xs])
        ids = {L.id: L for L in self.letters}
        # expired members keep their (retired) id; reassign them in sweeps
        for _ in range(sweeps):
            changed = 0
            for n, x in enumerate(Xs):
                cur = ids.get(labels[n])
                if cur is not None:
                    self._remove(cur, x, n)
                    if cur.n <= 0:
                        self.letters.remove(cur)
                        del ids[cur.id]
                post = self.posterior(x)
                j = int(np.argmax(post))
                if j == len(self.letters):
                    L = Letter(self.next_id, 0.0, np.zeros(self.d), np.zeros((self.d, self.d)) if self.p.cov == "full" else np.zeros(self.d), n, tentative=False)
                    self.next_id += 1
                    self.letters.append(L)
                    ids[L.id] = L
                L = self.letters[j]
                self._add(L, x, n)
                changed += int(L.id != labels[n])
                labels[n] = L.id
            if not changed:
                break
        # drop singletons into their best neighbour (probation rule applied in batch)
        for L in [L for L in self.letters if L.n < self.p.min_members]:
            for n in list(L.members):
                self._remove(L, Xs[n], n)
                self.letters.remove(L)
                del ids[L.id]
                post = self.posterior(Xs[n])[:-1]
                M = self.letters[int(np.argmax(post))]
                self._add(M, Xs[n], n)
                labels[n] = M.id
                break
        for L in self.letters:
            L.tentative = False
        self.bigram = {}
        for a, b in zip(labels[:-1], labels[1:]):
            self.bigram[(int(a), int(b))] = self.bigram.get((int(a), int(b)), 0.0) + 1.0
        self.prev = None
        return labels

    def snapshot(self):
        return dict(k=len(self.letters), permanent=sum(not L.tentative for L in self.letters),
                    ids=[L.id for L in self.letters], counts=[float(L.n) for L in self.letters],
                    births=sum(e["kind"] == "birth" for e in self.events),
                    expiries=sum(e["kind"] == "expire" for e in self.events))

    def means(self):
        return {L.id: self._cache(L)[1] for L in self.letters}

    def covariances(self):
        out = {}
        for L in self.letters:
            kind, mu, sc, df = self._cache(L)
            S = sc @ sc.T if kind == "full" else np.diag(sc)
            out[L.id] = S * df / max(df - 2, 1e-9)
        return out


def run_online(vocab, Xs, reassign_expired=True):
    """Online pass; returns (raw labels as emitted live, corrected labels, confidences)."""
    raw, conf = [], []
    for x in Xs:
        r = vocab.observe(x)
        raw.append(r["id"])
        conf.append(r["conf"])
    raw = np.array(raw)
    corr = raw.copy()
    if reassign_expired:
        alive = {L.id for L in vocab.letters}
        for n in np.flatnonzero(~np.isin(raw, list(alive))):
            if raw[n] < 0 or not vocab.letters:
                continue
            post = vocab.posterior(Xs[n])[:-1]
            corr[n] = vocab.letters[int(np.argmax(post))].id
    return raw, corr, np.array(conf)
