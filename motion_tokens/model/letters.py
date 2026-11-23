"""Letter model: stroke descriptor -> embedding (robust scaling + PCA, 95 % of the variance) -> online DP-GMM
vocabulary.

Vocabulary modes of a take (one LetterSession per take):
  frozen    letters trained offline (library takes), assignment only           (Perform)
  adaptive  starts from the trained letters, keeps learning (births, updates)  (Perform + learn; Teach on a fresh space
                                                                                after its bootstrap fit)
  fresh     same embedding, empty vocabulary that grows from the first stroke   (Teach on the saved space)
A model without trained letters (only an embedding) supports 'fresh' only.

Confidence (label-free): the temperature tau of the letter posterior is chosen so that the mean confidence (max
posterior) over the training strokes equals the rate at which mined repetition pairs (model.metric.mine_pairs: the
same movement performed twice) receive the same letter. tau rescales confidence and leaves every assignment
unchanged.
"""
from dataclasses import asdict
import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from ..pipeline import Embedder, L1Config, estimate_sigma_w
from ..signal.descriptors import PCA95, Scaler, StrokeFeatures
from ..signal.strokes import StrokeParams
from .metric import mine_pairs
from .vocab import Letter, VocabParams, Vocabulary


class LetterModel:
    def __init__(self, cfg=None):
        self.cfg = copy.deepcopy(cfg or L1Config())
        self.emb = None
        self.sigma_w = None
        self.mu0 = None
        self.vocab = None              # trained letters (None = embedding only)
        self.meta = {}

    # ------------------------------------------------------------ training
    def fit_embedding(self, T, seed=0, groups=None):
        """groups: take id per stroke; the takes are the folds of the held-out size of the prior covariance."""
        self.emb = Embedder().fit(T, self.cfg)
        Y = self.emb.transform(T)
        info = {}
        self.sigma_w = estimate_sigma_w(Y, self.cfg.sigma_w, seed, groups, info)
        self.mu0 = Y.mean(axis=0)
        self.meta.update(dims=int(Y.shape[1]), pca_energy=float(self.emb.pca.explained), train_strokes=int(len(Y)),
                         sigma_w_seed=int(seed), sigma_w_method=self.cfg.sigma_w, **info)
        return Y

    def fit(self, takes, letters=True, seed=0, frozen_embedding=False):
        """takes: list of dict(T) trajectory descriptors (one per take, time order; an optional 'closure' per stroke
        sets the inversion cuts). seed: random state of the GMM that estimates the prior covariance (the only
        stochastic step)."""
        if not takes or any(len(d['T']) == 0 for d in takes):
            raise ValueError('Every selected take must contain valid strokes')
        T = np.concatenate([d["T"] for d in takes])
        if len(T) < 18 or not np.isfinite(T).all():
            raise ValueError('Training requires at least 18 finite trajectory descriptors')
        groups = np.concatenate([[i] * len(d["T"]) for i, d in enumerate(takes)])
        if frozen_embedding:
            if self.emb is None:
                raise ValueError('A fitted encoder is required for frozen-encoder training')
            Y = self.embed(T)
            self.meta['vocabulary_training_strokes'] = int(len(Y))
        else:
            Y = self.fit_embedding(T, seed, groups)
        if letters:
            v = self.new_vocab()
            labels = v.fit_batch(Y)
            self.vocab = v
            self.meta.update(k=len(self.vocab.letters))
            self.calibrate(Y, labels, groups)
            big = {}
            for g in np.unique(groups):                      # transitions inside a take only
                lab_g = labels[groups == g]
                for a, b in zip(lab_g[:-1], lab_g[1:]):
                    big[(int(a), int(b))] = big.get((int(a), int(b)), 0) + 1
            self.vocab.bigram = big
        # inversion cuts of the music engine: tertiles of the training strokes' finger closure (label-free); only
        # when every take carries a closure per stroke
        if all(d.get("closure") is not None and len(d["closure"]) == len(d["T"]) for d in takes):
            from ..music.engine import closure_cuts
            cuts = closure_cuts(np.concatenate([np.asarray(d["closure"], float) for d in takes]))
            if cuts is not None:
                self.meta["closure_cuts"] = cuts
        return self

    def new_vocab(self):
        return Vocabulary(len(self.mu0), copy.deepcopy(self.cfg.vocab), mu0=self.mu0, sigma_w=self.sigma_w)

    def calibrate(self, Y, labels, groups=None):
        pairs = mine_pairs(Y, groups=groups)
        if not len(pairs) or self.vocab is None:
            return 1.0
        v = self.vocab
        emp = float(np.mean(labels[pairs[:, 0]] == labels[pairs[:, 1]]))
        S = np.array([v.scores(y)[:-1] for y in Y])

        def agree(log_tau):
            z = S / np.exp(log_tau)
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            return float(np.mean(p.max(axis=1))) - emp

        lo, hi = np.log(0.05), np.log(500.0)
        tau = float(np.exp(brentq(agree, lo, hi))) if agree(lo) * agree(hi) < 0 else 1.0
        self.cfg.vocab.temperature = tau
        v.p.temperature = tau
        self.meta.update(temperature=tau, pair_agreement=emp, calibration_pairs=int(len(pairs)))
        return tau

    # ------------------------------------------------------------ use
    def embed(self, T):
        return self.emb.transform(np.atleast_2d(T))

    def session(self, mode="frozen"):
        if mode in ("frozen", "adaptive"):
            if self.vocab is None:
                raise ValueError("this model has no trained letters; use mode 'fresh'")
            v = copy.deepcopy(self.vocab)
            v.frozen = mode == "frozen"
            v.assign_log, v.events, v.n_strokes, v.prev = [], [], 0, None
        elif mode == "fresh":
            v = self.new_vocab()
        else:
            raise ValueError(mode)
        return LetterSession(self, v, mode)

    # ------------------------------------------------------------ persistence
    def save(self, path):
        path = Path(path)
        a = {}
        a.update(self.emb.feat.st.arrays("st_"))
        a.update(pca_mean=self.emb.pca.mean, pca_comps=self.emb.pca.comps, pca_ev=self.emb.pca.ev,
                 sigma_w=self.sigma_w, mu0=self.mu0, block_norm=np.array([self.emb.feat.nt]))
        if self.vocab is not None:
            v = self.vocab
            a.update(letter_ids=np.array([L.id for L in v.letters]), letter_n=np.array([L.n for L in v.letters]),
                     letter_s1=np.array([L.s1 for L in v.letters]), letter_s2=np.array([L.s2 for L in v.letters]),
                     next_id=np.array(v.next_id))
            big = np.array([[k[0], k[1], c] for k, c in v.bigram.items()]) if v.bigram else np.zeros((0, 3))
            a["bigram"] = big
        cfg = dict(fs=self.cfg.fs, stroke=asdict(self.cfg.stroke), n_points=self.cfg.n_points, energy=self.cfg.energy,
                   vocab=asdict(self.cfg.vocab), sigma_w=self.cfg.sigma_w)
        a["config_json"] = np.array(json.dumps(dict(config=cfg, meta=self.meta)))
        np.savez_compressed(path, **a)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            d = {k: a[k] for k in a.files}
        info = json.loads(str(d["config_json"]))
        c = info["config"]
        vc = dict(c["vocab"])
        cfg = L1Config(fs=c["fs"], stroke=StrokeParams(**c["stroke"]), n_points=c["n_points"], energy=c["energy"],
                       vocab=VocabParams(**vc), sigma_w=c["sigma_w"])
        m = cls(cfg)
        m.meta = info["meta"]
        emb = Embedder()
        emb.feat = StrokeFeatures(cfg.n_points)
        emb.feat.st = Scaler.load(d, "st_")
        emb.feat.nt = float(d["block_norm"][0])
        emb.pca = PCA95()
        emb.pca.mean, emb.pca.comps, emb.pca.ev = d["pca_mean"], d["pca_comps"], d["pca_ev"]
        emb.pca.explained = float(np.cumsum(emb.pca.ev)[emb.pca.comps.shape[0] - 1])
        m.emb, m.sigma_w, m.mu0 = emb, d["sigma_w"], d["mu0"]
        if "letter_ids" in d:
            v = m.new_vocab()
            for i, lid in enumerate(d["letter_ids"]):
                v.letters.append(Letter(int(lid), float(d["letter_n"][i]), d["letter_s1"][i], d["letter_s2"][i], -1,
                                        tentative=False))
            v.next_id = int(d["next_id"])
            v.bigram = {(int(r[0]), int(r[1])): float(r[2]) for r in d.get("bigram", np.zeros((0, 3)))}
            m.vocab = v
        return m


class LetterSession:
    """Per-take decoder. step(traj) -> record dict(id, conf, new, tentative, p_new, events)."""

    def __init__(self, model, vocab, mode):
        self.model, self.vocab, self.mode = model, vocab, mode
        self.records = []

    def step(self, traj):
        y = self.model.embed(traj)[0]
        n_events = len(self.vocab.events)
        r = self.vocab.observe(y)
        r = dict(r, events=self.vocab.events[n_events:], y=y)
        self.records.append(r)
        return r

    def rest(self):
        """A long rest ends the letter context (word boundary)."""
        self.vocab.reset_context()

    def labels(self):
        return np.array([r["id"] for r in self.records])

    def corrected_labels(self):
        """Labels with expired (non-recurring) tentative letters re-assigned to the best surviving letter."""
        lab = self.labels()
        alive = {L.id for L in self.vocab.letters}
        out = lab.copy()
        for i, r in enumerate(self.records):
            if r["id"] >= 0 and r["id"] not in alive and self.vocab.letters:
                post = self.vocab.posterior(r["y"])[:-1]
                out[i] = self.vocab.letters[int(np.argmax(post))].id
        return out
