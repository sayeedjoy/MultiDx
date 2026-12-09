"""Inference-only port of the Q-SEAL ovarian ensemble.

The ovarian model file is a joblib bundle written by ``Stack.save`` in the
research code (``qseal_corrected.py``), not a scikit-learn estimator. It holds:

- ``encoder``: the train-fitted binning ``Encoder`` (pickled as ``qseal_corrected.Encoder``)
- ``selected``: the 12 selected features, in model input order
- ``folds``: five ``(StandardScaler, {architecture: {variant, state}})`` pairs
- ``meta``: a logistic-regression meta-learner over the four architecture scores
- ``threshold``: the frozen decision threshold (0.595)

The API receives the 12 features already **encoded** (bin indices, the same
representation as the held-out test CSV), so inference skips the encoder:
scale per fold, run the four networks, average each architecture over the five
folds, then apply the meta-learner. The network classes below are copied from
the research code unchanged so the saved state_dict keys match.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

logger = logging.getLogger(__name__)

NAMES = ["TabResNet++", "Gated FT-Transformer++", "TabCNN-SE++", "TabMoE++"]
DEVICE = torch.device("cpu")
_BATCH = 512


class Encoder:
    """Unpickling target for ``qseal_corrected.Encoder``.

    Only its state (``columns``, ``fill``, ``rules`` with bin cutpoints) is used,
    for diagnostics. Encoded requests never pass through it.
    """


# ---------------------------------------------------------------------------
# Network architectures (verbatim from qseal_corrected.py)
# ---------------------------------------------------------------------------


class ResBlockSD(nn.Module):
    def __init__(self, d, dropout=0.15, drop_path=0.0, layer_scale=1e-3):
        super().__init__()
        self.drop_path = float(drop_path)
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.BatchNorm1d(d),
        )
        self.gamma = nn.Parameter(torch.ones(d) * layer_scale)
        self.act = nn.GELU()

    def forward(self, x):
        r = self.net(x) * self.gamma
        if self.training and self.drop_path > 0:
            if torch.rand(1, device=x.device).item() < self.drop_path:
                r = torch.zeros_like(r)
        return self.act(x + r)


class TabResNetPP(nn.Module):
    def __init__(self, in_dim, d=384, blocks=4, dropout=0.12, drop_path=0.10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        dps = np.linspace(0.0, drop_path, blocks).tolist()
        self.blocks = nn.Sequential(*[
            ResBlockSD(d, dropout=dropout, drop_path=dps[i], layer_scale=1e-3)
            for i in range(blocks)
        ])
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x).squeeze(1)


class GatedFTTransformerPP(nn.Module):
    def __init__(self, n_features, d_token=128, n_heads=8, n_layers=4, dropout=0.12, gate_strength=0.6):
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token
        self.gate_strength = gate_strength

        self.w = nn.Parameter(torch.randn(n_features, d_token) * 0.01)
        self.b = nn.Parameter(torch.zeros(n_features, d_token))
        self.gw = nn.Parameter(torch.randn(n_features, d_token) * 0.01)
        self.gb = nn.Parameter(torch.zeros(n_features, d_token))

        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)

    def forward(self, x):
        base = x.unsqueeze(-1) * self.w.unsqueeze(0) + self.b.unsqueeze(0)
        gate = torch.sigmoid(x.unsqueeze(-1) * self.gw.unsqueeze(0) + self.gb.unsqueeze(0))
        gate_scaled = 1.0 + self.gate_strength * ((gate - 0.5) * 2.0)
        tokens = base * gate_scaled

        cls = self.cls.expand(x.size(0), -1, -1)
        z = torch.cat([cls, tokens], dim=1)
        z = self.encoder(z)
        z = self.norm(z[:, 0])
        return self.head(z).squeeze(1)


class SqueezeExcite1D(nn.Module):
    def __init__(self, c, se_ratio=0.5):
        super().__init__()
        hidden = max(4, int(c * se_ratio))
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x):
        s = x.mean(dim=2)
        s = F.gelu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class TabCNNSE(nn.Module):
    def __init__(self, n_features, c1=96, c2=192, k=7, dropout=0.12, se_ratio=0.5):
        super().__init__()
        pad = k // 2
        self.conv1 = nn.Conv1d(1, c1, kernel_size=k, padding=pad)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=k, padding=pad)
        self.se = SqueezeExcite1D(c2, se_ratio=se_ratio)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(c2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        z = F.gelu(self.conv1(x))
        z = F.gelu(self.conv2(z))
        z = self.se(z)
        z = self.drop(z)
        z = z.mean(dim=2)
        return self.head(z).squeeze(1)


class TabMoE(nn.Module):
    def __init__(self, in_dim, d=384, n_experts=6, top_k=2, dropout=0.12, gate_dropout=0.10):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate_dropout = gate_dropout

        self.shared = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Linear(d, n_experts)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d, d),
                nn.GELU(),
            ) for _ in range(n_experts)
        ])
        self.head = nn.Linear(d, 1)
        self.aux_loss = None

    def forward(self, x):
        h = self.shared(x)

        logits_g = self.gate(h)
        if self.training and self.gate_dropout > 0:
            drop_mask = (torch.rand_like(logits_g) > self.gate_dropout).float()
            logits_g = logits_g * drop_mask + (-1e9) * (1.0 - drop_mask)

        gates = F.softmax(logits_g, dim=1)
        topv, topi = torch.topk(gates, k=self.top_k, dim=1)
        topv = topv / (topv.sum(dim=1, keepdim=True) + 1e-9)

        exp_out = torch.stack([ex(h) for ex in self.experts], dim=1)
        gathered = exp_out.gather(1, topi.unsqueeze(-1).expand(-1, -1, exp_out.size(-1)))
        out = (gathered * topv.unsqueeze(-1)).sum(dim=1)
        return self.head(out).squeeze(1)


def build_model(name: str, p: int, c: dict[str, Any]) -> nn.Module:
    if name == NAMES[0]:
        return TabResNetPP(p, d=c["d"], blocks=c["blocks"], dropout=c["dropout"], drop_path=c["drop_path"])
    if name == NAMES[1]:
        return GatedFTTransformerPP(p, d_token=c["d_token"], n_heads=c["n_heads"], n_layers=c["n_layers"],
                                    dropout=c["dropout"], gate_strength=c.get("gate_strength", 0.0))
    if name == NAMES[2]:
        return TabCNNSE(p, c1=c["c1"], c2=c["c2"], k=c["k"], dropout=c["dropout"], se_ratio=c["se_ratio"])
    if name == NAMES[3]:
        return TabMoE(p, d=c["d"], n_experts=c["n_experts"], top_k=c["top_k"],
                      dropout=c["dropout"], gate_dropout=c["gate_dropout"])
    raise ValueError(f"Unknown Q-SEAL architecture: {name}")


# ---------------------------------------------------------------------------
# sklearn-compatible wrapper
# ---------------------------------------------------------------------------


class QSealEnsemble(ClassifierMixin, BaseEstimator):
    """Expose the Q-SEAL stack through ``predict``/``predict_proba``.

    Inputs are the 12 encoded features in ``feature_names_in_`` order, as a
    DataFrame (columns matched by name) or an array. ``predict`` applies the
    frozen threshold rather than 0.5. Classes: 0 = benign, 1 = malignant.
    """

    def __init__(self, bundle: dict[str, Any] | None = None):
        self.bundle = bundle

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> "QSealEnsemble":
        est = cls(bundle=None)  # keep the raw bundle out of get_params()
        selected = list(bundle["selected"])
        p = len(selected)
        folds = []
        for fold in bundle["folds"]:
            nets = {}
            for name in NAMES:
                spec = fold["models"][name]
                net = build_model(name, p, spec["variant"])
                net.load_state_dict(spec["state"])
                net.to(DEVICE).eval()
                nets[name] = net
            folds.append((fold["scaler"], nets))

        est.encoder_ = bundle.get("encoder")
        est.folds_ = folds
        est.meta_ = bundle["meta"]
        est.threshold_ = float(bundle["threshold"])
        est.feature_names_in_ = np.asarray(selected, dtype=object)
        est.n_features_in_ = p
        est.classes_ = np.array([0, 1])
        return est

    def fit(self, X, y=None):
        # Present only because sklearn's partial_dependence (PDP/ICE) requires it.
        raise NotImplementedError("The Q-SEAL ensemble is pre-trained and cannot be refitted here.")

    def _as_matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.feature_names_in_ if c not in X.columns]
            if missing:
                raise ValueError(f"Missing Q-SEAL features: {missing}")
            X = X[list(self.feature_names_in_)]
        Z = np.asarray(X, dtype=np.float32)
        if Z.ndim == 1:
            Z = Z.reshape(1, -1)
        if Z.shape[1] != self.n_features_in_:
            raise ValueError(f"Q-SEAL expects {self.n_features_in_} features, got {Z.shape[1]}")
        if not np.isfinite(Z).all():
            raise ValueError("Q-SEAL inputs must be finite numbers.")
        return Z

    @torch.inference_mode()
    def _net_probs(self, net: nn.Module, A: np.ndarray) -> np.ndarray:
        chunks = np.array_split(A, max(1, math.ceil(len(A) / _BATCH)))
        return np.concatenate([
            torch.sigmoid(net(torch.as_tensor(c, dtype=torch.float32, device=DEVICE))).cpu().numpy().reshape(-1)
            for c in chunks
        ])

    def base_scores(self, X) -> np.ndarray:
        """Per-architecture malignant probability, each averaged over the five folds."""
        Z = self._as_matrix(X)
        scaled = [(scaler.transform(Z).astype(np.float32), nets) for scaler, nets in self.folds_]
        return np.column_stack([
            np.mean([self._net_probs(nets[name], A) for A, nets in scaled], axis=0)
            for name in NAMES
        ])

    def predict_proba(self, X) -> np.ndarray:
        return self.meta_.predict_proba(self.base_scores(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


def load_qseal_model(path: Path, expected_features: list[str] | None = None) -> QSealEnsemble:
    """Load a Q-SEAL bundle and check its feature order against the API schema."""
    import joblib

    # joblib unpickles arbitrary objects. The file comes only from the operator's
    # own OVARIAN_MODEL_URL, the same trust model as the other model pickles.
    # The bundle pickles its encoder as ``qseal_corrected.Encoder``.
    sys.modules.setdefault("qseal_corrected", sys.modules[__name__])
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "folds" not in bundle or "meta" not in bundle:
        raise ValueError(f"{path} is not a Q-SEAL ensemble bundle")

    model = QSealEnsemble.from_bundle(bundle)
    if expected_features is not None and list(model.feature_names_in_) != list(expected_features):
        raise ValueError(
            f"Q-SEAL bundle feature order {list(model.feature_names_in_)} does not match "
            f"the API feature order {list(expected_features)}"
        )
    logger.info(
        "Loaded Q-SEAL ensemble from %s: %d folds x %d architectures, threshold=%.3f",
        path, len(model.folds_), len(NAMES), model.threshold_,
    )
    return model
