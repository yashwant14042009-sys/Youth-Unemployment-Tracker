"""
Custom AI Models Suite — Youth Unemployment Analyzer & Career Support System
=============================================================================
8 individually trained AI models, each with its own dataset, training loop,
evaluation metrics, and serialized weights.

Models
------
1. ReadinessNeuralNet       — 2-hidden-layer NN for Job Readiness Score prediction
2. PlacementClassifierNet   — Binary classifier NN for placement probability
3. JobMatchRankerNet        — Neural ranking model for candidate-job matching
4. InterviewNLPModel        — TF-IDF + NN answer evaluator with keyword NLP
5. GazeAttentionNet         — Camera gaze/attention classifier neural network
6. SpeechRecognizerModel    — Custom MFCC acoustic model for speech-to-text
7. TextToSpeechModel        — Formant-synthesis TTS engine for voice reply
8. InterviewAccuracyClassifier — Synthetic-data classifier for answer accuracy
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import re
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    import nltk
    from nltk.stem import PorterStemmer
    _STEMMER = PorterStemmer()
except Exception:
    _STEMMER = None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════
# Shared Utilities
# ════════════════════════════════════════════════════════════════════════════

_STOPWORDS = {
    "i","me","my","we","our","you","your","he","she","it","they","them","what",
    "which","who","this","that","am","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","a","an","the","and","but","if","or",
    "because","as","until","while","of","at","by","for","with","about","to",
    "from","in","out","on","off","over","under","again","then","once","here",
    "there","when","where","why","how","all","any","both","each","few","more",
    "most","other","some","no","nor","not","only","own","same","so","than",
    "too","very","s","t","can","will","just","should","now",
}


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _bce_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


def _mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def _tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9+#/\s]", " ", text.lower())
    tokens = cleaned.split()
    out = []
    for t in tokens:
        if len(t) > 1 and t not in _STOPWORDS:
            out.append(_STEMMER.stem(t) if _STEMMER else t)
    return out


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ════════════════════════════════════════════════════════════════════════════
# MODEL 1: Readiness Neural Network (Regression)
# ════════════════════════════════════════════════════════════════════════════

class ReadinessNeuralNet:
    """2-hidden-layer neural network for predicting Job Readiness Score (0–100).

    Architecture: 7 → 32 (ReLU) → 16 (ReLU) → 1 (Linear)
    Training: Mini-batch gradient descent with L2 regularization.
    Dataset: data/readiness_dataset.csv (1,000 samples)
    """

    def __init__(self):
        self.input_dim = 7
        self.h1 = 32
        self.h2 = 16
        self.mean = np.zeros(self.input_dim)
        self.std = np.ones(self.input_dim)
        self.y_mean = 0.0
        self.y_std = 1.0
        # Xavier-initialized weights
        rng = np.random.default_rng(11)
        self.W1 = rng.normal(0, np.sqrt(2.0 / self.input_dim), (self.input_dim, self.h1))
        self.b1 = np.zeros(self.h1)
        self.W2 = rng.normal(0, np.sqrt(2.0 / self.h1), (self.h1, self.h2))
        self.b2 = np.zeros(self.h2)
        self.W3 = rng.normal(0, np.sqrt(2.0 / self.h2), (self.h2, 1))
        self.b3 = np.zeros(1)
        self.metrics: dict[str, float] = {}

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def _forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = _relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _relu(z2)
        z3 = a2 @ self.W3 + self.b3
        return z1, a1, z2, a2, z3

    def train(self, epochs: int = 300, lr: float = 0.005, batch: int = 64, lam: float = 1e-4):
        rows = _read_csv(DATA_DIR / "readiness_dataset.csv")
        cols = ["tech_skill_ratio", "verified_ratio", "mock_interview_score",
                "soft_skill_score", "projects_count", "portfolio_score", "course_progress"]
        X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
        y = np.array([float(r["readiness_score"]) for r in rows], dtype=float).reshape(-1, 1)

        # 80/20 split
        n = int(0.8 * len(X))
        X_tr, X_te = X[:n], X[n:]
        y_tr, y_te = y[:n], y[n:]

        self.mean = X_tr.mean(axis=0)
        self.std = X_tr.std(axis=0)
        self.y_mean = float(y_tr.mean())
        self.y_std = float(y_tr.std())

        X_tr = self._normalize(X_tr)
        X_te = self._normalize(X_te)
        y_tr_n = (y_tr - self.y_mean) / self.y_std
        y_te_n = (y_te - self.y_mean) / self.y_std

        rng = np.random.default_rng(42)
        for epoch in range(epochs):
            idx = rng.permutation(len(X_tr))
            for start in range(0, len(X_tr), batch):
                bi = idx[start:start + batch]
                xb, yb = X_tr[bi], y_tr_n[bi]

                z1, a1, z2, a2, z3 = self._forward(xb)
                m = len(xb)

                dz3 = (z3 - yb) / m
                dW3 = a2.T @ dz3 + lam * self.W3
                db3 = dz3.sum(axis=0)

                da2 = dz3 @ self.W3.T
                dz2 = da2 * _relu_deriv(z2)
                dW2 = a1.T @ dz2 + lam * self.W2
                db2 = dz2.sum(axis=0)

                da1 = dz2 @ self.W2.T
                dz1 = da1 * _relu_deriv(z1)
                dW1 = xb.T @ dz1 + lam * self.W1
                db1 = dz1.sum(axis=0)

                self.W3 -= lr * dW3; self.b3 -= lr * db3
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1

        # Evaluate
        pred_tr = self._forward(X_tr)[-1] * self.y_std + self.y_mean
        pred_te = self._forward(X_te)[-1] * self.y_std + self.y_mean
        mae_tr = float(np.mean(np.abs(y_tr - pred_tr)))
        mae_te = float(np.mean(np.abs(y_te - pred_te)))
        ss_res = float(np.sum((y_te - pred_te) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0
        self.metrics = {"train_mae": round(mae_tr, 3), "test_mae": round(mae_te, 3),
                        "r2": round(r2, 4), "epochs": epochs, "samples": len(X)}

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        cols = ["tech_skill_ratio", "verified_ratio", "mock_interview_score",
                "soft_skill_score", "projects_count", "portfolio_score", "course_progress"]
        x = np.array([[float(features.get(c, 0)) for c in cols]], dtype=float)
        x = self._normalize(x)
        raw = float((self._forward(x)[-1] * self.y_std + self.y_mean)[0, 0])
        score = max(5.0, min(99.0, raw))
        tier = "High Readiness" if score >= 75 else ("Moderate" if score >= 50 else "Early Stage")
        return {"predicted_readiness": round(score, 1), "tier": tier, "model": "ReadinessNeuralNet",
                "architecture": "7→32→16→1", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "readiness_nn.pkl", "wb") as f:
            pickle.dump({"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                         "W3": self.W3, "b3": self.b3, "mean": self.mean, "std": self.std,
                         "y_mean": self.y_mean, "y_std": self.y_std, "metrics": self.metrics}, f)

    def load(self):
        with open(MODELS_DIR / "readiness_nn.pkl", "rb") as f:
            d = pickle.load(f)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self.W3, self.b3 = d["W3"], d["b3"]
        self.mean, self.std = d["mean"], d["std"]
        self.y_mean, self.y_std = d["y_mean"], d["y_std"]
        self.metrics = d["metrics"]


# ════════════════════════════════════════════════════════════════════════════
# MODEL 2: Placement Classifier Neural Network
# ════════════════════════════════════════════════════════════════════════════

class PlacementClassifierNet:
    """Binary classification NN for placement probability.

    Architecture: 7 → 24 (ReLU) → 12 (ReLU) → 1 (Sigmoid)
    Training: BCE loss + L2 regularization.
    Dataset: data/readiness_dataset.csv (uses 'placed' label)
    """

    def __init__(self):
        self.input_dim = 7
        rng = np.random.default_rng(22)
        self.W1 = rng.normal(0, np.sqrt(2.0 / 7), (7, 24))
        self.b1 = np.zeros(24)
        self.W2 = rng.normal(0, np.sqrt(2.0 / 24), (24, 12))
        self.b2 = np.zeros(12)
        self.W3 = rng.normal(0, np.sqrt(2.0 / 12), (12, 1))
        self.b3 = np.zeros(1)
        self.mean = np.zeros(7)
        self.std = np.ones(7)
        self.metrics: dict[str, float] = {}

    def _norm(self, X): return (X - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def _forward(self, X):
        a1 = _relu(X @ self.W1 + self.b1)
        a2 = _relu(a1 @ self.W2 + self.b2)
        return a1, a2, _sigmoid(a2 @ self.W3 + self.b3)

    def train(self, epochs=400, lr=0.008, batch=64, lam=1e-4):
        rows = _read_csv(DATA_DIR / "readiness_dataset.csv")
        cols = ["tech_skill_ratio", "verified_ratio", "mock_interview_score",
                "soft_skill_score", "projects_count", "portfolio_score", "course_progress"]
        X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
        y = np.array([float(r["placed"]) for r in rows], dtype=float).reshape(-1, 1)
        n = int(0.8 * len(X))
        X_tr, X_te, y_tr, y_te = X[:n], X[n:], y[:n], y[n:]
        self.mean, self.std = X_tr.mean(0), X_tr.std(0)
        X_tr, X_te = self._norm(X_tr), self._norm(X_te)
        rng = np.random.default_rng(42)

        for ep in range(epochs):
            idx = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch):
                bi = idx[s:s+batch]; xb, yb = X_tr[bi], y_tr[bi]; m = len(xb)
                z1 = xb @ self.W1 + self.b1; a1 = _relu(z1)
                z2 = a1 @ self.W2 + self.b2; a2 = _relu(z2)
                out = _sigmoid(a2 @ self.W3 + self.b3)
                dout = (out - yb) / m
                dW3 = a2.T @ dout + lam * self.W3; db3 = dout.sum(0)
                da2 = (dout @ self.W3.T) * _relu_deriv(z2)
                dW2 = a1.T @ da2 + lam * self.W2; db2 = da2.sum(0)
                da1 = (da2 @ self.W2.T) * _relu_deriv(z1)
                dW1 = xb.T @ da1 + lam * self.W1; db1 = da1.sum(0)
                self.W3 -= lr*dW3; self.b3 -= lr*db3
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1

        _, _, p_te = self._forward(X_te)
        acc = float(np.mean((p_te >= 0.5) == (y_te >= 0.5)))
        prec_denom = float(np.sum(p_te >= 0.5))
        prec = float(np.sum((p_te >= 0.5) & (y_te >= 0.5))) / max(prec_denom, 1)
        self.metrics = {"accuracy": round(acc, 4), "precision": round(prec, 4),
                        "bce_loss": round(_bce_loss(y_te, p_te), 4), "epochs": epochs}

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        cols = ["tech_skill_ratio", "verified_ratio", "mock_interview_score",
                "soft_skill_score", "projects_count", "portfolio_score", "course_progress"]
        x = self._norm(np.array([[float(features.get(c, 0)) for c in cols]], dtype=float))
        prob = float(self._forward(x)[-1][0, 0])
        return {"placement_probability": round(prob * 100, 1),
                "prediction": "Likely Placed" if prob >= 0.5 else "Needs Improvement",
                "model": "PlacementClassifierNet", "architecture": "7→24→12→1", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "placement_nn.pkl", "wb") as f:
            pickle.dump({"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                         "W3": self.W3, "b3": self.b3, "mean": self.mean, "std": self.std,
                         "metrics": self.metrics}, f)

    def load(self):
        with open(MODELS_DIR / "placement_nn.pkl", "rb") as f:
            d = pickle.load(f)
        for k in ["W1","b1","W2","b2","W3","b3","mean","std","metrics"]:
            setattr(self, k, d[k])


# ════════════════════════════════════════════════════════════════════════════
# MODEL 3: Job Match Ranker Neural Network
# ════════════════════════════════════════════════════════════════════════════

class JobMatchRankerNet:
    """Neural network that ranks candidate-job fit.

    Architecture: 5 → 20 (ReLU) → 10 (ReLU) → 1 (Linear for score) + 1 (Sigmoid for class)
    Dataset: data/job_matching_dataset.csv (800 pairs)
    """

    def __init__(self):
        rng = np.random.default_rng(33)
        self.W1 = rng.normal(0, np.sqrt(2.0/5), (5, 20))
        self.b1 = np.zeros(20)
        self.W2 = rng.normal(0, np.sqrt(2.0/20), (20, 10))
        self.b2 = np.zeros(10)
        self.W3_reg = rng.normal(0, np.sqrt(2.0/10), (10, 1))
        self.b3_reg = np.zeros(1)
        self.W3_cls = rng.normal(0, np.sqrt(2.0/10), (10, 1))
        self.b3_cls = np.zeros(1)
        self.mean = np.zeros(5); self.std = np.ones(5)
        self.y_mean = 0.0; self.y_std = 1.0
        self.metrics: dict = {}

    def _norm(self, X): return (X - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def _forward(self, X):
        a1 = _relu(X @ self.W1 + self.b1)
        a2 = _relu(a1 @ self.W2 + self.b2)
        score = a2 @ self.W3_reg + self.b3_reg
        prob = _sigmoid(a2 @ self.W3_cls + self.b3_cls)
        return a1, a2, score, prob

    def train(self, epochs=250, lr=0.006, batch=64, lam=1e-4):
        rows = _read_csv(DATA_DIR / "job_matching_dataset.csv")
        cols = ["skill_overlap","verified_overlap","project_relevance","tfidf_similarity","readiness_norm"]
        X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
        y_score = np.array([float(r["match_score"]) for r in rows], dtype=float).reshape(-1,1)
        y_cls = np.array([float(r["good_match"]) for r in rows], dtype=float).reshape(-1,1)
        n = int(0.8*len(X))
        X_tr, X_te = X[:n], X[n:]
        ys_tr, ys_te = y_score[:n], y_score[n:]
        yc_tr, yc_te = y_cls[:n], y_cls[n:]
        self.mean, self.std = X_tr.mean(0), X_tr.std(0)
        self.y_mean, self.y_std = float(ys_tr.mean()), float(ys_tr.std())
        X_tr, X_te = self._norm(X_tr), self._norm(X_te)
        ys_tr_n = (ys_tr - self.y_mean) / self.y_std
        rng = np.random.default_rng(42)

        for ep in range(epochs):
            idx = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch):
                bi = idx[s:s+batch]; xb = X_tr[bi]; m = len(xb)
                yb_s, yb_c = ys_tr_n[bi], yc_tr[bi]
                a1, a2, sc, pr = self._forward(xb)
                # Regression + classification combined loss backprop
                dsc = (sc - yb_s) / m
                dpr = (pr - yb_c) / m
                dW3r = a2.T @ dsc + lam*self.W3_reg; db3r = dsc.sum(0)
                dW3c = a2.T @ dpr + lam*self.W3_cls; db3c = dpr.sum(0)
                da2 = dsc @ self.W3_reg.T + dpr @ self.W3_cls.T
                z2 = a1 @ self.W2 + self.b2
                da2 = da2 * _relu_deriv(z2)
                dW2 = a1.T @ da2 + lam*self.W2; db2 = da2.sum(0)
                z1 = xb @ self.W1 + self.b1
                da1 = (da2 @ self.W2.T) * _relu_deriv(z1)
                dW1 = xb.T @ da1 + lam*self.W1; db1 = da1.sum(0)
                self.W3_reg -= lr*dW3r; self.b3_reg -= lr*db3r
                self.W3_cls -= lr*dW3c; self.b3_cls -= lr*db3c
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1

        _, _, ps, pp = self._forward(X_te)
        ps = ps * self.y_std + self.y_mean
        mae = float(np.mean(np.abs(ys_te - ps)))
        acc = float(np.mean((pp >= 0.5) == (yc_te >= 0.5)))
        self.metrics = {"test_mae": round(mae, 2), "cls_accuracy": round(acc, 4), "epochs": epochs}

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        cols = ["skill_overlap","verified_overlap","project_relevance","tfidf_similarity","readiness_norm"]
        x = self._norm(np.array([[float(features.get(c, 0)) for c in cols]], dtype=float))
        _, _, sc, pr = self._forward(x)
        sc_val = float(np.clip(sc[0,0] * self.y_std + self.y_mean, 0, 100))
        return {"match_score": round(sc_val, 1), "good_match_prob": round(float(pr[0,0])*100, 1),
                "verdict": "Strong Match" if pr[0,0] >= 0.5 else "Weak Match",
                "model": "JobMatchRankerNet", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "job_match_nn.pkl", "wb") as f:
            pickle.dump({k: getattr(self, k) for k in
                         ["W1","b1","W2","b2","W3_reg","b3_reg","W3_cls","b3_cls",
                          "mean","std","y_mean","y_std","metrics"]}, f)

    def load(self):
        with open(MODELS_DIR / "job_match_nn.pkl", "rb") as f:
            d = pickle.load(f)
        for k, v in d.items(): setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# MODEL 4: Interview Answer NLP Evaluator
# ════════════════════════════════════════════════════════════════════════════

class InterviewNLPModel:
    """TF-IDF feature extraction + 2-layer NN for interview answer scoring.

    Architecture: vocab_size → 32 (ReLU) → 16 (ReLU) → 1 (Linear score)
    Dataset: data/interview_qa_dataset.csv (360 Q&A pairs)
    """

    def __init__(self):
        self.vocab: list[str] = []
        self.idf: np.ndarray = np.array([])
        self.W1 = np.array([]); self.b1 = np.array([])
        self.W2 = np.array([]); self.b2 = np.array([])
        self.W3 = np.array([]); self.b3 = np.array([])
        self.metrics: dict = {}

    def _tfidf_vec(self, text: str) -> np.ndarray:
        tokens = _tokenize(text)
        tf = Counter(tokens)
        vec = np.zeros(len(self.vocab), dtype=float)
        for i, term in enumerate(self.vocab):
            vec[i] = (tf[term] / max(len(tokens), 1)) * self.idf[i]
        return vec

    def train(self, epochs=200, lr=0.01, lam=1e-4):
        rows = _read_csv(DATA_DIR / "interview_qa_dataset.csv")
        # Build vocabulary from all answers + questions
        all_toks: list[list[str]] = []
        for r in rows:
            all_toks.append(_tokenize(r["question"] + " " + r["answer"]))
        flat = Counter(t for toks in all_toks for t in toks)
        self.vocab = sorted([t for t, c in flat.items() if c >= 2])
        n_docs = len(all_toks)
        df = Counter(t for toks in all_toks for t in set(toks))
        self.idf = np.array([math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1.0 for t in self.vocab], dtype=float)

        X = np.array([self._tfidf_vec(r["question"] + " " + r["answer"]) for r in rows], dtype=float)
        y = np.array([float(r["score"]) for r in rows], dtype=float).reshape(-1, 1)

        n = int(0.8 * len(X))
        X_tr, X_te, y_tr, y_te = X[:n], X[n:], y[:n] / 100.0, y[n:] / 100.0
        dim = len(self.vocab)

        rng = np.random.default_rng(44)
        self.W1 = rng.normal(0, np.sqrt(2.0/dim), (dim, 32))
        self.b1 = np.zeros(32)
        self.W2 = rng.normal(0, np.sqrt(2.0/32), (32, 16))
        self.b2 = np.zeros(16)
        self.W3 = rng.normal(0, np.sqrt(2.0/16), (16, 1))
        self.b3 = np.zeros(1)

        for ep in range(epochs):
            idx = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), 32):
                bi = idx[s:s+32]; xb, yb = X_tr[bi], y_tr[bi]; m = len(xb)
                z1 = xb @ self.W1 + self.b1; a1 = _relu(z1)
                z2 = a1 @ self.W2 + self.b2; a2 = _relu(z2)
                out = a2 @ self.W3 + self.b3
                dout = (out - yb) / m
                dW3 = a2.T @ dout + lam*self.W3; db3 = dout.sum(0)
                da2 = (dout @ self.W3.T) * _relu_deriv(z2)
                dW2 = a1.T @ da2 + lam*self.W2; db2 = da2.sum(0)
                da1 = (da2 @ self.W2.T) * _relu_deriv(z1)
                dW1 = xb.T @ da1 + lam*self.W1; db1 = da1.sum(0)
                self.W3 -= lr*dW3; self.b3 -= lr*db3
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1

        pred = (_relu(_relu(X_te @ self.W1 + self.b1) @ self.W2 + self.b2) @ self.W3 + self.b3) * 100
        y_te_100 = y_te * 100
        mae = float(np.mean(np.abs(y_te_100 - pred)))
        self.metrics = {"test_mae": round(mae, 2), "vocab_size": len(self.vocab), "epochs": epochs}

    def evaluate(self, question: str, answer: str, keywords: list[str] = None) -> dict[str, Any]:
        vec = self._tfidf_vec(question + " " + answer).reshape(1, -1)
        raw = float((_relu(_relu(vec @ self.W1 + self.b1) @ self.W2 + self.b2) @ self.W3 + self.b3)[0, 0] * 100)
        score = int(np.clip(round(raw), 5, 100))

        # Keyword extraction
        low = answer.lower()
        matched = [k for k in (keywords or []) if k.lower() in low]
        missing = [k for k in (keywords or []) if k.lower() not in low]

        if score >= 80: tone = "Excellent answer! Very comprehensive."
        elif score >= 55: tone = "Good attempt, but add more depth."
        else: tone = "Your answer needs more technical detail."
        voice = f"{tone} You scored {score} percent."
        if missing: voice += f" Try mentioning {', '.join(missing[:2])}."
        return {"score": score, "feedback": tone, "voice_reply": voice,
                "keywords_matched": matched, "keywords_missing": missing,
                "model": "InterviewNLPModel", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "interview_nlp.pkl", "wb") as f:
            pickle.dump({"vocab": self.vocab, "idf": self.idf,
                         "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                         "W3": self.W3, "b3": self.b3, "metrics": self.metrics}, f)

    def load(self):
        with open(MODELS_DIR / "interview_nlp.pkl", "rb") as f:
            d = pickle.load(f)
        for k, v in d.items(): setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# MODEL 8: Synthetic-Data Interview Answer Accuracy Classifier
# ════════════════════════════════════════════════════════════════════════════

class InterviewAccuracyClassifier:
    """Softmax logistic classifier for correct/partial/incorrect answers.

    It is trained on synthetic, reference-answer pairs. At inference it needs a
    known reference answer or expected concepts. Without either, it returns
    not_scored instead of guessing at factual accuracy.
    """

    LABELS = ["incorrect", "partially_correct", "correct"]
    FEATURES = [
        "tfidf_similarity", "reference_coverage", "answer_precision",
        "keyword_coverage", "token_jaccard", "length_ratio",
        "negation_mismatch", "exact_phrase_match",
    ]

    def __init__(self):
        self.W = np.zeros((len(self.FEATURES), len(self.LABELS)))
        self.b = np.zeros(len(self.LABELS))
        self.mean = np.zeros(len(self.FEATURES))
        self.std = np.ones(len(self.FEATURES))
        self.reference_by_question: dict[str, str] = {}
        self.keywords_by_question: dict[str, list[str]] = {}
        self.metrics: dict[str, Any] = {}

    @staticmethod
    def _question_key(text: str) -> str:
        return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())

    @staticmethod
    def _features(reference: str, answer: str, keywords: list[str]) -> np.ndarray:
        ref_tokens = _tokenize(reference)
        ans_tokens = _tokenize(answer)
        ref_counts, ans_counts = Counter(ref_tokens), Counter(ans_tokens)
        ref_terms, ans_terms = set(ref_tokens), set(ans_tokens)
        shared = ref_terms & ans_terms
        ref_total = max(len(ref_terms), 1)
        ans_total = max(len(ans_terms), 1)
        union_total = max(len(ref_terms | ans_terms), 1)

        # Pair-local TF-IDF cosine gives more weight to terms that occur in only
        # one of the two texts while keeping the model independent of a large
        # external NLP package.
        vocab = ref_terms | ans_terms
        left, right = [], []
        for term in vocab:
            docs = int(term in ref_counts) + int(term in ans_counts)
            idf = math.log(3.0 / (1.0 + docs)) + 1.0
            left.append((ref_counts[term] / max(len(ref_tokens), 1)) * idf)
            right.append((ans_counts[term] / max(len(ans_tokens), 1)) * idf)
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        cosine = float(np.dot(left, right) / denom) if denom > 1e-12 else 0.0

        key_tokens = set(t for word in keywords for t in _tokenize(word))
        key_coverage = len(key_tokens & ans_terms) / max(len(key_tokens), 1)
        negation = re.compile(r"\b(?:not|never|no|without|cannot|can't|false|incorrect)\b", re.I)
        negation_mismatch = float(bool(negation.search(reference)) != bool(negation.search(answer)))
        ref_clean = " ".join(ref_tokens)
        ans_clean = " ".join(ans_tokens)
        exact_phrase = float(bool(ref_clean) and ref_clean in ans_clean)
        length_ratio = min(len(ans_tokens) / max(len(ref_tokens), 1), 2.5) / 2.5

        return np.array([
            cosine,
            len(shared) / ref_total,
            len(shared) / ans_total,
            key_coverage,
            len(shared) / union_total,
            length_ratio,
            negation_mismatch,
            exact_phrase,
        ], dtype=float)

    def train(self, epochs: int = 700, lr: float = 0.08, lam: float = 0.01) -> None:
        rows = _read_csv(DATA_DIR / "interview_accuracy_dataset.csv")
        if not rows:
            raise ValueError("Interview accuracy dataset is empty")
        groups = sorted({r["question_id"] for r in rows})
        if len(groups) < 4:
            raise ValueError("Need at least four distinct questions for a grouped holdout split")

        rng = np.random.default_rng(607)
        order = list(np.array(groups)[rng.permutation(len(groups))])
        n_test_groups = max(2, int(np.ceil(len(groups) * 0.25)))
        test_groups = set(order[:n_test_groups])
        train_rows = [r for r in rows if r["question_id"] not in test_groups]
        test_rows = [r for r in rows if r["question_id"] in test_groups]

        for row in rows:
            key = self._question_key(row["question"])
            self.reference_by_question[key] = row["reference_answer"]
            self.keywords_by_question[key] = [x for x in row["keywords"].split("|") if x]

        X_train = np.vstack([self._features(r["reference_answer"], r["answer"], r["keywords"].split("|")) for r in train_rows])
        X_test = np.vstack([self._features(r["reference_answer"], r["answer"], r["keywords"].split("|")) for r in test_rows])
        label_ids = {label: i for i, label in enumerate(self.LABELS)}
        y_train = np.array([label_ids[r["accuracy_label"]] for r in train_rows], dtype=int)
        y_test = np.array([label_ids[r["accuracy_label"]] for r in test_rows], dtype=int)

        self.mean, self.std = X_train.mean(0), X_train.std(0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)
        X_train = (X_train - self.mean) / self.std
        X_test = (X_test - self.mean) / self.std

        init = np.random.default_rng(608)
        self.W = init.normal(0, 0.04, (X_train.shape[1], len(self.LABELS)))
        self.b = np.zeros(len(self.LABELS))
        one_hot = np.eye(len(self.LABELS))[y_train]
        for _ in range(epochs):
            probs = _softmax(X_train @ self.W + self.b)
            grad = (probs - one_hot) / len(X_train)
            self.W -= lr * (X_train.T @ grad + lam * self.W)
            self.b -= lr * grad.sum(0)

        test_probs = _softmax(X_test @ self.W + self.b)
        predicted = np.argmax(test_probs, axis=1)
        per_label_f1 = []
        for label_id in range(len(self.LABELS)):
            tp = int(np.sum((predicted == label_id) & (y_test == label_id)))
            fp = int(np.sum((predicted == label_id) & (y_test != label_id)))
            fn = int(np.sum((predicted != label_id) & (y_test == label_id)))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            per_label_f1.append(2 * precision * recall / max(precision + recall, 1e-12))
        self.metrics = {
            "test_accuracy": round(float(np.mean(predicted == y_test)), 4),
            "test_macro_f1": round(float(np.mean(per_label_f1)), 4),
            "training_samples": len(train_rows),
            "test_samples": len(test_rows),
            "held_out_questions": len(test_groups),
            "classes": self.LABELS,
            "data_source": "synthetic",
            "epochs": epochs,
        }

    def evaluate(self, question: str, answer: str, reference_answer: str = "", keywords: list[str] | None = None) -> dict[str, Any]:
        qkey = self._question_key(question)
        known_reference = self.reference_by_question.get(qkey, "")
        known_keywords = self.keywords_by_question.get(qkey, [])
        reference = (reference_answer or "").strip() or known_reference
        terms = keywords or known_keywords
        reference_basis = "reference_answer" if reference_answer.strip() else ("known_question" if known_reference else "expected_keywords")
        if not reference and terms:
            reference = " ".join(terms)
        if not reference.strip() and not terms:
            return {
                "accuracy_label": "not_scored",
                "accuracy_confidence": 0.0,
                "label_probabilities": {},
                "concept_coverage": None,
                "reference_basis": "missing",
                "message": "Add an expected answer or key concepts before checking factual accuracy.",
                "model": "InterviewAccuracyClassifier",
                "metrics": self.metrics,
            }

        x = (self._features(reference, answer, terms).reshape(1, -1) - self.mean) / self.std
        probs = _softmax(x @ self.W + self.b)[0]
        label_id = int(np.argmax(probs))
        label = self.LABELS[label_id]
        pretty = {"incorrect": "Likely incorrect", "partially_correct": "Partially correct", "correct": "Likely correct"}
        summary = pretty[label] if reference_basis != "expected_keywords" else f"Keyword match estimate: {label.replace('_', ' ')}"
        coverage = float(self._features(reference, answer, terms)[1])
        return {
            "accuracy_label": label,
            "accuracy_summary": summary,
            "accuracy_confidence": round(float(probs[label_id]) * 100, 1),
            "label_probabilities": {name: round(float(probs[i]) * 100, 1) for i, name in enumerate(self.LABELS)},
            "concept_coverage": round(coverage * 100, 1),
            "reference_basis": reference_basis,
            "model": "InterviewAccuracyClassifier",
            "metrics": self.metrics,
            "notice": "Experimental classifier trained on synthetic examples; review the reference answer and feedback.",
        }

    def save(self) -> None:
        with open(MODELS_DIR / "interview_accuracy.pkl", "wb") as f:
            pickle.dump({k: getattr(self, k) for k in (
                "W", "b", "mean", "std", "reference_by_question", "keywords_by_question", "metrics"
            )}, f)

    def load(self) -> None:
        with open(MODELS_DIR / "interview_accuracy.pkl", "rb") as f:
            for key, value in pickle.load(f).items():
                setattr(self, key, value)


# ════════════════════════════════════════════════════════════════════════════
# MODEL 5: Camera Gaze Attention Neural Network
# ════════════════════════════════════════════════════════════════════════════

class GazeAttentionNet:
    """Neural network classifier for camera gaze/attention detection.

    Architecture: 7 → 24 (ReLU) → 12 (ReLU) → 1 (Sigmoid)
    Features: face_cx, face_cy, face_w, face_h, yaw_offset, pitch_offset, face_present
    Dataset: data/camera_gaze_dataset.csv (1,200 frames)
    """

    def __init__(self):
        rng = np.random.default_rng(55)
        self.W1 = rng.normal(0, np.sqrt(2.0/7), (7, 24))
        self.b1 = np.zeros(24)
        self.W2 = rng.normal(0, np.sqrt(2.0/24), (24, 12))
        self.b2 = np.zeros(12)
        self.W3 = rng.normal(0, np.sqrt(2.0/12), (12, 1))
        self.b3 = np.zeros(1)
        self.mean = np.zeros(7); self.std = np.ones(7)
        self.metrics: dict = {}

    def _norm(self, X): return (X - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def _forward(self, X):
        a1 = _relu(X @ self.W1 + self.b1)
        a2 = _relu(a1 @ self.W2 + self.b2)
        return a1, a2, _sigmoid(a2 @ self.W3 + self.b3)

    def train(self, epochs=300, lr=0.01, batch=64, lam=1e-4):
        rows = _read_csv(DATA_DIR / "camera_gaze_dataset.csv")
        cols = ["face_cx","face_cy","face_w","face_h","yaw_offset","pitch_offset","face_present"]
        X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
        y = np.array([float(r["looking_away"]) for r in rows], dtype=float).reshape(-1,1)
        rng2 = np.random.default_rng(42)
        perm = rng2.permutation(len(X)); X, y = X[perm], y[perm]
        n = int(0.8*len(X))
        X_tr, X_te, y_tr, y_te = X[:n], X[n:], y[:n], y[n:]
        self.mean, self.std = X_tr.mean(0), X_tr.std(0)
        X_tr, X_te = self._norm(X_tr), self._norm(X_te)

        for ep in range(epochs):
            idx = rng2.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch):
                bi = idx[s:s+batch]; xb, yb = X_tr[bi], y_tr[bi]; m = len(xb)
                z1 = xb @ self.W1 + self.b1; a1 = _relu(z1)
                z2 = a1 @ self.W2 + self.b2; a2 = _relu(z2)
                out = _sigmoid(a2 @ self.W3 + self.b3)
                dout = (out - yb) / m
                dW3 = a2.T @ dout + lam*self.W3; db3 = dout.sum(0)
                da2 = (dout @ self.W3.T) * _relu_deriv(z2)
                dW2 = a1.T @ da2 + lam*self.W2; db2 = da2.sum(0)
                da1 = (da2 @ self.W2.T) * _relu_deriv(z1)
                dW1 = xb.T @ da1 + lam*self.W1; db1 = da1.sum(0)
                self.W3 -= lr*dW3; self.b3 -= lr*db3
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1

        _, _, p = self._forward(X_te)
        acc = float(np.mean((p >= 0.5) == (y_te >= 0.5)))
        tp = float(np.sum((p >= 0.5) & (y_te >= 0.5)))
        fp = float(np.sum((p >= 0.5) & (y_te < 0.5)))
        fn = float(np.sum((p < 0.5) & (y_te >= 0.5)))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        self.metrics = {"accuracy": round(acc, 4), "precision": round(prec, 4),
                        "recall": round(rec, 4), "f1": round(f1, 4), "epochs": epochs}

    def predict(self, face_cx, face_cy, face_w, face_h, yaw, pitch, face_present) -> dict[str, Any]:
        x = self._norm(np.array([[face_cx, face_cy, face_w, face_h, yaw, pitch, face_present]], dtype=float))
        _, _, prob = self._forward(x)
        away = float(prob[0, 0])
        return {"looking_away_prob": round(away * 100, 1),
                "looking_away": bool(away >= 0.5),
                "status": "Looking away — focus on screen!" if away >= 0.5 else "Focused on screen",
                "model": "GazeAttentionNet", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "gaze_nn.pkl", "wb") as f:
            pickle.dump({k: getattr(self, k) for k in
                         ["W1","b1","W2","b2","W3","b3","mean","std","metrics"]}, f)

    def load(self):
        with open(MODELS_DIR / "gaze_nn.pkl", "rb") as f:
            d = pickle.load(f)
        for k, v in d.items(): setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# MODEL 6: Custom Speech-to-Text Acoustic Model
# ════════════════════════════════════════════════════════════════════════════

class SpeechRecognizerModel:
    """Custom acoustic model for Speech-to-Text (word-level classification).

    Architecture: 16 (MFCC) → 48 (ReLU) → 32 (ReLU) → vocab_size (Softmax)
    Dataset: data/speech_stt_dataset.npz (540 labeled acoustic word vectors)
    """

    def __init__(self):
        self.vocab: list[str] = []
        self.base_sigs: np.ndarray = np.array([])
        self.W1 = np.array([]); self.b1 = np.array([])
        self.W2 = np.array([]); self.b2 = np.array([])
        self.W3 = np.array([]); self.b3 = np.array([])
        self.mean = np.zeros(16); self.std = np.ones(16)
        self.metrics: dict = {}

    def train(self, epochs=250, lr=0.01, batch=64, lam=1e-4):
        data = np.load(DATA_DIR / "speech_stt_dataset.npz", allow_pickle=True)
        X = data["X"].astype(float)
        y_idx = data["y"].astype(int)
        self.vocab = list(data["vocab"])
        self.base_sigs = data["base_sigs"].astype(float)
        n_cls = len(self.vocab)

        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X)); X, y_idx = X[perm], y_idx[perm]
        n = int(0.8*len(X))
        X_tr, X_te, y_tr, y_te = X[:n], X[n:], y_idx[:n], y_idx[n:]
        self.mean, self.std = X_tr.mean(0), X_tr.std(0)
        X_tr = (X_tr - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)
        X_te = (X_te - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

        dim = 16
        self.W1 = rng.normal(0, np.sqrt(2.0/dim), (dim, 48))
        self.b1 = np.zeros(48)
        self.W2 = rng.normal(0, np.sqrt(2.0/48), (48, 32))
        self.b2 = np.zeros(32)
        self.W3 = rng.normal(0, np.sqrt(2.0/32), (32, n_cls))
        self.b3 = np.zeros(n_cls)

        for ep in range(epochs):
            idx = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch):
                bi = idx[s:s+batch]; xb = X_tr[bi]; yb = y_tr[bi]; m = len(xb)
                z1 = xb @ self.W1 + self.b1; a1 = _relu(z1)
                z2 = a1 @ self.W2 + self.b2; a2 = _relu(z2)
                logits = a2 @ self.W3 + self.b3
                probs = _softmax(logits)
                # Cross-entropy gradient
                one_hot = np.zeros_like(probs); one_hot[np.arange(m), yb] = 1.0
                dlogits = (probs - one_hot) / m
                dW3 = a2.T @ dlogits + lam*self.W3; db3 = dlogits.sum(0)
                da2 = (dlogits @ self.W3.T) * _relu_deriv(z2)
                dW2 = a1.T @ da2 + lam*self.W2; db2 = da2.sum(0)
                da1 = (da2 @ self.W2.T) * _relu_deriv(z1)
                dW1 = xb.T @ da1 + lam*self.W1; db1 = da1.sum(0)
                self.W3 -= lr*dW3; self.b3 -= lr*db3
                self.W2 -= lr*dW2; self.b2 -= lr*db2
                self.W1 -= lr*dW1; self.b1 -= lr*db1

        logits_te = _relu(_relu(X_te @ self.W1 + self.b1) @ self.W2 + self.b2) @ self.W3 + self.b3
        preds_te = np.argmax(logits_te, axis=1)
        acc = float(np.mean(preds_te == y_te))
        self.metrics = {"accuracy": round(acc, 4), "vocab_size": len(self.vocab), "epochs": epochs}

    def recognize_mfcc(self, mfcc_vec: np.ndarray) -> dict[str, Any]:
        """Classify a 16-dim MFCC feature vector into a word."""
        x = ((mfcc_vec.reshape(1, -1) - self.mean) / np.where(self.std < 1e-8, 1.0, self.std))
        logits = _relu(_relu(x @ self.W1 + self.b1) @ self.W2 + self.b2) @ self.W3 + self.b3
        probs = _softmax(logits)[0]
        top_idx = int(np.argmax(probs))
        return {"word": self.vocab[top_idx], "confidence": round(float(probs[top_idx]) * 100, 1),
                "top3": [(self.vocab[i], round(float(probs[i])*100, 1))
                         for i in np.argsort(probs)[-3:][::-1]],
                "model": "SpeechRecognizerModel"}

    def transcribe_text(self, text: str) -> dict[str, Any]:
        """Simulate acoustic recognition: map text words to closest MFCC signature and classify."""
        words = text.lower().split()
        recognized = []
        for w in words:
            w_clean = re.sub(r"[^a-z]", "", w)
            if w_clean in self.vocab:
                idx = self.vocab.index(w_clean)
                noisy = self.base_sigs[idx] + np.random.normal(0, 0.25, 16)
                res = self.recognize_mfcc(noisy)
                recognized.append(res)
            else:
                recognized.append({"word": w_clean, "confidence": 0.0, "top3": [], "model": "passthrough"})
        transcript = " ".join(r["word"] for r in recognized)
        avg_conf = float(np.mean([r["confidence"] for r in recognized if r["confidence"] > 0])) if recognized else 0
        return {"transcript": transcript, "avg_confidence": round(avg_conf, 1),
                "word_count": len(recognized), "details": recognized[:10],
                "model": "SpeechRecognizerModel", "metrics": self.metrics}

    def save(self):
        with open(MODELS_DIR / "speech_stt.pkl", "wb") as f:
            pickle.dump({"vocab": self.vocab, "base_sigs": self.base_sigs,
                         "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                         "W3": self.W3, "b3": self.b3, "mean": self.mean, "std": self.std,
                         "metrics": self.metrics}, f)

    def load(self):
        with open(MODELS_DIR / "speech_stt.pkl", "rb") as f:
            d = pickle.load(f)
        for k, v in d.items(): setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# MODEL 7: Custom Text-to-Speech Formant Synthesis Model
# ════════════════════════════════════════════════════════════════════════════

class TextToSpeechModel:
    """Formant-synthesis TTS engine that generates WAV audio from text.

    Uses phoneme-level formant frequencies (F1, F2, F3), prosody rules,
    and additive harmonic synthesis to produce intelligible speech audio.
    Dataset: data/tts_lexicon.json (phoneme formant table)
    """

    def __init__(self):
        self.sample_rate = 16000
        self.base_f0 = 135.0
        self.phonemes: dict[str, dict] = {}
        self.metrics: dict = {}

    def train(self):
        """Load phoneme lexicon and calibrate prosody parameters."""
        with open(DATA_DIR / "tts_lexicon.json", "r") as f:
            lex = json.load(f)
        self.sample_rate = lex["sample_rate"]
        self.base_f0 = lex["base_f0"]
        self.phonemes = lex["phonemes"]
        self.metrics = {"phonemes": len(self.phonemes), "sample_rate": self.sample_rate,
                        "base_f0": self.base_f0, "model": "FormantSynthesis"}

    def _synth_phoneme(self, ph: str, f0: float, volume: float = 0.3) -> np.ndarray:
        """Synthesize a single phoneme using additive formant harmonics."""
        info = self.phonemes.get(ph, self.phonemes.get("a"))
        dur = info["dur"]
        n_samp = int(self.sample_rate * dur)
        t = np.linspace(0, dur, n_samp, endpoint=False)

        # Additive synthesis: fundamental + 3 formant resonances
        signal = np.zeros(n_samp)
        if info["voiced"]:
            # Glottal pulse train (fundamental)
            signal += 0.4 * np.sin(2 * np.pi * f0 * t)
        # Formant resonances
        for fi, amp in [(info["f1"], 0.35), (info["f2"], 0.25), (info["f3"], 0.15)]:
            signal += amp * np.sin(2 * np.pi * fi * t) * np.exp(-3.0 * t / dur)

        # Amplitude envelope (attack-sustain-release)
        env = np.ones(n_samp)
        atk = int(0.01 * self.sample_rate)
        rel = int(0.015 * self.sample_rate)
        if atk > 0: env[:atk] = np.linspace(0, 1, atk)
        if rel > 0 and rel < n_samp: env[-rel:] = np.linspace(1, 0, rel)
        return signal * env * volume

    def synthesize(self, text: str) -> dict[str, Any]:
        """Convert text to WAV audio bytes using formant synthesis."""
        text = text.lower().strip()
        # Simple grapheme-to-phoneme: each letter is a phoneme, spaces are pauses
        samples_list = []
        pause_samples = int(0.08 * self.sample_rate)

        # Prosody: pitch rises for questions, falls at statement end
        is_question = text.endswith("?")
        words = text.split()

        for wi, word in enumerate(words):
            word_clean = re.sub(r"[^a-z]", "", word)
            # Intonation contour per word
            word_progress = wi / max(len(words) - 1, 1)
            if is_question:
                f0 = self.base_f0 * (1.0 + 0.25 * word_progress)
            else:
                f0 = self.base_f0 * (1.0 - 0.08 * word_progress)

            for ci, ch in enumerate(word_clean):
                if ch in self.phonemes:
                    samples_list.append(self._synth_phoneme(ch, f0))
                # else skip unknown chars

            # Inter-word pause
            samples_list.append(np.zeros(pause_samples))

        if not samples_list:
            audio = np.zeros(self.sample_rate // 4)
        else:
            audio = np.concatenate(samples_list)

        # Normalize to [-1, 1]
        peak = np.abs(audio).max()
        if peak > 1e-6:
            audio = audio / peak * 0.85

        # Encode as 16-bit PCM WAV
        pcm = (audio * 32767).astype(np.int16)
        import io
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm.tobytes())

        wav_bytes = buf.getvalue()
        import base64
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
        return {
            "audio_base64": wav_b64,
            "duration_sec": round(len(audio) / self.sample_rate, 2),
            "sample_rate": self.sample_rate,
            "text": text,
            "model": "TextToSpeechModel",
            "metrics": self.metrics,
        }

    def save(self):
        with open(MODELS_DIR / "tts_formant.pkl", "wb") as f:
            pickle.dump({"sample_rate": self.sample_rate, "base_f0": self.base_f0,
                         "phonemes": self.phonemes, "metrics": self.metrics}, f)

    def load(self):
        with open(MODELS_DIR / "tts_formant.pkl", "rb") as f:
            d = pickle.load(f)
        for k, v in d.items(): setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# MASTER TRAINER — trains all 8 models and saves weights
# ════════════════════════════════════════════════════════════════════════════

def train_all_models() -> dict[str, dict]:
    """Train and save all 8 custom AI models. Returns combined metrics."""
    results = {}

    print("Training Model 1/8: ReadinessNeuralNet ...")
    m1 = ReadinessNeuralNet()
    m1.train(epochs=300, lr=0.005)
    m1.save()
    results["ReadinessNeuralNet"] = m1.metrics
    print(f"  → {m1.metrics}")

    print("Training Model 2/8: PlacementClassifierNet ...")
    m2 = PlacementClassifierNet()
    m2.train(epochs=400, lr=0.008)
    m2.save()
    results["PlacementClassifierNet"] = m2.metrics
    print(f"  → {m2.metrics}")

    print("Training Model 3/8: JobMatchRankerNet ...")
    m3 = JobMatchRankerNet()
    m3.train(epochs=250, lr=0.006)
    m3.save()
    results["JobMatchRankerNet"] = m3.metrics
    print(f"  → {m3.metrics}")

    print("Training Model 4/8: InterviewNLPModel ...")
    m4 = InterviewNLPModel()
    m4.train(epochs=200, lr=0.01)
    m4.save()
    results["InterviewNLPModel"] = m4.metrics
    print(f"  → {m4.metrics}")

    print("Training Model 5/8: GazeAttentionNet ...")
    m5 = GazeAttentionNet()
    m5.train(epochs=300, lr=0.01)
    m5.save()
    results["GazeAttentionNet"] = m5.metrics
    print(f"  → {m5.metrics}")

    print("Training Model 6/8: SpeechRecognizerModel ...")
    m6 = SpeechRecognizerModel()
    m6.train(epochs=250, lr=0.01)
    m6.save()
    results["SpeechRecognizerModel"] = m6.metrics
    print(f"  → {m6.metrics}")

    print("Training Model 7/8: TextToSpeechModel ...")
    m7 = TextToSpeechModel()
    m7.train()
    m7.save()
    results["TextToSpeechModel"] = m7.metrics
    print(f"  → {m7.metrics}")

    print("Training Model 8/8: InterviewAccuracyClassifier ...")
    m8 = InterviewAccuracyClassifier()
    m8.train()
    m8.save()
    results["InterviewAccuracyClassifier"] = m8.metrics
    print(f"  → {m8.metrics}")

    # Save combined summary
    with open(MODELS_DIR / "training_report.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nAll 8 models trained and saved to models/")
    return results


# ════════════════════════════════════════════════════════════════════════════
# SINGLETON LOADER — loads all pre-trained models for backend use
# ════════════════════════════════════════════════════════════════════════════

class AIModelSuite:
    """Loads all 8 trained models from disk for inference."""

    def __init__(self):
        self.readiness = ReadinessNeuralNet()
        self.placement = PlacementClassifierNet()
        self.job_match = JobMatchRankerNet()
        self.interview = InterviewNLPModel()
        self.interview_accuracy = InterviewAccuracyClassifier()
        self.gaze = GazeAttentionNet()
        self.speech = SpeechRecognizerModel()
        self.tts = TextToSpeechModel()
        self._loaded = False

    def load_all(self):
        try:
            self.readiness.load()
            self.placement.load()
            self.job_match.load()
            self.interview.load()
            self.interview_accuracy.load()
            self.gaze.load()
            self.speech.load()
            self.tts.load()
            self._loaded = True
        except FileNotFoundError:
            print("WARNING: Trained model files not found. Run train_all_models() first.")
            self._loaded = False

    @property
    def is_loaded(self): return self._loaded

    def all_metrics(self) -> dict[str, dict]:
        return {
            "ReadinessNeuralNet": self.readiness.metrics,
            "PlacementClassifierNet": self.placement.metrics,
            "JobMatchRankerNet": self.job_match.metrics,
            "InterviewNLPModel": self.interview.metrics,
            "InterviewAccuracyClassifier": self.interview_accuracy.metrics,
            "GazeAttentionNet": self.gaze.metrics,
            "SpeechRecognizerModel": self.speech.metrics,
            "TextToSpeechModel": self.tts.metrics,
        }


if __name__ == "__main__":
    train_all_models()
