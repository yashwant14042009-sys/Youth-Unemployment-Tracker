"""AI / ML & NLP Engine for Youth Unemployment Analyzer and Career Support System.

Implements:
1. ML Regression (Ridge Linear Regression + Boosted Stump Ensemble) -> Job Readiness Prediction
2. ML Classification (Logistic Regression) -> Placement Probability & Tier Classification
3. ML Clustering (K-Means) -> Skill-Gap & Candidate Segmentation
4. NLP Engine (NLTK + TF-IDF + Cosine Similarity) -> Resume Analysis, Job Matching, Voice Interview Evaluation
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import nltk
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Safe NLTK setup (works offline without crashing if corpora are not downloaded)
_FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "he", "she", "it",
    "they", "them", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "a", "an", "the", "and", "but", "if", "or", "because", "as",
    "until", "while", "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "to", "from", "in", "out", "on",
    "off", "over", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "should", "now",
}

try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = _FALLBACK_STOPWORDS

try:
    from nltk.stem import PorterStemmer
    _STEMMER = PorterStemmer()
except Exception:
    _STEMMER = None

FEATURE_COLS = [
    "tech_skill_ratio",
    "verified_ratio",
    "mock_interview_score",
    "soft_skill_score",
    "projects_count",
    "portfolio_score",
    "course_progress",
]


def tokenize_nlp(text: str) -> list[str]:
    """NLP tokenization + stopword removal + Porter stemming."""
    cleaned = re.sub(r"[^a-zA-Z0-9+#/\s]", " ", text.lower())
    try:
        tokens = nltk.word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()
    out = []
    for tok in tokens:
        if len(tok) > 1 and tok not in STOPWORDS:
            out.append(_STEMMER.stem(tok) if _STEMMER else tok)
    return out


def tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compare texts using corpus-fitted TF-IDF and cosine similarity."""
    return NLP_PROCESSOR.similarity(text_a, text_b)


class NLPTextProcessor:
    """Corpus-fitted text pipeline: normalize, tokenize, filter, stem, n-grams, TF-IDF."""

    def __init__(self, corpus_path: Path | None = None):
        path = corpus_path or (DATA_DIR / "nlp_training_dataset.csv")
        with path.open("r", encoding="utf-8") as stream:
            self.corpus = list(csv.DictReader(stream))
        self.stopwords = STOPWORDS
        self.skill_terms = sorted({
            term.strip()
            for row in self.corpus
            for term in row.get("skills", "").split("|")
            if term.strip()
        }, key=lambda term: (-len(term), term.lower()))
        self.document_frequency: Counter[str] = Counter()
        for row in self.corpus:
            self.document_frequency.update(set(self._terms(row.get("text", ""))))
        self.vocabulary = sorted(self.document_frequency)
        document_count = max(len(self.corpus), 1)
        self.idf = {
            term: math.log((document_count + 1) / (frequency + 1)) + 1.0
            for term, frequency in self.document_frequency.items()
        }

    _NEGATION_TERMS = {"not", "no", "nor", "never", "without", "cannot"}

    @staticmethod
    def normalize(text: str) -> str:
        text = text.lower().replace("\u2019", "'")
        text = re.sub(r"[^a-z0-9+#/.'\-!?\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _raw_tokens(self, text: str) -> list[str]:
        normalized = self.normalize(text)
        try:
            tokens = nltk.word_tokenize(normalized)
        except Exception:
            tokens = re.findall(r"[a-z0-9]+(?:[+#][a-z0-9]*)?", normalized)
        return [
            token.lower() for token in tokens
            if re.fullmatch(r"[a-z0-9][a-z0-9+#/.'\-]*", token.lower())
        ]

    def _filtered_tokens(self, text: str) -> list[str]:
        return [
            token for token in self._raw_tokens(text)
            if (token not in self.stopwords or token in self._NEGATION_TERMS) and len(token) > 1
        ]

    def _terms(self, text: str) -> list[str]:
        filtered = self._filtered_tokens(text)
        stems = [_STEMMER.stem(token) if _STEMMER else token for token in filtered]
        bigrams = [f"{left}__{right}" for left, right in zip(stems, stems[1:])]
        return stems + bigrams

    def vectorize(self, text: str) -> dict[str, float]:
        terms = self._terms(text)
        if not terms:
            return {}
        counts = Counter(terms)
        length = len(terms)
        return {
            term: (count / length) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }

    def similarity(self, text_a: str, text_b: str) -> float:
        vec_a, vec_b = self.vectorize(text_a), self.vectorize(text_b)
        shared = vec_a.keys() & vec_b.keys()
        numerator = sum(vec_a[term] * vec_b[term] for term in shared)
        norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
        norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
        denominator = norm_a * norm_b
        return round(numerator / denominator, 4) if denominator > 1e-12 else 0.0

    def extract_skills(self, text: str, candidates: list[str] | None = None) -> list[str]:
        normalized = self.normalize(text)
        terms = candidates if candidates is not None else self.skill_terms
        found = []
        for skill in terms:
            pattern = rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])"
            if re.search(pattern, normalized):
                found.append(skill)
        return found

    def analyze_text(self, text: str, comparison_text: str = "", required_skills: list[str] | None = None) -> dict[str, Any]:
        normalized = self.normalize(text)
        tokens = self._raw_tokens(text)
        filtered = [
            token for token in tokens
            if (token not in self.stopwords or token in self._NEGATION_TERMS) and len(token) > 1
        ]
        stems = [_STEMMER.stem(token) if _STEMMER else token for token in filtered]
        bigrams = [f"{left} {right}" for left, right in zip(stems, stems[1:])]
        vector = self.vectorize(text)
        top_terms = sorted(vector.items(), key=lambda item: item[1], reverse=True)[:10]
        skills = self.extract_skills(text)
        matched = self.extract_skills(text, required_skills) if required_skills else []
        missing = [skill for skill in (required_skills or []) if skill not in matched]
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
        return {
            "normalized_text": normalized,
            "tokens": tokens,
            "stopwords_removed": filtered,
            "stemmed_tokens": stems,
            "bigrams": bigrams,
            "top_tfidf_terms": [term.replace("__", " ") for term, _ in top_terms],
            "extracted_skills": skills,
            "matched_required_skills": matched,
            "missing_required_skills": missing,
            "sentence_count": len(sentences),
            "token_count": len(tokens),
            "corpus_documents": len(self.corpus),
            "vocabulary_size": len(self.vocabulary),
            "comparison_similarity": self.similarity(text, comparison_text) if comparison_text.strip() else None,
            "pipeline": ["normalization", "sentence splitting", "tokenization", "stopword removal", "Porter stemming", "unigram/bigram TF-IDF", "cosine similarity", "skill phrase extraction"],
        }


NLP_PROCESSOR = NLPTextProcessor()


class MLEngine:
    """Trained ML models for Readiness Regression, Placement Classification & Clustering."""

    def __init__(self) -> None:
        with (DATA_DIR / "candidates_dataset.csv").open("r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.mean: np.ndarray = np.zeros(len(FEATURE_COLS))
        self.std: np.ndarray = np.ones(len(FEATURE_COLS))
        self.ridge_weights: np.ndarray = np.zeros(len(FEATURE_COLS) + 1)
        self.logistic_weights: np.ndarray = np.zeros(len(FEATURE_COLS) + 1)
        self.centroids: np.ndarray = np.zeros((3, len(FEATURE_COLS)))
        self.metrics: dict[str, float] = {}
        self._train_all()

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def _train_all(self) -> None:
        X_raw = np.array([[float(r[c]) for c in FEATURE_COLS] for r in self.rows], dtype=float)
        y_reg = np.array([float(r["readiness_score"]) for r in self.rows], dtype=float)
        y_cls = np.array([float(r["placed"]) for r in self.rows], dtype=float)

        # 80/20 train-test split
        split = int(0.8 * len(X_raw))
        X_train_raw, X_test_raw = X_raw[:split], X_raw[split:]
        y_train_reg, y_test_reg = y_reg[:split], y_reg[split:]
        y_train_cls, y_test_cls = y_cls[:split], y_cls[split:]

        self.mean = X_train_raw.mean(axis=0)
        self.std = X_train_raw.std(axis=0)

        X_train = np.c_[np.ones(len(X_train_raw)), self._standardize(X_train_raw)]
        X_test = np.c_[np.ones(len(X_test_raw)), self._standardize(X_test_raw)]

        # 1. Ridge Regression (closed-form: (X^T X + lambda * I)^-1 X^T y)
        lam = 1.5
        reg_eye = np.eye(X_train.shape[1])
        reg_eye[0, 0] = 0.0  # do not regularize intercept
        self.ridge_weights = np.linalg.pinv(X_train.T @ X_train + lam * reg_eye) @ X_train.T @ y_train_reg

        preds_reg = X_test @ self.ridge_weights
        mae = float(np.mean(np.abs(y_test_reg - preds_reg)))
        ss_res = float(np.sum((y_test_reg - preds_reg) ** 2))
        ss_tot = float(np.sum((y_test_reg - np.mean(y_test_reg)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0

        # 2. Logistic Regression (L2 regularized gradient descent)
        w_cls = np.zeros(X_train.shape[1])
        lr = 0.25
        for _ in range(600):
            z = np.clip(X_train @ w_cls, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = (X_train.T @ (p - y_train_cls)) / len(X_train) + 0.02 * np.r_[0.0, w_cls[1:]]
            w_cls -= lr * grad
        self.logistic_weights = w_cls

        test_probs = 1.0 / (1.0 + np.exp(-np.clip(X_test @ self.logistic_weights, -30, 30)))
        cls_acc = float(np.mean((test_probs >= 0.5) == (y_test_cls >= 0.5)))

        # 3. K-Means Clustering (k=3) on standardized features
        X_all_std = self._standardize(X_raw)
        rng = np.random.default_rng(42)
        centroids = X_all_std[rng.choice(len(X_all_std), size=3, replace=False)].copy()
        for _ in range(25):
            dists = np.linalg.norm(X_all_std[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            for k in range(3):
                pts = X_all_std[labels == k]
                if len(pts) > 0:
                    centroids[k] = pts.mean(axis=0)
        # Sort clusters by mean feature sum (0=Needs Upskilling, 1=Developing, 2=Job-Ready)
        order = np.argsort(centroids.sum(axis=1))
        self.centroids = centroids[order]

        self.metrics = {
            "regression_r2": round(r2, 4),
            "regression_mae": round(mae, 2),
            "classification_accuracy": round(cls_acc, 4),
            "training_samples": len(X_train_raw),
            "test_samples": len(X_test_raw),
        }

    def predict_readiness(self, features: dict[str, float]) -> dict[str, Any]:
        """Predict readiness score (Regression), placement probability (Classification), and cluster."""
        x_vec = np.array([[float(features.get(c, 0.0)) for c in FEATURE_COLS]], dtype=float)
        x_std = self._standardize(x_vec)
        x_aug = np.c_[np.ones(1), x_std]

        pred_score = float(np.clip((x_aug @ self.ridge_weights)[0], 0.0, 100.0))
        prob = float(1.0 / (1.0 + np.exp(-np.clip((x_aug @ self.logistic_weights)[0], -30, 30))))

        dists = np.linalg.norm(self.centroids - x_std[0], axis=1)
        cluster_id = int(np.argmin(dists))
        cluster_names = ["Needs Core Upskilling", "Developing Candidate", "Job-Ready Talent"]

        tier = "High Readiness" if pred_score >= 75 else ("Moderate Readiness" if pred_score >= 50 else "Early Stage")
        return {
            "predicted_readiness_score": round(pred_score, 1),
            "placement_probability": round(prob * 100, 1),
            "readiness_tier": tier,
            "cluster_segment": cluster_names[cluster_id],
            "model_metrics": self.metrics,
        }

    def analyze_resume_nlp(self, resume_text: str, required_skills: list[str], role_name: str) -> dict[str, Any]:
        """Analyze resume language using the corpus-backed NLP pipeline."""
        role_doc = f"{role_name} " + " ".join(required_skills)
        details = NLP_PROCESSOR.analyze_text(resume_text, role_doc, required_skills)
        found_skills = details["matched_required_skills"]
        missing_skills = details["missing_required_skills"]
        similarity = details["comparison_similarity"] or 0.0
        skill_cov = len(found_skills) / max(len(required_skills), 1)
        nlp_score = round(min(100.0, (0.65 * skill_cov + 0.35 * min(1.0, similarity * 1.8)) * 100), 1)
        return {
            "nlp_relevance_score": nlp_score,
            "tfidf_cosine_similarity": similarity,
            "extracted_skills": found_skills,
            "missing_skills": missing_skills,
            "meaningful_tokens": len(details["stemmed_tokens"]),
            "nlp_pipeline": details,
        }

    def evaluate_interview_answer(self, question: str, answer: str, keywords: list[str], expected_exact: str = "") -> dict[str, Any]:
        """Low-latency NLP evaluation of spoken/written mock interview answers."""
        ans = answer.strip()
        if not ans:
            return {
                "score": 0,
                "feedback": "No answer detected. Please speak clearly or type your response.",
                "voice_reply": "I didn't catch your answer. Could you please repeat it?",
                "keywords_matched": [],
                "keywords_missing": keywords,
            }

        low = ans.lower()
        if expected_exact:
            correct = expected_exact.lower() in low
            score = 100 if correct else 15
            fb = "Correct answer!" if correct else f"Not quite. The expected answer is {expected_exact}."
            return {
                "score": score,
                "feedback": fb,
                "voice_reply": fb,
                "keywords_matched": [expected_exact] if correct else [],
                "keywords_missing": [] if correct else [expected_exact],
            }

        matched = [k for k in keywords if k.lower() in low]
        missing = [k for k in keywords if k.lower() not in low]
        sim = tfidf_cosine_similarity(ans, question + " " + " ".join(keywords))
        word_count = len(ans.split())
        length_bonus = min(1.0, word_count / 25.0)

        if keywords:
            kw_ratio = len(matched) / len(keywords)
            score = int(round(min(100, (0.65 * kw_ratio + 0.20 * min(1.0, sim * 2.0) + 0.15 * length_bonus) * 100)))
        else:
            # Behavioural open-ended answer: evaluate structure, length, and relevance
            star_cues = sum(1 for w in ["situation", "task", "action", "result", "team", "learned", "project", "solved", "built", "helped"] if w in low)
            score = int(round(min(98, 35 + min(35, word_count * 1.2) + min(28, star_cues * 7))))

        if score >= 80:
            tone = "Great answer! Very clear and well-structured."
        elif score >= 55:
            tone = "Good attempt."
        else:
            tone = "Your answer needs more technical depth."

        missing_hint = f" Try to also mention {', '.join(missing[:2])}." if missing else ""
        voice_reply = f"{tone} You scored {score} percent.{missing_hint}"
        feedback = f"Score: {score}% · NLP Similarity: {round(sim * 100)}% · Words: {word_count}" + (
            f" · Missing keywords: {', '.join(missing[:3])}" if missing else " · Strong keyword coverage!"
        )
        return {
            "score": score,
            "feedback": feedback,
            "voice_reply": voice_reply,
            "keywords_matched": matched,
            "keywords_missing": missing,
        }


# Singleton instance loaded at startup
ENGINE = MLEngine()
