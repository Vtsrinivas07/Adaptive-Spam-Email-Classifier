"""Adaptive Spam Email Classifier combining Hebbian Learning, ART1 Clustering, and MLP."""
from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Dict, Iterable, Optional, Set, Tuple

import nltk
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

_DEFAULT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "you", "your", "this", "or",
}


def get_stopwords(download_if_missing: bool = False) -> Set[str]:
    """Return English stopwords from NLTK, downloading or falling back if offline."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        if download_if_missing:
            try:
                nltk.download("stopwords", quiet=True)
                return set(stopwords.words("english"))
            except Exception:
                pass
        return set(_DEFAULT_STOPWORDS)


def clean_text(text: str, stop_words: Optional[Set[str]] = None) -> str:
    """Strip HTML tags, normalize to lowercase alphabetic tokens, and remove stopwords."""
    if stop_words is None:
        stop_words = get_stopwords(download_if_missing=False)

    plain = BeautifulSoup(str(text), "html.parser").get_text()
    plain = plain.lower()
    plain = re.sub(r"[^a-z\s]", " ", plain)
    tokens = [t for t in plain.split() if t not in stop_words and len(t) > 1]
    return " ".join(tokens)


class Hebbian:
    """Hebbian associative learner computing normalized word-spam correlation weights."""

    def __init__(self, vocab_size: int, eta: float = 0.05) -> None:
        self.w = np.zeros(vocab_size, dtype=np.float64)
        self.eta = eta

    def train(self, X_bin: csr_matrix | np.ndarray, y: np.ndarray) -> None:
        y_signed = np.where(np.asarray(y) == 1, 1.0, -1.0)
        for xi, yi in zip(X_bin, y_signed):
            vec = xi.toarray().flatten() if hasattr(xi, "toarray") else np.asarray(xi).flatten()
            self.w += self.eta * yi * vec
        max_abs = np.max(np.abs(self.w))
        if max_abs > 0:
            self.w = self.w / max_abs

    def score(self, X_bin: csr_matrix | np.ndarray) -> np.ndarray:
        if hasattr(X_bin, "dot"):
            return np.asarray(X_bin.dot(self.w)).flatten()
        return np.asarray(X_bin) @ self.w


class SimpleART1:
    """Adaptive Resonance Theory (ART1) clustering for binary feature vectors."""

    def __init__(self, vigilance: float = 0.75, max_prototypes: int = 200) -> None:
        self.vigilance = vigilance
        self.prototypes: list[np.ndarray] = []
        self.max_prototypes = max_prototypes

    @staticmethod
    def match(x: np.ndarray, p: np.ndarray) -> float:
        denom = float(np.sum(x))
        if denom == 0.0:
            return 0.0
        return float(np.sum(np.logical_and(x, p)) / denom)

    def fit_one(self, x: np.ndarray) -> int:
        x_bin = (np.asarray(x) > 0).astype(np.uint8)
        best_idx = -1
        best_score = -1.0
        for j, p in enumerate(self.prototypes):
            sc = self.match(x_bin, p)
            if sc > best_score:
                best_score = sc
                best_idx = j

        if best_score >= self.vigilance and best_idx >= 0:
            self.prototypes[best_idx] = np.logical_and(self.prototypes[best_idx], x_bin).astype(np.uint8)
            return best_idx

        if len(self.prototypes) < self.max_prototypes:
            self.prototypes.append(x_bin.copy())
            return len(self.prototypes) - 1
        return best_idx if best_idx >= 0 else 0

    def fit(self, X_bin: Iterable[np.ndarray]) -> np.ndarray:
        return np.array([self.fit_one(x) for x in X_bin], dtype=np.int64)

    def predict(self, X_bin: Iterable[np.ndarray], allow_growth: bool = False) -> np.ndarray:
        ids = []
        for x in X_bin:
            x_bin = (np.asarray(x) > 0).astype(np.uint8)
            best_idx = -1
            best_score = -1.0
            for j, p in enumerate(self.prototypes):
                sc = self.match(x_bin, p)
                if sc > best_score:
                    best_score = sc
                    best_idx = j
            if best_score >= self.vigilance and best_idx >= 0:
                ids.append(best_idx)
            elif allow_growth and len(self.prototypes) < self.max_prototypes:
                self.prototypes.append(x_bin.copy())
                ids.append(len(self.prototypes) - 1)
            else:
                ids.append(best_idx if best_idx >= 0 else 0)
        return np.array(ids, dtype=np.int64)


class AdaptiveSpamClassifier:
    """Hybrid Hebbian + ART1 + TF-IDF MLP spam classifier."""

    def __init__(
        self,
        max_tfidf_features: int = 4000,
        max_binary_features: int = 4000,
        vigilance: float = 0.75,
        max_prototypes: int = 200,
        eta: float = 0.05,
        hidden_layer_sizes: Tuple[int, ...] = (64,),
        max_iter: int = 80,
        random_state: int = 42,
        early_stopping: bool = True,
    ) -> None:
        self.stop_words = get_stopwords(download_if_missing=False)
        self.count_vectorizer = CountVectorizer(binary=True, max_features=max_binary_features)
        self.tfidf_vectorizer = TfidfVectorizer(max_features=max_tfidf_features, stop_words="english")
        self.vigilance = vigilance
        self.max_prototypes = max_prototypes
        self.eta = eta
        self.random_state = random_state
        self.hebb: Optional[Hebbian] = None
        self.art = SimpleART1(vigilance=vigilance, max_prototypes=max_prototypes)
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=max_iter,
            early_stopping=early_stopping,
            random_state=random_state,
            verbose=False,
        )

    def _build_features(self, cleaned_texts: list[str], raw_texts: list[str], fit: bool, y: Optional[np.ndarray] = None):
        if fit:
            X_bin = self.count_vectorizer.fit_transform(cleaned_texts)
            X_tfidf = self.tfidf_vectorizer.fit_transform(raw_texts)
            self.hebb = Hebbian(vocab_size=X_bin.shape[1], eta=self.eta)
            if y is not None:
                self.hebb.train(X_bin, y)
            cluster_ids = self.art.fit(X_bin.toarray())
        else:
            if self.hebb is None:
                raise RuntimeError("Classifier must be fitted before calling predict.")
            X_bin = self.count_vectorizer.transform(cleaned_texts)
            X_tfidf = self.tfidf_vectorizer.transform(raw_texts)
            cluster_ids = self.art.predict(X_bin.toarray(), allow_growth=False)

        hebb_scores = self.hebb.score(X_bin).reshape(-1, 1)
        n_clusters = max(1, len(self.art.prototypes))
        art_ohe = np.zeros((len(cleaned_texts), n_clusters), dtype=np.float64)
        for row_idx, cid in enumerate(cluster_ids):
            if 0 <= cid < n_clusters:
                art_ohe[row_idx, cid] = 1.0

        return hstack([X_tfidf, csr_matrix(hebb_scores), csr_matrix(art_ohe)])

    def fit(self, messages: Iterable[str], labels: Iterable[int]) -> "AdaptiveSpamClassifier":
        raw_texts = [str(m) for m in messages]
        y = np.asarray(list(labels), dtype=np.int64)
        cleaned = [clean_text(m, stop_words=self.stop_words) for m in raw_texts]
        X_final = self._build_features(cleaned, raw_texts, fit=True, y=y)
        self.mlp.fit(X_final, y)
        return self

    def predict(self, messages: Iterable[str]) -> np.ndarray:
        raw_texts = [str(m) for m in messages]
        cleaned = [clean_text(m, stop_words=self.stop_words) for m in raw_texts]
        X_final = self._build_features(cleaned, raw_texts, fit=False)
        return self.mlp.predict(X_final)

    def predict_email(self, text: str) -> str:
        pred = int(self.predict([text])[0])
        return "SPAM" if pred == 1 else "HAM"


def load_enron_csv(csv_path: Optional[str] = None) -> pd.DataFrame:
    """Load an Enron spam CSV file locally or via kagglehub."""
    if csv_path is None:
        import kagglehub

        dataset_dir = kagglehub.dataset_download("marcelwiechmann/enron-spam-data")
        csv_files = sorted(glob.glob(os.path.join(dataset_dir, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {dataset_dir}")
        csv_path = csv_files[0]

    df = pd.read_csv(csv_path, encoding="latin-1")
    if "Message" in df.columns and "Spam/Ham" in df.columns:
        df = df.rename(columns={"Message": "message", "Spam/Ham": "label"})
    df = df[["message", "label"]].copy()
    df["message"] = df["message"].fillna("")
    if df["label"].dtype == object:
        df["label_bin"] = (df["label"].astype(str).str.lower() == "spam").astype(int)
    else:
        df["label_bin"] = df["label"].astype(int)
    return df


def run_training(csv_path: Optional[str] = None, sample_text: Optional[str] = None) -> Dict[str, float]:
    """Train the adaptive classifier on Enron CSV data and print evaluation metrics."""
    df = load_enron_csv(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label_bin"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_bin"],
    )

    clf = AdaptiveSpamClassifier()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    print(f"Dataset shape: {df.shape}")
    print(f"Accuracy: {acc:.6f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    if sample_text:
        print(f"\nSample prediction: {clf.predict_email(sample_text)}")
    return {"accuracy": acc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the Adaptive Spam Email Classifier.")
    parser.add_argument("--csv", default=None, help="Path to local Enron CSV (downloads via kagglehub if omitted)")
    parser.add_argument("--predict", default=None, help="Optional raw email text to classify after training")
    args = parser.parse_args()
    run_training(csv_path=args.csv, sample_text=args.predict)
