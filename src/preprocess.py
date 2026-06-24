import os
import json
import logging
import numpy as np
import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = "data"
MODEL_DIR = "model"

log = logging.getLogger(__name__)

# Four well-separated news topic categories from the 20 Newsgroups corpus.
# Removing headers/footers/quotes forces the model to learn from article body,
# not newsgroup metadata — closer to real editorial classification.
CATEGORIES = ["sci.space", "rec.sport.hockey", "talk.politics.misc", "comp.graphics"]
LABEL_NAMES = ["Space", "Sports", "Politics", "Technology"]
MAX_FEATURES = 2000


def load_and_split() -> tuple:
    """Fetch 20 Newsgroups train/test splits for the four topic categories.

    Returns (texts_train, texts_test, y_train, y_test, label_names).
    """
    remove = ("headers", "footers", "quotes")
    train_raw = fetch_20newsgroups(subset="train", categories=CATEGORIES, remove=remove)
    test_raw = fetch_20newsgroups(subset="test", categories=CATEGORIES, remove=remove)
    return (
        train_raw.data,
        test_raw.data,
        train_raw.target,
        test_raw.target,
        LABEL_NAMES,
    )


def vectorize(
    texts_train: list[str], texts_test: list[str]
) -> tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """Fit TF-IDF on training texts and transform both splits.

    Returns (X_train, X_test, fitted_vectorizer).
    """
    vec = TfidfVectorizer(max_features=MAX_FEATURES, sublinear_tf=True, min_df=2)
    X_train = vec.fit_transform(texts_train).toarray()
    X_test = vec.transform(texts_test).toarray()
    return X_train, X_test, vec


def run() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    texts_train, texts_test, y_train, y_test, label_names = load_and_split()
    X_train, X_test, vec = vectorize(texts_train, texts_test)

    assert not np.any(np.isnan(X_train)), "NaN values in training data"
    assert not np.any(np.isnan(X_test)), "NaN values in test data"
    assert X_train.shape[1] == MAX_FEATURES, (
        f"Expected {MAX_FEATURES} features, got {X_train.shape[1]}"
    )
    assert len(np.unique(y_train)) == len(CATEGORIES), (
        f"Expected {len(CATEGORIES)} classes, got {len(np.unique(y_train))}"
    )

    np.save(f"{DATA_DIR}/X_train.npy", X_train)
    np.save(f"{DATA_DIR}/X_test.npy", X_test)
    np.save(f"{DATA_DIR}/y_train.npy", y_train)
    np.save(f"{DATA_DIR}/y_test.npy", y_test)

    joblib.dump(vec, f"{MODEL_DIR}/vectorizer.pkl")
    with open(f"{MODEL_DIR}/label_names.json", "w") as f:
        json.dump(label_names, f)
    with open(f"{MODEL_DIR}/feature_names.json", "w") as f:
        json.dump(vec.get_feature_names_out().tolist(), f)

    log.info(
        "Preprocessed: %d train, %d test | %d TF-IDF features | %d classes | labels: %s",
        X_train.shape[0],
        X_test.shape[0],
        X_train.shape[1],
        len(CATEGORIES),
        label_names,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s  %(message)s")
    run()
