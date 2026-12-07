"""Offline unit and integration tests for Adaptive Spam Email Classifier."""
import numpy as np

from spam_classifier import AdaptiveSpamClassifier, Hebbian, SimpleART1, clean_text


def test_clean_text_strips_html_and_stopwords():
    raw = "<html><body><h1>WIN a FREE Prize!!</h1> Visit http://example.com 123</body></html>"
    cleaned = clean_text(raw, stop_words={"a"})
    assert "<html>" not in cleaned
    assert "win" in cleaned
    assert "free" in cleaned
    assert "123" not in cleaned


def test_hebbian_separates_spam_and_ham_tokens():
    # Feature 0 = "lottery", Feature 1 = "meeting"
    X = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float64)
    y = np.array([1, 1, 0, 0])
    hebb = Hebbian(vocab_size=2, eta=0.1)
    hebb.train(X, y)
    scores = hebb.score(np.array([[1, 0], [0, 1]], dtype=np.float64))
    assert scores[0] > 0
    assert scores[1] < 0


def test_simple_art1_creates_clusters_under_vigilance():
    art = SimpleART1(vigilance=0.8, max_prototypes=10)
    X = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
        ],
        dtype=np.uint8,
    )
    ids = art.fit(X)
    assert ids[0] == ids[1]
    assert ids[2] != ids[0]
    assert len(art.prototypes) == 2


def test_adaptive_spam_classifier_end_to_end():
    spam_samples = [
        "URGENT win free cash prize click link claim lottery now",
        "Congratulations winner claim your free bonus gift voucher today",
        "Limited time offer earn instant money discount pharmacy deal",
        "Exclusive free crypto investment double profit guaranteed click here",
        "Claim free reward gift card urgent verification required now",
        "Hot deal free cash lottery ticket winner bonus offer",
    ] * 4
    ham_samples = [
        "Hi team please review the quarterly project status report tomorrow",
        "Lunch meeting scheduled at noon in conference room B",
        "Attached are the lecture notes and homework assignment for Friday",
        "Can we sync on the sprint pull request after standup",
        "Mom asked if you will be home for dinner on Sunday",
        "Please find the invoice and budget spreadsheet attached below",
    ] * 4

    texts = spam_samples + ham_samples
    labels = [1] * len(spam_samples) + [0] * len(ham_samples)

    clf = AdaptiveSpamClassifier(
        max_tfidf_features=500,
        max_binary_features=500,
        max_iter=600,
        early_stopping=False,
        random_state=42,
    )
    clf.fit(texts, labels)

    assert clf.predict_email("Congratulations! Claim your free lottery prize cash now") == "SPAM"
    assert clf.predict_email("Please review the attached sprint report before tomorrow meeting") == "HAM"
