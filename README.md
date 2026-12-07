# Adaptive Spam Email Classifier

A hybrid neural email classification system combining **Hebbian Learning**, **ART1 (Adaptive Resonance Theory) Clustering**, and a **Multi-Layer Perceptron (MLP)** to detect spam emails and adapt dynamically to evolving spam patterns on the **Enron Spam Dataset**.

---

## Architecture & Methodology

1. **Preprocessing (`clean_text`):** Strips HTML markup using `BeautifulSoup`, normalizes text to lowercase alphabetic tokens, and removes English stopwords.
2. **Hebbian Learning (`Hebbian`):** Learns word-to-spam associations using cumulative correlation updates ($W = W + \eta \cdot y \cdot x$, where $y \in \{+1, -1\}$) and normalizes weights to compute a per-email Hebbian score.
3. **ART1 Unsupervised Clustering (`SimpleART1`):** Groups binary bag-of-words email vectors into prototype clusters governed by a tunable vigilance threshold (`vigilance = 0.75`, `max_prototypes = 200`), dynamically spawning new clusters for emerging patterns.
4. **MLP Classification (`MLPClassifier`):** Uses 4,000-dimensional TF-IDF vectors (and hybrid Hebbian + ART1 features in the standalone module) trained with a 64-neuron ReLU hidden layer, Adam optimizer, and early stopping.

---

## Observed Notebook Results (Enron Dataset)

Evaluated on **33,716** emails (`26,972` train / `6,744` test, `80/20` split) in `Adaptive_Spam_Email_Classifier.ipynb`:

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **99.94%** (`0.999407`) |
| **Precision (Ham / Spam)** | `1.00` / `1.00` |
| **Recall (Ham / Spam)** | `1.00` / `1.00` |
| **F1-Score (Ham / Spam)** | `1.00` / `1.00` |
| **Confusion Matrix** | `[[3272, 4], [0, 3468]]` |

---

## Repository Structure

```text
Adaptive-Spam-Email-Classifier/
├── Adaptive_Spam_Email_Classifier.ipynb   # Executed Google Colab notebook (Enron dataset)
├── spam_classifier.py                     # Standalone modular Python implementation + CLI
├── tests/
│   └── test_spam_classifier.py            # Offline unit & integration tests
├── docs/
│   └── Presentation.pptx                  # Project presentation deck
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Notebook (Google Colab / Jupyter)

Open [Adaptive_Spam_Email_Classifier.ipynb](Adaptive_Spam_Email_Classifier.ipynb) (or launch the original [Google Colab Notebook](https://colab.research.google.com/drive/1NhzBiShmZM0X8FBRtus-3djjN44QY2pa)).

### 3. Run Standalone Training CLI

```bash
# Auto-downloads Enron CSV via kagglehub, or pass --csv path/to/enron.csv
python spam_classifier.py --predict "Congratulations! Win free cash prize now"
```

### 4. Run Offline Tests

```bash
pytest -v
```

---

## License

Licensed under the [MIT License](LICENSE).
