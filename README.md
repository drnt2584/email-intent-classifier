<p align="center">
  <img src="docs/banner.svg" alt="Email Intent Classifier — 13 intents, 5 model architectures" width="100%">
</p>

# Email Intent Classifier

Routes an enterprise's inbound customer emails into **13 actionable business intents** (room booking, cancellation, password reset, complimentary stay, wayfinding, etc.). Solved five different ways — TF-IDF + KMeans (unsupervised), BART-large-MNLI zero-shot, and four Apple **Create ML** text classifier architectures (BERT, ELMO, MaxEntropy, Static embeddings) — so accuracy, latency, and deployment trade-offs can be compared head-to-head.

Built on ~29 K real enterprise emails from a resort operator. The real data is kept out of this repo for confidentiality; a synthetic sample (`sample_data/`) ships in its place so every script runs out-of-the-box.

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Five-model comparison architecture" width="100%">
</p>

## What's Inside

| File | Purpose |
|---|---|
| `eclasscleam.py` | Strips phishing-warning boilerplate the corporate mail gateway prepends, then runs TF-IDF + KMeans (k=10) as a first-pass clustering baseline. |
| `emailclass.py` | TF-IDF + KMeans (k=15) on the already-cleaned dataset. |
| `zeroshot.py` | Uses **facebook/bart-large-mnli** zero-shot classification to label each email with one of 13 business intents — no training required. |
| `models/` | Four trained Core ML text classifiers (`bert`, `elmo`, `static`, `maxentrop`) exported from Apple Create ML. Drop-in for any macOS / iOS app via Vision. |
| `generate_sample_data.py` | Deterministic generator (seed 42) for `sample_data/sample_emails.csv` (~78 rows, 13 intents). |
| `sample_data/` | Synthetic emails — same schema as the real data, no PII, safe to publish. |

## The 13 Intents

```
Vendor proposal              Hotel Room Booking Enquiry    Membership Related Enquiry
Follow up Status             Free Complimentary Room       Wayfinding
Request Password Reset       Booking Cancellation          Unclassified
Account Login                Resort Amenities Enquiry
Attractions Enquiry          Event Facilities Inquiry
```

## The Five Approaches

| # | Approach | When it wins |
|---|---|---|
| 1 | **TF-IDF + KMeans (k=10/15)** | Zero labels needed. Great for surfacing latent themes before you commit to a labelling schema. |
| 2 | **BART-large-MNLI zero-shot** | You have labels but no training data. Just feed the label names as hypotheses. |
| 3 | **Create ML — MaxEntropy** | Smallest model (~210 KB). Fastest inference. Production-friendly for high-volume routing. |
| 4 | **Create ML — Static embeddings** | Mid-size (~1.1 MB). Good baseline for context-light texts. |
| 5 | **Create ML — ELMO / BERT** | Largest (~1.4 MB each). Best accuracy on context-heavy, ambiguous emails. |

The Create ML projects were trained on the same ~800-row labelled subset; BERT achieved ~64% validation accuracy on 14 classes — a strong baseline given the natural class imbalance in inbound enterprise email.

## Quick Start

```bash
git clone https://github.com/drnt2584/email-intent-classifier.git
cd email-intent-classifier

# 1. Set up Python env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate (or regenerate) the synthetic sample
python generate_sample_data.py

# 3. Run any of the three classifiers
python eclasscleam.py     # cleans + KMeans (k=10)
python emailclass.py      # KMeans (k=15)
python zeroshot.py        # BART zero-shot (downloads model on first run)
```

Each script writes its labelled output as a CSV in the working directory.

## Using the Core ML Models

The `.mlmodel` files in `models/` are self-contained Apple Core ML text classifiers. Add them to an Xcode project and use Vision / NaturalLanguage to classify text on-device:

```swift
let model = try MLModel(contentsOf: URL(fileURLWithPath: "bert.mlmodel"))
// ...wire up via NLModel or directly via Vision text classification.
```

---

## Privacy & Data

The original ~29 K-email dataset contains real customer email addresses, real member account numbers, and real correspondence with the resort operator. It is **explicitly listed in `.gitignore`** and never committed. The Create ML project folders (`MyTextClassifier.mlproj/`, `genmclass.mlproj/`) are also gitignored because they reference local paths to the real CSVs. Only the trained `.mlmodel` weights — which contain no raw training data — are shipped.

See [`PORTFOLIO.md`](./PORTFOLIO.md) for the recruiter-facing case study.
