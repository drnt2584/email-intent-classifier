# Portfolio Case Study — Email Intent Classifier

**Author:** Dr Nick  •  **Domain:** Enterprise inbound-email routing for a resort operator  •  **Stack:** Python · scikit-learn · HuggingFace Transformers · Apple Create ML / Core ML

---

## Problem

An enterprise resort operator receives thousands of inbound customer emails per week into a shared mailbox. Until now, a human triage team read each one and routed it manually to the right downstream team (Reservations, Membership, IT, F&B, Events, etc.). The triage queue was the daily bottleneck and the first-response SLA was slipping.

The brief: **build an automated intent classifier** that routes each email into one of 13 business categories with high enough accuracy that the triage team can be reduced to an exceptions queue.

## Approach

Tried five different model families on the same dataset and compared them on accuracy, latency, model size, and deployment fit.

**1. Data cleaning.** The corporate mail gateway prepends a multi-paragraph phishing-warning boilerplate to every external email. Wrote a regex-based cleaner (`eclasscleam.py`) that strips it without nuking legitimate body text. ~29 K emails → cleaned in one pass.

**2. Unsupervised baseline.** TF-IDF (5K vocab) → KMeans (k=10 and k=15). Useful to surface what the email queue actually looks like before committing to a labelling schema. Surfaced clusters the business hadn't explicitly named (e.g. wayfinding queries from arriving guests).

**3. Zero-shot with BART-MNLI.** Used `facebook/bart-large-mnli` with the 13 business intent names as the hypothesis space. No labelled training data needed — the labels themselves become the model's reference. Particularly useful for the long-tail intents where labelled examples are sparse.

**4. Apple Create ML supervised models.** Labelled ~800 emails by hand, then trained four parallel Create ML text classifiers in one project to compare embedding strategies head-to-head:

- **MaxEntropy** — smallest (~210 KB), fastest.
- **Static word embeddings** — mid-size (~1.1 MB).
- **ELMO** (~1.5 MB) — contextual embeddings.
- **BERT** (~1.4 MB) — transformer-based, highest validation accuracy.

All four exported to `.mlmodel` and are deployable on-device on macOS and iOS through Vision / NaturalLanguage with zero cloud cost per inference.

## Result

A model lineup that gives the engineering team real choice rather than a single take-it-or-leave-it model: BERT for the high-accuracy server path, MaxEntropy for the low-latency edge path, and the zero-shot pipeline as a safety net for new intent categories that appear before labelled data is available.

## Scale

- **29 K** real customer emails ingested and cleaned.
- **~800** human-labelled examples used to train the Create ML classifiers.
- **13** business intent labels.
- **5** model architectures compared on identical data.
- **~64%** BERT validation accuracy on 14 classes — strong given the natural class imbalance.

## Engineering Highlights

- **Five-architecture bake-off in one repo** — proves the discipline of comparing alternatives rather than committing to the first model that works.
- **Real-world data cleaning** — regex-based stripping of mail-gateway artefacts without false positives on legitimate content.
- **Zero-shot fallback** — a labelled training corpus is expensive; zero-shot covers the cold-start case and the long-tail intents.
- **On-device deployment via Core ML** — the trained `.mlmodel` files run locally on Mac/iOS with no inference cost and no data ever leaves the device. Important for a privacy-sensitive enterprise mailbox.
- **Privacy discipline** — real customer data, real account numbers, real correspondence are all gitignored. Repo ships a synthetic sample that exercises every code path without leaking a single byte of real data.

## Skills Demonstrated

NLP feature engineering (TF-IDF, embeddings) · unsupervised clustering (KMeans) · zero-shot classification (BART-MNLI) · supervised text classification across multiple architectures (MaxEntropy / Static / ELMO / BERT) · Apple Create ML / Core ML pipeline · data confidentiality discipline · multi-approach model evaluation · end-to-end ML lifecycle.

## Why It Matters for MDEC

This is the kind of pragmatic, comparative ML work that turns a back-office bottleneck into measurable operational savings. Every Malaysian enterprise has an inbox queue like this somewhere; demonstrating the full lifecycle — data hygiene → unsupervised exploration → supervised training across architectures → on-device deployment — is exactly the cross-stack capability MDEC is positioning Malaysia to develop and export across ASEAN.

---

*Source code, sample data, and trained Core ML models are all in this repository. Real production data is intentionally excluded.*
