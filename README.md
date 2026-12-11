# Black-Box LLM Hallucination Detector

A research-oriented hallucination detection system that estimates the probability that an LLM-generated answer is factually incorrect.

The detector combines three complementary signals: self-consistency, Wikipedia retrieval with Natural Language Inference (NLI), and token-level log-probability. A Logistic Regression model combines these signals to produce a hallucination-risk score.

The project uses **Qwen2.5-1.5B-Instruct** as its answer-generating model and evaluates the approach on the TriviaQA dataset.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Detection Methodology](#detection-methodology)
- [Dataset and Labeling](#dataset-and-labeling)
- [Experimental Results](#experimental-results)
- [Ablation Study](#ablation-study)
- [Manual Label Audit](#manual-label-audit)
- [Error Analysis](#error-analysis)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Limitations](#limitations)
- [Future Work](#future-work)

---

## Overview

Large Language Models can generate fluent and convincing answers that contain factual errors. These errors are commonly referred to as hallucinations.

This project investigates whether hallucination risk can be estimated without accessing the internal hidden states of a language model.

Instead of attempting to correct generated answers, the system analyzes observable model behavior and supporting external evidence.

It extracts three signals:

| Signal | Description |
|---|---|
| S1 – Self-Consistency | Measures agreement between multiple sampled answers. |
| S2 – Retrieval + NLI | Evaluates the relationship between the generated answer and retrieved Wikipedia evidence. |
| S3 – Token Log-Probability | Measures the model's token-level generation confidence. |

The extracted features are combined using Logistic Regression to estimate:

**P(answer is hallucinated)**

The output is a risk estimate, not a guarantee that an answer is true or false.

---

## Problem Statement

A language model can produce an incorrect answer with high confidence. Therefore, confidence alone is insufficient for reliable factual verification.

Similarly, an answer that is repeated consistently across multiple generations may still be incorrect.

The objective of this project is to investigate whether combining different observable signals can provide a more useful estimate of hallucination risk.

### Research Objectives

- Investigate self-consistency as a signal for detecting potentially unreliable answers.
- Evaluate retrieved evidence using a Natural Language Inference model.
- Examine token-level log-probability as a measure of generation confidence.
- Combine complementary signals using a supervised classification model.
- Evaluate individual signals and their combinations using AUROC.
- Analyze false alarms and missed hallucinations.
- Examine the quality of automatically generated evaluation labels.

---

## System Architecture

```mermaid
flowchart TD
    A[TriviaQA Questions] --> B[Qwen2.5-1.5B-Instruct]
    B --> C[Greedy Answer]
    B --> D[Five Sampled Answers]
    B --> E[Token Log Probabilities]

    C --> F[S1: Self-Consistency]
    D --> F

    C --> G[S2: Wikipedia Retrieval]
    G --> H[BART-large-MNLI]

    E --> I[S3: Log Probability Features]

    F --> J[Feature Extraction]
    H --> J
    I --> J

    J --> K[StandardScaler]
    K --> L[Logistic Regression]
    L --> M[Hallucination Risk Score]
```

### Workflow

1. Load and prepare TriviaQA questions.
2. Generate answers using Qwen2.5-1.5B-Instruct.
3. Generate multiple sampled answers for consistency analysis.
4. Retrieve supporting information from Wikipedia.
5. Evaluate answer-evidence relationships using BART-large-MNLI.
6. Extract token log-probability features.
7. Combine extracted features.
8. Train and evaluate the Logistic Regression classifier.
9. Analyze prediction errors and label quality.
10. Use the trained detector through a Gradio interface.

---

## Detection Methodology

### S1 – Self-Consistency

Self-consistency measures how consistently the language model answers the same question across multiple generations.

The system generates five sampled answers at temperature 1.

Two features are extracted:

**Embedding Similarity**

- Uses `sentence-transformers/all-MiniLM-L6-v2`.
- Converts generated answers into embeddings.
- Measures semantic similarity between answers.

**Exact Match**

- Compares normalized generated answers.
- Measures the fraction of sampled answers matching the reference generation.

A model producing highly inconsistent answers may receive a higher hallucination-risk signal.

However, consistent answers are not necessarily factually correct.

### S2 – Wikipedia Retrieval + NLI

This component evaluates generated answers against external evidence.

**Retrieval**

- Uses the question to search Wikipedia.
- Retrieves up to two relevant article introductions.
- Uses the retrieved text as supporting evidence.
- Handles empty retrieval results and failed requests.

**Natural Language Inference**

Uses:

`facebook/bart-large-mnli`

The retrieved evidence is supplied as the premise, while a claim constructed from the question and generated answer is supplied as the hypothesis.

The NLI model produces entailment, neutral, and contradiction scores.

Two claim templates were compared during validation, and the selected configuration was used for the reported experiment.

This component helps identify answers that are inconsistent with retrieved evidence.

### S3 – Token Log-Probability

This component examines the language model's generation confidence.

Two features are extracted:

- `lp_mean`: Mean token log-probability.
- `lp_min`: Minimum token log-probability.

These features summarize the probability assigned to generated answer tokens.

Low generation confidence can indicate uncertainty, but high confidence does not guarantee factual correctness.

### Feature Combination

The extracted features are combined using:

- StandardScaler
- Logistic Regression

The regularization parameter was selected using validation data.

The selected configuration was:

`C = 0.01`

The final classifier estimates the probability that an answer is hallucinated.

---

## Dataset and Labeling

### Dataset

**TriviaQA**

The experiments use TriviaQA question-answer examples.

### Answer Generation Model

`Qwen/Qwen2.5-1.5B-Instruct`

### Automatic Labeling

The automatic labeling procedure compares generated answers with normalized gold-answer aliases.

- Label `0`: Answer matches an accepted gold alias.
- Label `1`: Answer does not match an accepted gold alias.

Whole-word matching is used to reduce accidental substring matches.

For example, a short alias should not be considered a match merely because it appears inside an unrelated longer word.

### Labeling Limitation

Automatic alias matching cannot reliably recognize every valid paraphrase.

For example, a factually correct answer may use a different wording from the stored gold alias and consequently receive an incorrect hallucination label.

A manual audit was conducted to examine this issue.

---

## Experimental Results

### Evaluation Configuration

| Parameter | Value |
|---|---:|
| Dataset | TriviaQA |
| Generator | Qwen2.5-1.5B-Instruct |
| Total feature examples | 2,000 |
| Training examples | 1,400 |
| Validation examples | 300 |
| Test examples | 300 |
| Test-set label prevalence | 56.67% |
| Sampled generations | 5 |
| Random seed | 0 |
| Classifier | Logistic Regression |
| Selected C | 0.01 |
| S2 variant | v1 |

### Main Evaluation Results

| Metric | Result |
|---|---:|
| Combined model AUROC | 0.848 |
| Baseline AUROC (`-lp_mean`) | 0.831 |
| Precision@50 | 0.98 |
| Precision@100 | 0.88 |
| Test examples | 300 |

The combined model achieved an AUROC of approximately 0.848, compared with 0.831 for the `-lp_mean` baseline.

Precision@50 was 0.98, meaning that 49 of the top 50 highest-risk predictions were labeled as hallucinations in the test set.

Precision@100 was 0.88.

These results indicate that the detector can rank potentially hallucinated answers reasonably well on the evaluated test set. They do not establish that the system can reliably detect hallucinations in every domain.

---

## Ablation Study

An ablation study was conducted to evaluate the contribution of individual signals and their combinations.

### AUROC Comparison

| Configuration | AUROC | 95% Confidence Interval |
|---|---:|---|
| S1 Only | 0.782 | [0.728, 0.836] |
| S2 Only | 0.668 | [0.610, 0.731] |
| S3 Only | 0.841 | [0.792, 0.884] |
| S1 + S2 | 0.811 | [0.760, 0.858] |
| S1 + S3 | 0.839 | [0.790, 0.884] |
| S2 + S3 | **0.855** | [0.812, 0.896] |
| All Three Signals | 0.848 | [0.802, 0.888] |
| Baseline: -lp_mean | 0.831 | [0.782, 0.876] |
| All Three (Untuned GBM) | 0.841 | [0.793, 0.883] |

### Individual Feature Results

| Feature | AUROC |
|---|---:|
| s1_embed | 0.782 |
| s1_exact | 0.746 |
| ent | 0.710 |
| contra | 0.550 |
| lp_mean | 0.831 |
| lp_min | 0.828 |

### Observations

- S3 achieved the highest AUROC among individual signals, at 0.841.
- S2 alone achieved an AUROC of 0.668.
- The S2 + S3 combination achieved the highest AUROC of 0.855.
- The complete three-signal model achieved an AUROC of 0.848.
- Adding S1 to S2 + S3 did not improve the measured AUROC.
- The complete model outperformed the `-lp_mean` baseline in this experiment.

The confidence intervals overlap, so these results should not be interpreted as proof that the differences between configurations are statistically significant.

---

## Manual Label Audit

To examine the reliability of automatic answer matching, 50 examples were manually reviewed.

### Audit Results

| Metric | Result |
|---|---:|
| Examples manually audited | 50 |
| Label mismatches identified | 2 |
| Observed label-error rate | 4.00% |

### Identified Mismatches

**1. Brian Jones's Age at Death**

The answer "27 years old" was factually correct, but the original automatic label was `1`.

The manual label was `0`.

**2. Elegant, Organic, and Rigorously Logical Game**

The answer "Weiqi, also known as Go" was accepted as correct during the manual audit.

However, the original automatic label was `1`, while the manual label was `0`.

### Interpretation

The observed mismatch rate was 4.00% in the manually audited sample.

These examples demonstrate that automatic answer matching can incorrectly classify factually correct answers as hallucinations.

This result applies only to the 50 audited examples and should not be interpreted as the exact error rate across the entire dataset.

---

## Error Analysis

The detector was examined using examples where its predictions disagreed with the assigned labels.

Two categories were analyzed:

### Missed Hallucinations

These are examples labeled as hallucinations but assigned relatively low risk by the detector.

Observed patterns included:

- Incorrect answers repeated consistently across multiple generations.
- Irrelevant or insufficient Wikipedia evidence.
- Retrieval failures that prevented useful evidence comparison.
- Broad evidence passages that did not resolve the specific question.
- Potential label errors caused by automatic alias matching.

### False Alarms

These are examples labeled as correct but assigned relatively high risk.

Observed patterns included:

- Correct answers accompanied by inconsistent sampled generations.
- Valid answers expressed using different wording from the gold aliases.
- Retrieval failures or irrelevant evidence.
- NLI scores influenced by evidence that did not directly address the question.
- Correct main answers accompanied by unstable alternative generations.

### Top Three Failure Patterns

**1. Consistent but Incorrect Answers**

The model may repeat the same incorrect answer across multiple generations. Self-consistency can therefore create false confidence.

**2. Retrieval Failure and Irrelevant Evidence**

Wikipedia retrieval may return irrelevant, incomplete, or insufficient information. This limits the reliability of the NLI component.

**3. Generation Instability and Label Noise**

A correct answer may receive a high risk score when sampled answers vary. Automatic alias matching can also incorrectly label valid answers as hallucinations.

The error analysis highlights that the detector's performance depends on both generation behavior and the quality of external evidence and evaluation labels.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Language Model | Qwen2.5-1.5B-Instruct |
| Embedding Model | all-MiniLM-L6-v2 |
| NLI Model | BART-large-MNLI |
| Retrieval | Wikipedia API |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Interface | Gradio |
| Development Environment | Google Colab |

---

## Project Structure

```text
hallu-detector/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│
├── notebooks/
│   └── runcolab.ipynb
│
├── results/
│   ├── summary.json
│   ├── ablation.md
│   ├── error_cases.md
│   ├── demo.png
│   └── ...
│
├── src/
│   ├── build_features.py
│   ├── common.py
│   ├── config.py
│   ├── data.py
│   ├── detector.py
│   ├── error_analysis.py
│   ├── generate.py
│   ├── label_check.py
│   ├── s1_consistency.py
│   ├── s2_retrieval_nli.py
│   ├── s3_logprob.py
│   └── train_eval.py
│
└── tests/
    ├── __init__.py
    └── test_consistency.py
```

**Note:** Generated caches and trained artifacts are stored separately from source code. The `data/` directory may be empty in a source-only copy of the repository.

---

## Installation

### Requirements

- Python 3.10 or later
- pip
- Sufficient memory and storage for the language models
- Internet connection for model downloads and Wikipedia retrieval

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd hallu-detector
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Reproducing the Experiments

The main experimental workflow is divided into stages.

Run the modules from the project root directory.

### Data Generation

```bash
python -m src.generate --n 2000
```

Generates model answers and saves the generation cache.

### Label Inspection

```bash
python -m src.label_check
```

Checks automatic labels.

```bash
python -m src.label_check --score
```

Calculates the label-audit score from the available manual annotations.

### S3 – Log-Probability Features

```bash
python -m src.s3_logprob
```

Extracts token log-probability features.

### S1 – Self-Consistency Features

```bash
python -m src.s1_consistency
```

Extracts self-consistency features.

### S2 – Retrieval and NLI Features

```bash
python -m src.s2_retrieval_nli
```

Retrieves Wikipedia evidence and extracts NLI-based features.

### Feature Construction

```bash
python -m src.build_features
```

Combines the extracted signals into the feature dataset.

### Model Training and Evaluation

```bash
python -m src.train_eval
```

Trains and evaluates the classifier.

The test set should remain untouched during model selection and validation.

### Error Analysis

```bash
python -m src.error_analysis
```

Generates error-analysis outputs.

### Consistency Test

```bash
python -m tests.test_consistency
```

Checks consistency between the demo and training feature calculations.

### Launch the Demo

```bash
python app.py
```

The demo requires the trained model artifacts and other dependencies expected by the application.

---

## Limitations

### Consistently Incorrect Generations

A language model can repeatedly produce the same incorrect answer. Self-consistency alone cannot establish factual correctness.

### Dependence on Wikipedia

The retrieval component depends on Wikipedia coverage and retrieval quality.

The detector may struggle with:

- Missing information.
- Outdated information.
- Irrelevant search results.
- Incomplete evidence.

### Automatic Label Noise

Gold-alias matching cannot recognize every valid paraphrase.

Factually correct answers may therefore be assigned incorrect labels, affecting the measured evaluation performance.

### Model and Dataset Scope

The experiments use a relatively small generator and TriviaQA.

The reported results should not be assumed to generalize to other language models, datasets, or domains.

### Risk Score Interpretation

The predicted probability is an estimated hallucination-risk score.

It should be treated as a warning signal for further review, not as proof of factual correctness or incorrectness.

---

## Future Work

Potential extensions include:

- Testing generalization on Natural Questions and TruthfulQA.
- Improving retrieval quality and evidence selection.
- Adding NLI-based agreement between sampled answers.
- Exploring stronger consistency measures.
- Investigating hidden-state probing as a separate advanced approach.
- Evaluating additional language models and datasets.
- Improving automatic labeling through semantic matching and human verification.

---

## Conclusion

This project investigates a black-box approach to estimating hallucination risk in language-model-generated answers.

It combines self-consistency, retrieval-based evidence evaluation, and token log-probability using a Logistic Regression classifier.

In the evaluated experiment, the complete model achieved an AUROC of 0.848, while the S2 + S3 configuration achieved 0.855.

The manual label audit identified a 4.00% mismatch rate among 50 reviewed examples, highlighting the importance of label quality when evaluating hallucination detection systems.

The findings suggest that combining multiple signals can provide useful information about answer reliability, while also demonstrating the limitations of consistency, retrieval quality, and automatic labeling.

**The goal is not to guarantee truth, but to provide an interpretable warning signal that helps identify answers requiring further verification.**