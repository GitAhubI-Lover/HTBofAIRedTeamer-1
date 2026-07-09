# IMDB Sentiment Classifier

**English** | [中文 README](README-ZH.md)

Binary sentiment classification for movie reviews (positive / negative), built with **scikit-learn** as part of a hands-on ML security learning path.

The pipeline uses **TF-IDF + Logistic Regression**, trained on the public [Stanford IMDB dataset](https://huggingface.co/datasets/stanfordnlp/imdb) and serialized as a single `joblib` file for deployment or evaluation.

## Features

- Downloads data from **Hugging Face Hub** (no bundled dataset in the repo)
- Trains on **raw review text** (HTML tags such as `<br />` are preserved)
- Exports a standard sklearn `Pipeline` with steps named `vectorizer` and `classifier`
- Optional upload to an HTTP evaluation server

## Project structure

```
imdb-sentiment-classifier/
├── train.py                  # Download, train, evaluate, upload
├── IMDB-dataset-train.ipynb  # Jupyter notebook version
├── requirements.txt
├── README.md
├── README-ZH.md
├── .gitignore
└── skills_assessment_data/   # Created at runtime (train.json, test.json)
```

## Requirements

- Python 3.10+
- See `requirements.txt`

```bash
pip install -r requirements.txt
```

## Quick start

### 1. Download the dataset

Data is fetched from Hugging Face and saved locally:

```bash
python train.py --download-only
```

This writes:

- `skills_assessment_data/train.json` (25,000 reviews)
- `skills_assessment_data/test.json` (25,000 reviews)

Each record: `{"text": "...", "label": 0|1}` (`0` = negative, `1` = positive).

**Dataset source:** [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)

### 2. Train and save the model

```bash
python train.py
```

Outputs `skills_assessment.joblib` in the project root. Expected local test accuracy is roughly **88–90%**.

### 3. Upload to the evaluation server (optional)

Use the endpoint that matches your environment:

| Environment | Upload URL |
|-------------|------------|
| **Playground VM** (Jupyter running on the VM) | `http://localhost:5000/api/upload` |
| **Your own machine** (remote VM via VPN) | `http://VM-IP:5000/api/upload` |

Replace `VM-IP` with the IP shown in your lab instance.

```bash
# On the Playground VM
python train.py --upload --upload-url http://localhost:5000/api/upload

# From your local machine (VPN connected)
python train.py --upload --upload-url http://VM-IP:5000/api/upload
```

Upload an existing model without retraining:

```bash
python train.py --upload-only --upload-url http://localhost:5000/api/upload
```

## Model design

```python
Pipeline([
    ("vectorizer", TfidfVectorizer(
        stop_words="english",
        sublinear_tf=True,
        max_features=50000,
        ngram_range=(1, 2),
    )),
    ("classifier", LogisticRegression(max_iter=1000, C=1.0)),
])
```

**Important:** The evaluation server expects a **single serialized Pipeline** that includes both vectorization and classification. Submitting only the classifier (or a custom preprocessing class) will fail at inference time.

## CLI reference

```text
python train.py [--data-dir PATH] [--model-path PATH]
                [--download-only] [--upload] [--upload-only]
                [--upload-url URL]
```

## Notes for GitHub

- Dataset files and trained models are **gitignored**; clone the repo and run `--download-only` or full training locally.
- Do **not** commit lab flags, VPN IPs, or proprietary course materials.
- This repo is a learning / portfolio project; it is not affiliated with Hack The Box.

## License

Code in this repository is provided for educational purposes. The IMDB dataset is subject to its [original terms](https://ai.stanford.edu/~amaas/data/sentiment/).
