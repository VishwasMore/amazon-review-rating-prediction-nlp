<div align="center">

# Amazon Review Rating Prediction & NLP Analysis

### A comparative study of traditional machine learning, deep learning and transformer models for five-class review rating prediction.

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter Notebook" />
  <img src="https://img.shields.io/badge/NLP-Text%20Classification-6A5ACD" alt="NLP" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Transformers-BERT%20%7C%20RoBERTa%20%7C%20DeBERTa-FFD21E" alt="Transformers" />
</p>

**[Explore the Notebook](notebooks/amazon_review_rating_prediction.ipynb)**

</div>

---

## Overview

Online product reviews contain valuable information about customer experiences, product quality and purchasing decisions. This project explores how Natural Language Processing (NLP) and machine learning can be used to learn from review text and predict the rating assigned by a customer.

The task is formulated as a **five-class text classification problem**. Given a written product review, the models predict a rating from **1 to 5 stars**.

Rather than relying on a single algorithm, the notebook follows an experimental approach: it investigates text-cleaning strategies, compares multiple text representations, trains traditional machine learning and neural language models, and uses topic modelling and word clustering to explore patterns in the review corpus.

> **Main recorded result:** The DeBERTa-v3 experiment achieved approximately **80% accuracy** on the notebook's held-out evaluation data. The dataset is imbalanced, however, and performance varies across rating classes; the per-class metrics are therefore important when interpreting this result.

## Project at a glance

| Item | Description |
|---|---|
| Problem | Predict a product review's rating from its text |
| Task type | Supervised, multi-class text classification |
| Target | `Score` — ratings from 1 to 5 |
| Input | Customer review text |
| Main approaches | Traditional ML, neural networks and transformer models |
| Text representations | Bag of Words, TF-IDF, Word2Vec, GloVe and Sentence-BERT |
| Additional analysis | Exploratory analysis, LDA topic modelling and hierarchical word clustering |
| Main notebook | [`amazon_review_rating_prediction.ipynb`](notebooks/amazon_review_rating_prediction.ipynb) |

## Objectives

- Explore the structure, quality and rating distribution of the review data.
- Design a text-cleaning and preprocessing workflow for customer-written reviews.
- Compare sparse text features with dense word and sentence embeddings.
- Train and evaluate a range of traditional machine learning classifiers.
- Experiment with deep learning architectures and pretrained transformer models.
- Investigate review themes through topic modelling and semantic word clustering.
- Compare model performance using accuracy, precision, recall, F1-score and confusion matrices.

## Dataset

The notebook loads separate training and test CSV files. The training data contains review text and its associated rating, while the test data contains an identifier and review text.

The saved notebook output records the following dataset details:

| Dataset | Recorded size | Fields |
|---|---:|---|
| Raw training data | 309,131 rows | `Score`, `Text` |
| Raw test data | 119,662 rows | `Id`, `Text` |
| Duplicate training rows | 825 | Removed during the initial data exploration step |

The rating distribution is **imbalanced**, with 5-star reviews forming the largest class. This is important because a model can achieve a relatively high overall accuracy while still performing poorly on less frequent ratings.

### Data availability and attribution

The original data files are **not included in this repository**. The notebook downloads raw and cleaned datasets from Google Drive file IDs embedded in its data-loading section. The availability and access permissions of those files have not been independently verified.

The notebook does not clearly record the original public dataset page and its redistribution licence. Before redistributing the data or describing the dataset as a specific public benchmark, verify its original source, attribution requirements and licence.

## Methodology

The notebook is organised as an end-to-end NLP experimentation workflow.

```mermaid
flowchart TD
    A[Review text and rating data] --> B[Exploratory data analysis]
    B --> C[Text cleaning and normalization]
    C --> D[Tokenization, POS tagging and lemmatization]
    D --> E[Text representation]
    E --> F[Traditional ML models]
    E --> G[Deep learning models]
    E --> H[Transformer models]
    F --> I[Model evaluation and comparison]
    G --> I
    H --> I
    C --> J[LDA topic modelling]
    E --> K[Word2Vec hierarchical clustering]
    I --> L[Prediction and submission files]
```

### 1. Exploratory data analysis

The notebook examines the raw review data before model development. This includes:

- Checking dataset dimensions, data types and missing or empty text values.
- Identifying and removing duplicate training rows.
- Measuring review length and exploring its distribution.
- Visualising the frequency of each rating class.
- Exploring common words, n-grams and review vocabulary.
- Reviewing the relationship between review length and rating.

### 2. Text cleaning and normalization

A custom cleaning pipeline is applied to prepare customer-written text. The implemented steps include:

1. Dictionary-based spelling correction.
2. Expansion of common contractions.
3. Removal of HTML tags and URLs.
4. Repair of words written with spaced-out characters.
5. Named-entity removal using spaCy.
6. Lowercasing and whitespace normalization.
7. Conversion of emojis into textual descriptions.
8. Removal of selected special characters, digits and single-character words.
9. Preservation of negation patterns, for example by joining `not` with the following word.
10. Removal of rows that become empty after cleaning.

The preprocessing stage then performs tokenization and part-of-speech tagging with spaCy, stop-word removal, and lemmatization with NLTK's WordNet lemmatizer. The word `not` is deliberately retained during stop-word filtering to avoid losing important negative meaning.

### 3. Text representation and feature extraction

The notebook compares several approaches for turning review text into numerical features.

| Technique | Purpose |
|---|---|
| Bag of Words (BoW) | Represents documents using token-frequency features |
| TF-IDF | Weights terms according to their importance across the review corpus |
| N-grams | Captures short sequences of adjacent words, such as bigrams and trigrams |
| Word2Vec | Learns dense word embeddings from surrounding word context |
| GloVe | Uses pretrained global word-vector representations |
| Sentence-BERT (SBERT) | Generates dense sentence-level embeddings using `all-MiniLM-L6-v2` |

The notebook also visualises selected word embeddings in two dimensions and inspects common unigram, bigram, trigram and four-gram patterns.

### 4. Traditional machine learning

The following traditional classifiers are implemented and compared:

- Linear Support Vector Classifier (LinearSVC)
- Multinomial Naive Bayes
- Logistic Regression
- Random Forest
- XGBoost

The experiments compare alternative text representations where applicable. The notebook uses cross-validation and hyperparameter search, including `GridSearchCV` and Optuna-based optimisation in selected experiments. Class weighting is also explored to address the imbalanced rating distribution.

### 5. Deep learning

The notebook experiments with neural architectures for text classification:

- **CNN–LSTM hybrid:** combines convolutional feature extraction with recurrent sequence modelling.
- **GRU:** uses gated recurrent units to model sequential information.
- **Bi-LSTM:** processes sequences in both forward and backward directions.

The neural-network experiments use PyTorch. Sentence-level embeddings are used in the embedding-based neural-network experiments.

### 6. Transformer models

Pretrained transformer architectures are fine-tuned for the five-class rating prediction task:

- **BERT** — Bidirectional Encoder Representations from Transformers.
- **RoBERTa** — Robustly Optimized BERT Pretraining Approach.
- **DeBERTa-v3** — Decoding-enhanced BERT with disentangled attention.

The transformer workflow includes tokenization, attention masks, training and validation loops, class-weight handling in selected experiments, and classification-report/confusion-matrix evaluation.

### 7. Topic modelling

Latent Dirichlet Allocation (LDA) is used to investigate recurring themes in review text. The notebook applies topic modelling to rating groups and visualises the resulting topic distributions with `pyLDAvis`.

This provides an additional, exploratory view of the themes customers discuss in their reviews, beyond the supervised rating-prediction task.

### 8. Hierarchical word clustering

Word2Vec vectors for the most frequent words are compared using cosine distance. Hierarchical clustering with complete linkage is then applied, and the resulting dendrogram is used to inspect groups of semantically related terms.

## Model results

The table below summarises selected accuracy values recorded in the notebook's saved outputs.

| Model / experiment | Representation or setup | Recorded accuracy |
|---|---|---:|
| LinearSVC | Bag of Words | **71.15%** |
| LinearSVC | TF-IDF | 70.96% |
| Naive Bayes | TF-IDF | 69.28% |
| Logistic Regression | Bag of Words | 64.55% |
| Random Forest | Word2Vec | 67.49% |
| CNN–LSTM | SBERT embedding experiment | 63% |
| XGBoost | Notebook experiment | 68.12% |
| GRU | Neural-network experiment | 58% |
| Bi-LSTM | SBERT embedding experiment | 70% |
| BERT | Transformer fine-tuning | 71% |
| RoBERTa | Transformer fine-tuning | 70.66% |
| DeBERTa-v3 | Transformer fine-tuning | **80%** |

### DeBERTa-v3: selected evaluation details

The strongest recorded DeBERTa-v3 evaluation in the notebook reports:

| Metric | Score |
|---|---:|
| Accuracy | **0.80** |
| Macro precision | 0.64 |
| Macro recall | 0.59 |
| Macro F1-score | 0.59 |
| Weighted precision | 0.78 |
| Weighted recall | 0.80 |
| Weighted F1-score | 0.77 |

The per-class F1-scores in that report are:

| Rating | F1-score |
|---:|---:|
| 1 star | 0.76 |
| 2 stars | 0.31 |
| 3 stars | 0.54 |
| 4 stars | 0.44 |
| 5 stars | 0.92 |

**Interpretation:** DeBERTa-v3 achieves the highest recorded overall accuracy, but its performance is substantially stronger on 5-star reviews than on some of the less frequent rating classes. The difference between weighted F1 (0.77) and macro F1 (0.59) highlights why class-wise evaluation matters for this imbalanced dataset.

> **Reproducibility note:** These are values transcribed from the notebook's saved outputs, not results freshly reproduced from this repository. The experiments do not all use an identical feature pipeline or necessarily identical evaluation split sizes, so the table should be read as a summary of the recorded experiments rather than a perfectly controlled benchmark.

## Repository structure

```text
amazon-review-rating-prediction-nlp/
│
├── notebooks/
│   └── amazon_review_rating_prediction.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

The repository currently contains the original notebook with its saved outputs, project documentation, a dependency list and Git ignore rules. The datasets, generated embeddings and trained model checkpoints are not bundled.

## Getting started

### Requirements

- Python 3.x
- Jupyter Notebook or Google Colab
- A compatible PyTorch installation
- GPU strongly recommended for the deep-learning and transformer experiments

The project uses packages including NumPy, pandas, scikit-learn, NLTK, spaCy, Gensim, Sentence-Transformers, PyTorch, Transformers, XGBoost, Optuna and pyLDAvis.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/amazon-review-rating-prediction-nlp.git
cd amazon-review-rating-prediction-nlp
```

Replace `<your-username>` with your GitHub username.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**PyTorch note:** If you plan to use a GPU, install a PyTorch build compatible with your CUDA version and system by following the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). A generic `pip install -r requirements.txt` may not select the best build for every machine.

### 4. Install the spaCy English model

```bash
python -m spacy download en_core_web_sm
```

### 5. Open the notebook

```bash
jupyter notebook
```

Open `notebooks/amazon_review_rating_prediction.ipynb` and run the cells in order.

### 6. Make the external data and model files available

The notebook's data-loading section uses `gdown` to retrieve external files, including:

- Raw and cleaned training/test CSV files.
- Sentence-BERT embeddings and their labels.
- Saved model checkpoints used by the prediction/submission sections.
- Previously generated submission CSV files.

Those Google Drive files are not part of this repository. The notebook's Drive references may require access or may no longer be available. Confirm that the files can be accessed before running the full workflow. If they are unavailable, obtain an authorised copy of the required assets and update the notebook's data-loading paths accordingly.

**Execution note:** Some transformer inference code uses CUDA-specific device placement. GPU availability and the notebook's device settings may need to be adjusted before running those cells on a CPU-only machine.

## Dependencies

A starter dependency list is provided in [`requirements.txt`](requirements.txt). The notebook was developed in a hosted notebook environment and the repository does not currently pin exact package versions. For more reliable reproduction, use a compatible environment and record the versions after validating the notebook end to end.

## Limitations and considerations

- **Class imbalance:** The rating distribution is skewed toward 5-star reviews, affecting minority-class performance.
- **External assets:** Data files, embeddings and model checkpoints are not stored in this repository.
- **Data provenance:** The original dataset source and redistribution licence need to be confirmed before redistributing the data.
- **Compute requirements:** Transformer fine-tuning and embedding generation can be computationally expensive; a GPU is recommended.
- **Reproduction:** Saved notebook outputs are included, but the full workflow has not been independently rerun from a clean environment as part of this repository preparation.
- **Evaluation comparability:** Results come from several experiments and should not be treated as a single controlled benchmark without standardising splits, preprocessing and evaluation procedures.

## Potential future improvements

- Add a verified dataset citation and licence information.
- Make dataset and checkpoint paths configurable instead of relying on embedded Google Drive IDs.
- Separate reusable preprocessing, training and evaluation code into Python modules.
- Pin tested dependency versions and provide a reproducible environment file.
- Standardise stratified train/validation/test splits across all model families.
- Report macro F1, per-class recall and confusion matrices consistently for every model.
- Add a lightweight prediction interface for entering a review and viewing its predicted star rating.

## References

The notebook includes a broader reference list. Selected foundational references and documentation relevant to the implemented methods include:

- Aggarwal, C. C. (2018). *Machine Learning for Text*. Springer. [Book](https://link.springer.com/book/10.1007/978-3-030-96623-2)
- He, P., Liu, X., Gao, J. and Chen, W. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention*. [arXiv:2006.03654](https://arxiv.org/abs/2006.03654)
- Schuster, M. and Paliwal, K. K. (1997). *Bidirectional recurrent neural networks*. IEEE Transactions on Signal Processing, 45(11), 2673–2681. [DOI](https://doi.org/10.1109/78.650093)
- Gensim documentation. [Word2Vec tutorial](https://radimrehurek.com/gensim/auto_examples/tutorials/run_word2vec.html)
- NLTK documentation. [NLTK HOWTOs](https://www.nltk.org/howto/)

## Acknowledgements

This project brings together several established NLP and machine learning techniques and open-source libraries. Please consult the notebook's References section for the additional background material used during development.

---

<div align="center">

**Amazon Review Rating Prediction & NLP Analysis**  
*Exploring customer feedback through machine learning and natural language processing.*

</div>
