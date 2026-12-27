# Information Retrieval Systems

An end-to-end Python information retrieval engine implementing **Block-Sort-Based Indexing (BSBI)** with variable-byte gap compression, a **noisy-channel query spell corrector**, **BM25F / smallest-window proximity ranking**, and a learning-to-rank (XGBoost) layer—wired together behind a unified `SearchPipeline` and Streamlit UI.

---

## Architecture

```text
User Query
   │
   
[Query Processing]  src/query_processing/
   ├── LanguageModel (unigram + interpolated bigram prior)
   ├── EditProbabilityModel (uniform & empirical Damerau-Levenshtein)
   └── CandidateGenerator + CandidateScorer (edit distance ≤ 2, splits/merges)
   │
   
[Indexing & Retrieval]  src/indexing/ & src/retrieval/
   ├── BSBIIndex (disk-based block merge, IdMap)
   ├── CompressedPostings (gap + variable-byte encoding)
   └── Boolean conjunctive intersection (shortest-list-first)
   │
   
[Ranking & ML]  src/ranking/
   ├── Idf (Laplace-smoothed from BSBI metadata)
   ├── Scorers: CosineSimilarity, BM25F, SmallestWindowScorer
   └── ML Rankers: PointwiseLearner, GBDTLearner, BestModel (5-fold XGBoost)
   │
   
[App Layer]  scripts/app.py (Streamlit UI)
```

---

## Setup

### 1. Create and Activate Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Data Layout

Place corpus and prebuilt indexes under `data/`:

* `data/pa1-data/` — tokenized document blocks
* `data/output_compressed/` — `BSBI.index`, `BSBI.dict`, `docs.dict`, `terms.dict`
* `data/pa2-data/corpus/` — language model corpus
* `data/pa2-data/training_set/edit1s.txt` — optional, required only when using `edit_model_type="empirical"`

---

## Usage

### Run the Test Suite

```powershell
pytest -v
```

### Run the Pipeline in Python

```python
from src.retrieval.pipeline import SearchPipeline

pipe = SearchPipeline(edit_model_type="uniform")
results, corrected = pipe.search("stanfrd retrieval", spellcheck=True, top_k=5)
print("Corrected:", corrected)
for r in results:
    print(r)
```

### Launch the Streamlit UI

```powershell
streamlit run scripts/app.py
```

---

## Key Components

* **Indexing (`src/indexing/`):** Block-sort-based indexer writing compressed postings lists to disk using gap encoding and variable-byte encoding (`CompressedPostings`), with random-access byte-slice reads via `InvertedIndexMapper`.
* **Query Processing (`src/query_processing/`):** Noisy-channel spelling corrector combining an interpolated bigram `LanguageModel` with either a `UniformEditProbabilityModel` or an `EmpiricalEditProbabilityModel` trained on edit-1 pairs. Supports edits up to distance 2, word splits, and adjacent word merges.
* **Ranking (`src/ranking/`):** Implements `CosineSimilarityScorer`, `BM25FScorer` (with field weights and PageRank integration), and `SmallestWindowScorer` (proximity boost), plus pointwise linear regression and query-grouped 5-fold XGBoost learning-to-rank models (`ml_rankers.py`).
* **Retrieval (`src/retrieval/`):** Conjunctive Boolean intersection (`sorted_intersect`, shortest-list-first) and `SearchPipeline` orchestrating spell correction, retrieval, and IDF metadata loading.