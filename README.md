# Movie Recommender System — TMDB Dataset

A content-based movie recommender system that suggests similar movies using cosine similarity on engineered text features. It also integrates live TMDB reviews with TextBlob sentiment analysis, available via both a Streamlit and a Gradio interface.

---

## Dataset

Two CSV files sourced from the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) on Kaggle:

| File | Rows | Key Columns |
|---|---|---|
| `tmdb_5000_movies.csv` | 4,803 | `id`, `title`, `overview`, `genres`, `keywords`, `budget`, `revenue`, `popularity`, `vote_average`, `vote_count`, `release_date` |
| `tmdb_5000_credits.csv` | 4,803 | `movie_id`, `title`, `cast` (JSON), `crew` (JSON) |

### What the dataset contains

- **overview** — plain-English plot summary of each movie
- **genres** — list of genre tags (e.g., Action, Drama, Thriller) stored as JSON
- **keywords** — thematic keywords (e.g., `space war`, `spy`, `dc comics`) stored as JSON
- **cast** — full cast list with character names and actor IDs, stored as JSON
- **crew** — full crew list with roles (Director, Producer, etc.) and names, stored as JSON

---

## Preprocessing Pipeline

### 1. Merge datasets
Both CSVs are joined on `title` to bring cast/crew alongside movie metadata.

### 2. Column selection
Only 7 columns are kept — `movie_id`, `title`, `overview`, `genres`, `keywords`, `cast`, `crew` — removing irrelevant fields like budget, homepage, and production countries.

### 3. Drop null rows
Rows with any missing value are dropped (`dropna`) to avoid downstream errors.

### 4. Parse JSON columns
Genres and keywords are stored as JSON strings. A custom `convert()` function uses Python's `ast.literal_eval` to parse each string and extract only the `name` field.

```python
def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]
```

### 5. Limit cast to top 3
The full cast list is trimmed to the top 3 billed actors using `convert3()` and a list slice (`x[0:3]`). This keeps the most recognizable names without overwhelming the tag space with minor roles.

### 6. Extract director from crew
A `fetch_director()` function scans the crew JSON and keeps only entries where `job == 'Director'`. The director is a strong signal for a movie's style and tone.

### 7. Collapse multi-word names (remove spaces)
Names like `Sam Worthington` become `SamWorthington` and genre tags like `Science Fiction` become `ScienceFiction`. This prevents the vectorizer from treating each word independently and losing the combined meaning.

```python
def collapse(L):
    return [i.replace(" ", "") for i in L]
```

### 8. Build a unified `tags` column
All five features are concatenated into a single string per movie:

```
tags = overview_words + genres + keywords + cast + crew
```

This creates a rich bag-of-words representation that captures plot, genre, theme, actors, and director in one field.

### 9. Vectorization with CountVectorizer
`sklearn`'s `CountVectorizer` converts the `tags` string into a term-frequency matrix:
- **max_features = 5000** — keeps the 5,000 most frequent tokens to cap memory and noise
- **stop_words = 'english'** — removes common words like "the", "is", "of" that carry no discriminating signal

Result: a **(4806 × 5000)** sparse matrix.

### 10. Cosine similarity matrix
`cosine_similarity` from `sklearn` computes pairwise similarity between all 4,806 movie vectors, producing a **(4806 × 4806)** matrix. Each cell holds a score between 0 and 1 — higher means more similar content.

---

## Why Content-Based Filtering?

| Approach | Why it fits here |
|---|---|
| **Content-based** | No user interaction data needed; works from day one with only movie metadata |
| **Cosine similarity** | Measures the angle between vectors, not magnitude — so a short overview and a long one can still score high similarity if they share the same key terms |
| **CountVectorizer over TF-IDF** | Simpler and sufficient when the tag space is already curated (genres, directors); avoids downweighting rare but highly informative terms like a director's name |

---

## Recommendation Logic

```python
def recommend(movie):
    index = new[new['title'] == movie].index[0]
    distances = sorted(enumerate(similarity[index]), reverse=True, key=lambda x: x[1])
    return [new.iloc[i[0]].title for i in distances[1:6]]
```

The movie itself is at rank 0 (similarity = 1.0), so the top 5 results start from rank 1.

---

## Sentiment Analysis

After showing recommendations, the app fetches live reviews for any recommended movie from the TMDB API and runs **TextBlob** sentiment analysis:

- **Polarity > 0.1** → Positive
- **Polarity < -0.1** → Negative
- **Otherwise** → Neutral

TextBlob was chosen for its simplicity — no model training required, fast inference, and human-readable polarity scores between −1 and +1. It is well-suited for short movie reviews.

---

## Project Structure

```
├── tmdb_5000_movies.csv          # Movie metadata
├── tmdb_5000_credits.csv         # Cast and crew data
├── movies_recommender_system.ipynb  # Data preprocessing + model building
├── app.py                        # Streamlit web app
├── movie-gradio.py               # Gradio web app (with download report)
├── model/
│   ├── movie_list.pkl            # Serialized movie DataFrame
│   └── similarity.pkl            # Serialized cosine similarity matrix (176 MB — not in repo, regenerate below)
└── sentiment-analysis/
    ├── IMDB.py                   # IMDB review scraper
    ├── TMDB.py                   # TMDB review fetcher
    └── web_scrap.py              # Web scraping utility
```

---

## Regenerate Model Artifacts

`similarity.pkl` (176 MB) is excluded from the repository due to GitHub's file size limit. Run the notebook to regenerate it:

```bash
jupyter notebook movies_recommender_system.ipynb
# Run all cells — this writes model/movie_list.pkl and model/similarity.pkl
```

---

## How to Run

### Streamlit App
```bash
pip install streamlit requests textblob wordcloud tmdbv3api matplotlib
streamlit run app.py
```

### Gradio App
```bash
pip install gradio requests textblob tmdbv3api
python movie-gradio.py
```

---

## Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, merging, and transformation |
| `ast` | Safe JSON parsing from string columns |
| `scikit-learn` | CountVectorizer and cosine similarity |
| `pickle` | Serializing and loading the model artifacts |
| `streamlit` | Primary web UI |
| `gradio` | Alternative web UI with download support |
| `tmdbv3api` | Fetching live movie posters and reviews |
| `TextBlob` | Lightweight NLP sentiment analysis |
| `requests` | Direct TMDB REST API calls for posters |
