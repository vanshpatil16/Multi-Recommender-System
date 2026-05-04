# 🎬 CineMatch — A Deep Dive into How It All Works

> *"What if a computer could watch every movie ever made, understand what makes each one unique, and then find your perfect next watch — all in milliseconds?"*

That's exactly what this project does. Let's walk through every piece of it.

---

## 🧠 The Big Idea

Most movie platforms (Netflix, Amazon, Hotstar) recommend content using *collaborative filtering* — they look at what thousands of other users watched and say *"people like you also watched X"*. That's powerful, but it has a fatal flaw: if you're a new user, the system knows nothing about you. It needs ratings, watch history, likes — data that takes time to accumulate. This is called the **Cold Start Problem**.

Our approach is different. We use **Content-Based Filtering** — we look at the movie itself, not the audience. We ask: *"What is this movie about? What genre is it? Who directed it? Who stars in it?"* — and then find other movies that share those qualities. No user history needed. No ratings required. Just pure, intelligent pattern matching on movie DNA.

---

## 📦 The Data — Where It All Begins

We work with the **TMDB 5000 Movie Dataset** from Kaggle, split across two files:

### `tmdb_5000_movies.csv`
4,803 movies with rich metadata:

| Column | What it contains | Example |
|---|---|---|
| `title` | Movie name | Avatar |
| `overview` | Plot description | "In the 22nd century, a paraplegic Marine..." |
| `genres` | Genre tags (JSON) | `[{"id": 28, "name": "Action"}, ...]` |
| `keywords` | Thematic keywords (JSON) | `[{"id": 1463, "name": "culture clash"}, ...]` |
| `budget` | Production budget | $237,000,000 |
| `revenue` | Box office earnings | $2,787,965,087 |
| `vote_average` | IMDB-style rating | 7.2 |
| `popularity` | TMDB popularity score | 150.4 |

### `tmdb_5000_credits.csv`
4,803 entries with cast and crew info:

| Column | What it contains | Example |
|---|---|---|
| `movie_id` | Unique TMDB ID | 19995 |
| `cast` | Full cast list (JSON) | `[{"name": "Sam Worthington", ...}]` |
| `crew` | Full crew list (JSON) | `[{"job": "Director", "name": "James Cameron", ...}]` |

> **Why two files?** Kaggle split them this way to keep file sizes manageable. Our first job is stitching them back together.

---

## 🔧 The Preprocessing Pipeline — Turning Raw Data into Intelligence

Raw data is messy. JSON strings, irrelevant columns, names that break tokenizers — before we can do any math, we need to clean and reshape the data. Here's every step, explained:

---

### Step 1: Merge the Two Datasets

```python
movies = movies.merge(credits, on='title')
```

We join the movies and credits tables on the `title` column. Result: one unified table with 4,806 rows and 23 columns — every movie now has its metadata, cast, and crew in a single row.

> *Slight increase from 4,803 to 4,806 happens because a few titles appear in both datasets more than once.*

---

### Step 2: Keep Only What Matters

```python
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
```

We discard 16 columns — budget, homepage, revenue, production companies, etc. Why? Because they don't tell us what a movie *feels like*. A $300M budget doesn't mean a movie is similar to another $300M movie. But if both movies have the same director, genre, and plot themes? That's meaningful similarity.

We keep exactly 7 columns — the **DNA of content**.

---

### Step 3: Drop Missing Values

```python
movies.dropna(inplace=True)
```

A movie without a plot overview is useless to us. A movie without genre tags is incomplete. Any row missing any of our 7 key columns gets removed. Clean data only.

---

### Step 4: Parse JSON Columns 🔑

This is where it gets interesting. The `genres`, `keywords`, `cast`, and `crew` columns aren't plain text — they're JSON arrays stored as strings. They look like this:

```
"[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]"
```

We use Python's `ast.literal_eval()` to safely parse these strings into actual Python lists, then extract only the `name` field:

```python
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L
```

**Genres** → `[Action, Adventure, Fantasy, ScienceFiction]`
**Keywords** → `[cultureclash, future, spacewar, spacecolony]`

---

### Step 5: Limit Cast to Top 3 Actors

```python
movies['cast'] = movies['cast'].apply(lambda x: x[0:3])
```

The full cast of Avatar has 50+ people — extras, minor roles, CGI technicians credited as actors. We only care about the headliners: the names that define the movie's identity.

Taking only the top 3 billed cast members gives us the stars without the noise.

---

### Step 6: Extract the Director from Crew

```python
def fetch_director(text):
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            L.append(i['name'])
    return L
```

A film crew can have hundreds of people — composers, editors, makeup artists, gaffers. We filter through all of them and keep only the person with `job == 'Director'`.

**Why the director specifically?**
The director is the single most influential creative force in a film. Christopher Nolan movies feel like Christopher Nolan movies regardless of their plot. Wes Anderson's visual style is unmistakable. The director is a powerful predictor of what a film will feel like.

---

### Step 7: Collapse Multi-Word Names — The Clever Trick 🧠

```python
def collapse(L):
    return [i.replace(" ", "") for i in L]
```

This is subtle but critical. Consider this: if we have `Sam Worthington` as an actor tag, the vectorizer will see it as two separate words — `Sam` and `Worthington`. It might then think that movies mentioning "Sam Raimi" or "Sam Neill" are similar to Avatar just because they share the word "Sam". That's wrong.

By collapsing spaces: `Sam Worthington` → `SamWorthington`, we create a single atomic token that represents exactly this actor and no one else.

- `Sam Worthington` → `SamWorthington`
- `James Cameron` → `JamesCameron`
- `Science Fiction` → `ScienceFiction`
- `East India Trading` → `EastIndiaTrading`

---

### Step 8: Build the Unified "Tags" Column — Movie DNA 🧬

```python
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
```

We concatenate everything into one mega text field per movie. The final tags string for Avatar looks something like:

> *"In the 22nd century a paraplegic Marine is dispatched to the moon Pandora on a unique mission but becomes torn between following his orders and protecting the world he feels is his home Action Adventure Fantasy ScienceFiction cultureclash future spacewar spacecolony SamWorthington ZoeSaldana SigourneyWeaver JamesCameron"*

This single string is the **complete identity** of a movie — its plot, its genre, its themes, its stars, and its director. All in one place, ready for mathematical analysis.

---

## 🔢 The Math — Turning Words into Numbers

Computers can't understand text directly. They understand numbers. To compare movies, we need to convert those tags strings into numerical vectors.

### CountVectorizer — Words as Dimensions

```python
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')
vector = cv.fit_transform(movies['tags']).toarray()
```

**What does this do?**

Imagine a vocabulary of 5,000 words. Each movie becomes a vector of 5,000 numbers. Each number represents how many times that word appears in the movie's tags.

```
Avatar tags →    [2, 0, 0, 1, 3, 0, 0, 1, ...]   (5000 numbers)
                  ^           ^   ^           
               "future"    "JamesCameron"  "war"
```

- `max_features=5000` → We only keep the 5,000 most meaningful words
- `stop_words='english'` → Words like "the", "is", "a", "of" are ignored — they appear everywhere and mean nothing

**Result:** A matrix of shape **(4,806 × 5,000)** — every movie represented as a point in 5,000-dimensional space.

---

### Cosine Similarity — How Close Are Two Movies?

```python
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vector)
```

Now we have thousands of 5,000-dimensional vectors. How do we measure which movies are "close" to each other?

**Why not Euclidean distance?** Because two identical movies — one with a short overview and one with a long overview — would have different length vectors and appear far apart, even if they describe the same content. That's misleading.

**Cosine similarity** solves this. It measures the *angle* between two vectors, not their length. If two movies point in the same direction in 5,000-dimensional space, they're similar — regardless of vector magnitude.

```
Cosine Similarity = (A · B) / (||A|| × ||B||)
```

**Result:** A **(4,806 × 4,806)** matrix where `similarity[i][j]` is a score between 0 and 1:
- `1.0` → identical movies (same movie compared to itself)
- `0.8` → very similar content
- `0.0` → completely unrelated

---

## 🎯 The Recommendation Engine

```python
def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    for i in distances[1:6]:
        print(movies.iloc[i[0]].title)
```

**Walk-through:**
1. Find the row index of the selected movie
2. Pull that row from the similarity matrix — a list of 4,806 similarity scores
3. Sort all scores descending (highest similarity first)
4. Skip index 0 (that's the movie itself, similarity = 1.0)
5. Return the next top 5

**That's it.** The entire recommendation engine in 5 lines of code. The math does the heavy lifting.

---

## 💬 Sentiment Analysis — What Do Audiences Think?

Beyond recommendations, we analyze live reviews for each recommended movie using **TextBlob** and the **TMDB Review API**.

```python
from textblob import TextBlob
polarity = TextBlob(review_text).sentiment.polarity
```

**How TextBlob works:**
TextBlob uses a pre-built lexicon of words, each assigned a sentiment score. Words like "brilliant" (+0.7), "terrible" (-0.9), "okay" (+0.1). It analyzes a review sentence by sentence, word by word, and averages across the document.

**Polarity ranges:**
- `> 0.1` → **Positive** 😊 (audiences enjoyed it)
- `< -0.1` → **Negative** 😞 (audiences didn't like it)
- Between → **Neutral** 😐 (mixed or factual reviews)

**Why TextBlob over a deep learning model like BERT?**
- No model training required — works out of the box
- Extremely fast — processes reviews in milliseconds
- Interpretable — polarity is a simple, human-readable number
- Perfect for a real-time API integration scenario

---

## 🌐 The Network Graph Visualization

When you select a movie, we build a visual graph showing the similarity network:

- **Center node (pink)** — Your selected movie
- **Outer nodes (purple)** — Top 5 recommendations
- **Edges** — Cosine similarity score connecting them

**How it's built:**
1. NetworkX creates a graph structure (nodes + edges)
2. Spring layout positions nodes naturally — nodes repel each other unless connected by strong edges
3. Plotly renders it interactively in the browser

This lets you *see* at a glance how closely related the recommendations are. A thick, tight cluster means very strong similarity. Looser connections mean more loosely related suggestions.

---

## 📈 The t-SNE Visualization — Inside the Model's Mind

t-SNE (t-Distributed Stochastic Neighbor Embedding) is a dimensionality reduction technique. It takes our 5,000-dimensional movie vectors and compresses them to just 2 dimensions while trying to preserve neighborhood relationships.

**In plain English:** Movies that are neighbors in 5,000D space end up as neighbors in 2D space.

**Steps:**
1. Convert the cosine similarity matrix → distance matrix (`distance = 1 - similarity`)
2. Clip negative values (floating point precision artifacts)
3. Run t-SNE with `metric='precomputed'` to use our distance matrix directly
4. Plot the 2D coordinates — each dot is a movie

**What you see:**
- Dense clusters = groups of similar movies
- Your selected movie appears as a pink diamond
- Recommendations appear as purple stars — they should be nearby
- The entire model's understanding of similarity, visualized at once

---

## 🖥️ The Application — Three Modes

The Streamlit app is organized into three distinct modes switchable from the sidebar:

### 🎯 Demo Mode
The main attraction — where users interact with the recommender:
- Search or select any movie from 4,806 options
- See its poster, rating, genres, and overview (fetched live from TMDB API)
- **Recommendations Tab** — Top K similar movies with match percentages
- **Sentiment Pulse Tab** — Sentiment analysis for each recommended movie's reviews
- **Reviews Tab** — Read full individual reviews with per-review polarity scores

### 🧠 Visualization Mode
For understanding how the model works:
- **Similarity Network** — Interactive graph of movie connections
- **Vector Space (t-SNE)** — 2D projection of all 4,806 movies in the model's space

### 📊 Preprocessing Mode
For exploring the data pipeline:
- Raw dataset previews (both CSVs)
- Data overview metrics
- Step-by-step pipeline explanation
- Feature distribution charts (genres, keywords, actors)
- Overview text length analysis

---

## 🏗️ Tech Stack — Why Each Tool Was Chosen

| Tool | Role | Why This Tool |
|---|---|---|
| **pandas** | Data loading, merging, transformation | Industry standard; fast, flexible DataFrame operations |
| **ast** | JSON parsing from CSV strings | Safe alternative to `eval()`; handles malformed input gracefully |
| **scikit-learn CountVectorizer** | Text → numeric vectors | Faster than TF-IDF for this use case; rare words like director names shouldn't be downweighted |
| **scikit-learn cosine_similarity** | Pairwise movie similarity | Angle-based measure handles different length overviews correctly |
| **scikit-learn t-SNE** | Visualization of vector space | Best algorithm for preserving local structure in high-dim data |
| **pickle** | Saving/loading model artifacts | Serializes Python objects to disk; avoids recomputing every run |
| **Streamlit** | Primary web UI | Fastest path from Python script → interactive web app; no HTML/CSS required |
| **Gradio** | Alternative web UI | Better for sharing quick demos; built-in download and toggle features |
| **tmdbv3api** | Fetching live posters & reviews | Official wrapper for TMDB REST API; handles pagination and authentication |
| **TextBlob** | Sentiment analysis | Lightweight, pre-trained, no GPU needed; polarity is intuitive (-1 to 1) |
| **Plotly** | Interactive charts & network graph | Browser-native interactivity; hover, zoom, pan out of the box |
| **NetworkX** | Graph data structure | Standard library for building and manipulating graph objects |
| **matplotlib** | EDA charts | Fine-grained control over chart styling for dark theme |
| **requests** | Direct TMDB API calls | Simple, synchronous HTTP; sufficient for real-time poster fetching |

---

## 📁 Project Structure

```
movie-recommender-system-tmdb-dataset-main/
│
├── tmdb_5000_movies.csv          ← Source dataset: movie metadata
├── tmdb_5000_credits.csv         ← Source dataset: cast & crew data
│
├── movies_recommender_system.ipynb  ← Core notebook: data → model
│
├── app.py                        ← Main Streamlit application
│   ├── Demo Mode                 ← Recommender + sentiment + reviews
│   ├── Visualization Mode        ← Network graph + t-SNE scatter
│   └── Preprocessing Mode        ← EDA, dataframes, charts
│
├── movie-gradio.py               ← Gradio interface (alternative UI)
│
├── model/
│   ├── movie_list.pkl            ← Serialized cleaned DataFrame
│   └── similarity.pkl            ← Serialized 4806×4806 similarity matrix
│                                    (176 MB — regenerate via notebook)
│
├── sentiment-analysis/
│   ├── IMDB.py                   ← IMDB review scraper
│   ├── TMDB.py                   ← TMDB review fetcher
│   └── web_scrap.py              ← Web scraping utility
│
├── sentiment_report.txt          ← Downloaded sentiment report output
├── README.md                     ← Setup & usage guide
└── explain.md                    ← This file — deep project explanation
```

---

## 🔄 End-to-End Flow — From Movie Title to Recommendation

```
User selects "The Dark Knight"
         │
         ▼
Find row index in movies DataFrame (index = 3)
         │
         ▼
Pull similarity[3] → list of 4806 similarity scores
         │
         ▼
Sort descending → [(3, 1.0), (112, 0.73), (45, 0.71), ...]
         │
         ▼
Skip self (index 3), take next 5
         │
         ▼
Fetch movie_id for each → call TMDB API for poster
         │
         ▼
Display: Batman Begins, The Dark Knight Rises, Joker, ...
```

**Total time:** Under 1 second (excluding API calls for posters)

---

## 🎓 Key Concepts — Quick Reference

| Concept | Plain English |
|---|---|
| **Content-Based Filtering** | Recommend based on item features, not user behavior |
| **Bag of Words** | Represent text as word frequency counts, ignoring order |
| **Cosine Similarity** | Measure similarity by angle between vectors, not length |
| **t-SNE** | Squish high-dimensional data to 2D while keeping neighbors close |
| **Cold Start Problem** | When a system fails for new users with no history |
| **Vectorization** | Convert text/categories into numbers a computer can process |
| **Precomputed Metric** | Use a pre-built distance matrix instead of computing it on the fly |
| **Polarity** | Sentiment score: -1 (very negative) to +1 (very positive) |

---

## 🚀 Running the Project

**Step 1: Regenerate the model** (first time only — similarity.pkl is 176 MB)
```bash
jupyter notebook movies_recommender_system.ipynb
# Run all cells
```

**Step 2: Launch the Streamlit app**
```bash
pip install streamlit requests textblob tmdbv3api matplotlib plotly networkx scikit-learn
streamlit run app.py
```

**Step 3: Or use the Gradio interface**
```bash
pip install gradio
python movie-gradio.py
```

---

*Built with Python, scikit-learn, Streamlit, and the TMDB API.*
*Dataset: TMDB 5000 Movie Dataset — Kaggle.*
