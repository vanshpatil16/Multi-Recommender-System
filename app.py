import pickle
import requests
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import ast
from textblob import TextBlob
from tmdbv3api import TMDb, Movie
from collections import Counter
from sklearn.manifold import TSNE
import networkx as nx

# ============================================================
# CONFIG
# ============================================================
TMDB_API_KEY = "d3ad6ecb2f316b362be3f9a976788936"
POSTER_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
PLACEHOLDER = "https://via.placeholder.com/300x450/1a1a2e/ffffff?text=No+Poster"

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# STYLES
# ============================================================
st.markdown("""
<style>
    .stApp { background: #0f0f1e; }

    .hero {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        padding: 2.5rem 2rem;
        border-radius: 18px;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(139, 92, 246, 0.25);
    }
    .hero h1 {
        font-size: 3rem;
        margin: 0;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .hero p {
        font-size: 1.05rem;
        opacity: 0.92;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    .selected-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid #2d2d44;
    }
    .selected-title {
        color: #fff;
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .selected-meta {
        color: #a78bfa;
        font-size: 0.9rem;
        margin-bottom: 0.8rem;
    }
    .selected-overview {
        color: #cbd5e1;
        font-size: 0.95rem;
        line-height: 1.55;
    }

    .genre-pill {
        display: inline-block;
        background: rgba(139, 92, 246, 0.18);
        color: #c4b5fd;
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.78rem;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
        border: 1px solid rgba(139, 92, 246, 0.35);
    }

    .movie-card {
        background: #1a1a2e;
        border-radius: 12px;
        overflow: hidden;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        border: 1px solid #2d2d44;
        height: 100%;
    }
    .movie-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 28px rgba(139, 92, 246, 0.3);
        border-color: #8b5cf6;
    }
    .movie-card img {
        width: 100%;
        aspect-ratio: 2/3;
        object-fit: cover;
        display: block;
    }
    .card-body {
        padding: 0.75rem 0.85rem 1rem;
    }
    .card-title {
        color: #f1f5f9;
        font-size: 0.92rem;
        font-weight: 600;
        line-height: 1.3;
        margin-bottom: 0.4rem;
        min-height: 2.4em;
    }
    .match-score {
        color: #a78bfa;
        font-size: 0.78rem;
        font-weight: 500;
    }

    .sentiment-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.4rem;
    }
    .sent-pos { background: rgba(34, 197, 94, 0.18); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
    .sent-neg { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
    .sent-neu { background: rgba(148, 163, 184, 0.18); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.4); }
    .sent-na  { background: rgba(100, 116, 139, 0.15); color: #94a3b8; border: 1px solid rgba(100, 116, 139, 0.3); }

    section[data-testid="stSidebar"] {
        background: #14142b;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    .stButton button {
        background: linear-gradient(135deg, #8b5cf6, #ec4899);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        transition: transform 0.15s ease;
    }
    .stButton button:hover {
        transform: translateY(-1px);
        background: linear-gradient(135deg, #7c3aed, #db2777);
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CACHED LOADERS
# ============================================================
@st.cache_resource(show_spinner="Loading recommendation model...")
def load_model():
    movies = pickle.load(open('model/movie_list.pkl', 'rb'))
    similarity = pickle.load(open('model/similarity.pkl', 'rb'))
    return movies, similarity


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_movie_details(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={POSTER_API_KEY}&language=en-US"
        data = requests.get(url, timeout=6).json()
        poster_path = data.get('poster_path')
        return {
            'poster': f"https://image.tmdb.org/t/p/w500/{poster_path}" if poster_path else PLACEHOLDER,
            'overview': data.get('overview') or "No overview available.",
            'rating': data.get('vote_average') or 0,
            'release_date': data.get('release_date') or "N/A",
            'runtime': data.get('runtime') or 0,
            'genres': [g['name'] for g in data.get('genres', [])],
        }
    except Exception:
        return {
            'poster': PLACEHOLDER, 'overview': "Unable to load.",
            'rating': 0, 'release_date': "N/A", 'runtime': 0, 'genres': []
        }


@st.cache_data(ttl=600, show_spinner=False)
def fetch_reviews(movie_title, limit=5):
    try:
        tmdb = TMDb()
        tmdb.api_key = TMDB_API_KEY
        movie_api = Movie()
        result = movie_api.search(movie_title)
        if not result:
            return []
        reviews = list(movie_api.reviews(result[0].id))
        return [r.content if hasattr(r, 'content') else str(r) for r in reviews[:limit]]
    except Exception:
        return []


def analyze_sentiment(texts):
    if not texts:
        return None, "No reviews", []
    polarities = [TextBlob(t).sentiment.polarity for t in texts]
    avg = sum(polarities) / len(polarities)
    if avg > 0.1:
        label = "Positive 😊"
    elif avg < -0.1:
        label = "Negative 😞"
    else:
        label = "Neutral 😐"
    return avg, label, polarities


def sentiment_class(avg):
    if avg is None:
        return "sent-na"
    if avg > 0.1:
        return "sent-pos"
    if avg < -0.1:
        return "sent-neg"
    return "sent-neu"


# ============================================================
# EDA & PREPROCESSING
# ============================================================
@st.cache_data(show_spinner=False)
def load_raw_data():
    try:
        movies_df = pd.read_csv('tmdb_5000_movies.csv')
        credits_df = pd.read_csv('tmdb_5000_credits.csv')
        return movies_df, credits_df
    except FileNotFoundError:
        return None, None


@st.cache_data(show_spinner=False)
def compute_eda_stats(movies_df, credits_df):
    if movies_df is None or credits_df is None:
        return None

    merged = movies_df.merge(credits_df, on='title')

    # Parse JSON fields
    def safe_parse(text):
        try:
            return ast.literal_eval(text) if isinstance(text, str) else []
        except:
            return []

    genres_all = []
    keywords_all = []
    cast_all = []

    for idx, row in merged.iterrows():
        genres_list = safe_parse(row.get('genres', '[]'))
        genres_all.extend([g['name'] for g in genres_list if 'name' in g])

        keywords_list = safe_parse(row.get('keywords', '[]'))
        keywords_all.extend([k['name'] for k in keywords_list if 'name' in k])

        cast_list = safe_parse(row.get('cast', '[]'))
        cast_all.extend([c['name'] for c in cast_list[:5] if 'name' in c])  # Top 5

    return {
        'raw_movies': len(movies_df),
        'raw_credits': len(credits_df),
        'merged_rows': len(merged),
        'genres_top': Counter(genres_all).most_common(10),
        'keywords_top': Counter(keywords_all).most_common(10),
        'cast_top': Counter(cast_all).most_common(10),
        'overview_lengths': movies_df['overview'].str.len().dropna(),
    }


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================
@st.cache_data(ttl=3600, show_spinner=False)
def compute_tsne_embedding(similarity_matrix, perplexity=30, random_state=42):
    """Compute t-SNE embedding from similarity matrix"""
    # Convert similarity to distance and ensure non-negative
    distance_matrix = 1 - similarity_matrix
    distance_matrix = np.maximum(distance_matrix, 0)  # Clip negative values to 0
    distance_matrix = np.asarray(distance_matrix, dtype=np.float64)

    tsne = TSNE(n_components=2, metric='precomputed', perplexity=perplexity, random_state=random_state,
                max_iter=1000, init='random')
    embedding = tsne.fit_transform(distance_matrix)
    return embedding


def create_network_graph(movie_title, recommendations, similarity_scores):
    """Create an interactive network graph showing movie connections"""
    G = nx.Graph()

    # Add center node (selected movie)
    G.add_node(movie_title, node_type='selected', size=40)

    # Add recommendation nodes and edges
    for rec, score in zip(recommendations, similarity_scores):
        G.add_node(rec, node_type='recommendation', size=25)
        G.add_edge(movie_title, rec, weight=float(score))

    # Create position layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    # Extract edge data
    edge_x, edge_y = [], []
    edge_text = []
    for edge in G.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_text.append(f"{edge[2]['weight']:.3f}")

    # Create edge trace
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode='lines',
        line=dict(width=2, color='#8b5cf6'),
        hoverinfo='none',
        showlegend=False,
    )

    # Create node data
    node_x, node_y, node_color, node_size, node_text = [], [], [], [], []
    for node in G.nodes(data=True):
        x, y = pos[node[0]]
        node_x.append(x)
        node_y.append(y)

        if node[1]['node_type'] == 'selected':
            node_color.append('#ec4899')
            node_size.append(50)
            node_text.append(f"<b>{node[0]}</b><br>(Selected)")
        else:
            node_color.append('#a78bfa')
            node_size.append(30)
            node_text.append(node[0])

    # Create node trace
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        text=[n[0] for n in G.nodes(data=True)],
        textposition='top center',
        textfont=dict(size=10, color='#cbd5e1'),
        hovertext=node_text,
        hoverinfo='text',
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=2, color='#1a1a2e'),
        ),
        showlegend=False,
    )

    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace])

    fig.update_layout(
        title=f"Movie Similarity Network: {movie_title}",
        showlegend=False,
        hovermode='closest',
        margin=dict(b=20, l=5, r=5, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='#1a1a2e',
        paper_bgcolor='#1a1a2e',
        font=dict(color='#cbd5e1', size=11),
        height=600,
    )

    return fig


def create_tsne_scatter(embedding, movies_df, selected_movie=None, recommendation_titles=None):
    """Create a simple t-SNE scatter plot of all movies"""
    df_scatter = pd.DataFrame({
        'x': embedding[:, 0],
        'y': embedding[:, 1],
        'title': movies_df['title'].values,
    })

    # Categorize points
    colors = []
    for title in df_scatter['title']:
        if title == selected_movie:
            colors.append('Selected (Pink)')
        elif recommendation_titles and title in recommendation_titles:
            colors.append('Recommended (Purple)')
        else:
            colors.append('Other')

    df_scatter['category'] = colors

    # Create simple scatter
    fig = go.Figure()

    # Plot "Other" movies (gray)
    other = df_scatter[df_scatter['category'] == 'Other']
    fig.add_trace(go.Scatter(
        x=other['x'], y=other['y'],
        mode='markers',
        marker=dict(size=5, color='#475569', opacity=0.4),
        text=other['title'],
        hovertemplate='<b>%{text}</b><extra></extra>',
        showlegend=True,
        name='Other Movies',
    ))

    # Plot recommended movies (purple)
    if recommendation_titles:
        rec = df_scatter[df_scatter['category'] == 'Recommended (Purple)']
        if not rec.empty:
            fig.add_trace(go.Scatter(
                x=rec['x'], y=rec['y'],
                mode='markers',
                marker=dict(size=10, color='#a78bfa', symbol='star'),
                text=rec['title'],
                hovertemplate='<b>%{text}</b><br>Recommended<extra></extra>',
                showlegend=True,
                name='Recommendations',
            ))

    # Plot selected movie (pink)
    if selected_movie:
        selected = df_scatter[df_scatter['category'] == 'Selected (Pink)']
        if not selected.empty:
            fig.add_trace(go.Scatter(
                x=selected['x'], y=selected['y'],
                mode='markers',
                marker=dict(size=15, color='#ec4899', symbol='diamond'),
                text=selected['title'],
                hovertemplate='<b>%{text}</b><br>Selected<extra></extra>',
                showlegend=True,
                name='Selected Movie',
            ))

    fig.update_layout(
        title='Movie Vector Space (t-SNE Projection)',
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        height=650,
        plot_bgcolor='#1a1a2e',
        paper_bgcolor='#1a1a2e',
        font=dict(color='#cbd5e1', size=11),
        hovermode='closest',
        xaxis=dict(showgrid=True, gridcolor='#2d2d44'),
        yaxis=dict(showgrid=True, gridcolor='#2d2d44'),
    )

    return fig


# ============================================================
# RECOMMENDATION
# ============================================================
def recommend(movie_title, top_k=5):
    idx = movies[movies['title'] == movie_title].index[0]
    distances = sorted(enumerate(similarity[idx]), reverse=True, key=lambda x: x[1])
    results = []
    for i, score in distances[1:top_k + 1]:
        mid = int(movies.iloc[i].movie_id)
        details = fetch_movie_details(mid)
        results.append({
            'title': movies.iloc[i].title,
            'movie_id': mid,
            'poster': details['poster'],
            'score': float(score),
        })
    return results


# ============================================================
# LOAD MODEL
# ============================================================
try:
    movies, similarity = load_model()
except FileNotFoundError:
    st.error(
        "🚫 **Model files not found.** "
        "`model/similarity.pkl` is excluded from the repo because of its size. "
        "Run `movies_recommender_system.ipynb` end-to-end to regenerate it."
    )
    st.stop()

movie_titles = sorted(movies['title'].values.tolist())


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🎬 CineMatch")
    st.caption("Content-based movie recommender powered by cosine similarity on TMDB metadata.")
    st.divider()

    # MODE SELECTOR
    app_mode = st.radio(
        "📋 Select Mode",
        options=["Demo", "Visualization", "Preprocessing"],
        index=0,
    )

    st.divider()

    if app_mode == "Visualization":
        st.caption("📊 Explore how the model works with interactive visualizations")
    elif app_mode == "Demo":
        top_k = st.slider("Number of recommendations", 3, 10, 5)

        st.divider()
        st.markdown("### How it works")
        st.markdown(
            "- **Dataset:** TMDB 5000\n"
            "- **Features:** Overview + Genres + Keywords + Cast + Director\n"
            "- **Model:** CountVectorizer + Cosine Similarity\n"
            "- **Sentiment:** TextBlob on TMDB reviews"
        )
        st.divider()
        st.caption(f"📚 {len(movie_titles):,} movies indexed")
    else:
        st.caption("📊 Explore the data preparation pipeline")


# ============================================================
# CONDITIONAL PAGE RENDERING
# ============================================================

if app_mode == "Visualization":
    # ========== VISUALIZATION MODE ==========
    st.markdown(
        '<div class="hero"><h1>🧠 Model Visualization</h1>'
        '<p>See how the recommendation engine perceives movie similarity</p></div>',
        unsafe_allow_html=True,
    )

    # Movie selector
    selected_movie_vis = st.selectbox(
        "🔎 Select a movie to explore",
        movie_titles,
        index=movie_titles.index("Avatar") if "Avatar" in movie_titles else 0,
        key="vis_selected_movie",
    )

    # Generate recommendations
    with st.spinner("Loading recommendations..."):
        recs = recommend(selected_movie_vis, top_k=5)
        rec_titles = [r['title'] for r in recs]
        rec_scores = [r['score'] for r in recs]

    st.markdown("&nbsp;")

    # Visualization tabs
    tab_network, tab_tsne = st.tabs(["🌐 Similarity Network", "📈 Vector Space (t-SNE)"])

    with tab_network:
        st.markdown(f"### Network: {selected_movie_vis}")
        st.markdown("""
        Each edge represents cosine similarity between movies.
        Pink (center) = your selected movie, Purple = recommendations.
        Edge thickness = similarity strength.
        """)

        fig_network = create_network_graph(selected_movie_vis, rec_titles, rec_scores)
        st.plotly_chart(fig_network, use_container_width=True)

        # Show similarity scores
        st.markdown("### Similarity Scores")
        scores_df = pd.DataFrame({
            'Movie': rec_titles,
            'Similarity Score': [f"{s:.4f}" for s in rec_scores],
            'Match %': [f"{s*100:.1f}%" for s in rec_scores],
        })
        st.dataframe(scores_df, use_container_width=True, hide_index=True)

    with tab_tsne:
        st.markdown("### Movie Vector Space")
        st.markdown("""
        This shows how the model understands all 4,806 movies in 2D space.
        - **Pink outline** = your selected movie
        - **Purple outline** = recommendations
        - **Colors** = primary genre
        - **Proximity** = content similarity

        Hover over points to see movie titles. Recommendation movies should cluster nearby.
        """)

        with st.spinner("Computing t-SNE embedding (first load may take 30s)..."):
            tsne_embedding = compute_tsne_embedding(similarity)
            fig_tsne = create_tsne_scatter(tsne_embedding, movies, selected_movie_vis, rec_titles)

        st.plotly_chart(fig_tsne, use_container_width=True)

        st.info(
            "💡 **Why t-SNE?** It reduces 5000 dimensions → 2D while preserving "
            "local structure. Movies close in this space are similar in the model's view."
        )

elif app_mode == "Demo":
    # ========== DEMO MODE ==========
    st.markdown(
        '<div class="hero"><h1>🎬 CineMatch</h1>'
        '<p>Discover your next favourite film — driven by content similarity and review sentiment</p></div>',
        unsafe_allow_html=True,
    )

    # Movie picker + preview
    selected_movie = st.selectbox(
        "🔎 Search or select a movie",
        movie_titles,
        index=movie_titles.index("Avatar") if "Avatar" in movie_titles else 0,
        key="selected_movie",
    )

    selected_id = int(movies[movies['title'] == selected_movie].iloc[0].movie_id)
    selected_details = fetch_movie_details(selected_id)

    prev_col1, prev_col2 = st.columns([1, 2.4])
    with prev_col1:
        st.image(selected_details['poster'], use_container_width=True)
    with prev_col2:
        st.markdown(
            f"""
            <div class="selected-card">
                <div class="selected-title">{selected_movie}</div>
                <div class="selected-meta">
                    ⭐ <b>{selected_details['rating']:.1f}</b> / 10
                    &nbsp;•&nbsp; 📅 {selected_details['release_date']}
                    &nbsp;•&nbsp; ⏱️ {selected_details['runtime']} min
                </div>
                <div>{"".join(f'<span class="genre-pill">{g}</span>' for g in selected_details['genres'])}</div>
                <p class="selected-overview" style="margin-top:0.9rem;">{selected_details['overview']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("&nbsp;")

    # Tabs
    tab_rec, tab_sent, tab_reviews = st.tabs(["🎯 Recommendations", "📊 Sentiment Pulse", "✍️ Reviews"])

    with tab_rec:
        if st.button("🎥 Generate Recommendations", key="btn_rec"):
            with st.spinner("Finding similar movies..."):
                st.session_state.recs = recommend(selected_movie, top_k)

        if "recs" in st.session_state and st.session_state.recs:
            st.markdown(f"### Top {len(st.session_state.recs)} picks similar to **{selected_movie}**")
            recs = st.session_state.recs
            per_row = 5
            for row_start in range(0, len(recs), per_row):
                row = recs[row_start:row_start + per_row]
                cols = st.columns(per_row)
                for col, item in zip(cols, row):
                    with col:
                        st.markdown(
                            f"""
                            <div class="movie-card">
                                <img src="{item['poster']}" alt="{item['title']}"/>
                                <div class="card-body">
                                    <div class="card-title">{item['title']}</div>
                                    <div class="match-score">🎯 {item['score'] * 100:.0f}% match</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.info("👆 Pick a movie above and click **Generate Recommendations** to start.")

    with tab_sent:
        if "recs" not in st.session_state:
            st.info("Generate recommendations first to see review sentiment.")
        else:
            if st.button("🧠 Run Sentiment Analysis", key="btn_sent"):
                with st.spinner("Fetching and analysing TMDB reviews..."):
                    sentiments = []
                    for item in st.session_state.recs:
                        reviews = fetch_reviews(item['title'])
                        avg, label, polarities = analyze_sentiment(reviews)
                        sentiments.append({
                            'title': item['title'],
                            'poster': item['poster'],
                            'avg': avg,
                            'label': label,
                            'polarities': polarities,
                            'review_count': len(reviews),
                        })
                    st.session_state.sentiments = sentiments

            if "sentiments" in st.session_state:
                sentiments = st.session_state.sentiments

                st.markdown("### Sentiment per recommended movie")
                per_row = 5
                for row_start in range(0, len(sentiments), per_row):
                    row = sentiments[row_start:row_start + per_row]
                    cols = st.columns(per_row)
                    for col, s in zip(cols, row):
                        with col:
                            avg_text = f"{s['avg']:.2f}" if s['avg'] is not None else "—"
                            badge_class = sentiment_class(s['avg'])
                            st.markdown(
                                f"""
                                <div class="movie-card">
                                    <img src="{s['poster']}" alt="{s['title']}"/>
                                    <div class="card-body">
                                        <div class="card-title">{s['title']}</div>
                                        <span class="sentiment-badge {badge_class}">{s['label']} • {avg_text}</span>
                                        <div class="match-score" style="margin-top:0.4rem;">
                                            💬 {s['review_count']} review{'s' if s['review_count'] != 1 else ''}
                                        </div>
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                scored = [s for s in sentiments if s['avg'] is not None]
                if scored:
                    st.markdown("### 📈 Average polarity (-1 negative → +1 positive)")
                    chart_df = pd.DataFrame(
                        {'Polarity': [s['avg'] for s in scored]},
                        index=[s['title'] for s in scored],
                    )
                    st.bar_chart(chart_df, height=320)

    with tab_reviews:
        if "recs" not in st.session_state:
            st.info("Generate recommendations first to browse reviews.")
        else:
            rec_titles = [r['title'] for r in st.session_state.recs]
            review_pick = st.selectbox(
                "Select a recommended movie to read reviews",
                rec_titles,
                key="review_pick",
            )

            show_all = st.checkbox("Show all available reviews", value=False)
            limit = 50 if show_all else 5

            if st.button("📖 Load Reviews", key="btn_reviews"):
                with st.spinner(f"Fetching reviews for **{review_pick}**..."):
                    reviews = fetch_reviews(review_pick, limit=limit)
                    avg, label, polarities = analyze_sentiment(reviews)
                    st.session_state.review_data = {
                        'title': review_pick,
                        'reviews': reviews,
                        'avg': avg,
                        'label': label,
                        'polarities': polarities,
                    }

            rd = st.session_state.get("review_data")
            if rd and rd['title'] == review_pick:
                if not rd['reviews']:
                    st.warning("📝 No reviews available for this movie on TMDB.")
                else:
                    badge_class = sentiment_class(rd['avg'])
                    avg_text = f"{rd['avg']:.2f}" if rd['avg'] is not None else "—"
                    st.markdown(
                        f"""
                        <div class="selected-card" style="margin-bottom:1rem;">
                            <div class="selected-title" style="font-size:1.2rem;">📊 Overall sentiment</div>
                            <span class="sentiment-badge {badge_class}">{rd['label']} • {avg_text}</span>
                            &nbsp;<span style="color:#94a3b8; font-size:0.85rem;">across {len(rd['reviews'])} review{'s' if len(rd['reviews']) != 1 else ''}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    for i, (text, pol) in enumerate(zip(rd['reviews'], rd['polarities']), 1):
                        pol_class = sentiment_class(pol)
                        pol_label = "Positive 😊" if pol > 0.1 else "Negative 😞" if pol < -0.1 else "Neutral 😐"
                        with st.expander(f"Review #{i} — {pol_label} ({pol:+.2f})", expanded=(i == 1)):
                            st.markdown(text)

else:
    # ========== PREPROCESSING MODE ==========
    st.markdown(
        '<div class="hero"><h1>📊 Data Preprocessing Pipeline</h1>'
        '<p>Explore the datasets and transformation steps</p></div>',
        unsafe_allow_html=True,
    )

    raw_movies, raw_credits = load_raw_data()

    if raw_movies is None:
        st.error("Raw CSV files not found.")
        st.stop()

    eda_stats = compute_eda_stats(raw_movies, raw_credits)

    # Data Overview
    st.markdown("## 📈 Data Overview")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Raw Movies Dataset", f"{eda_stats['raw_movies']:,} rows")
    col_b.metric("Credits Dataset", f"{eda_stats['raw_credits']:,} rows")
    col_c.metric("After Merge", f"{eda_stats['merged_rows']:,} rows")

    st.divider()

    # Raw Datasets
    st.markdown("## 1️⃣ Raw Datasets")

    tab_movies, tab_credits = st.tabs(["Movies CSV", "Credits CSV"])

    with tab_movies:
        st.markdown(f"**Shape:** {raw_movies.shape[0]:,} rows × {raw_movies.shape[1]} columns")
        st.markdown("**Key Columns:**")
        st.write(raw_movies[['title', 'overview', 'genres', 'keywords', 'budget', 'revenue', 'vote_average']].head(10))
        with st.expander("View full dataset"):
            st.dataframe(raw_movies, use_container_width=True, height=400)

    with tab_credits:
        st.markdown(f"**Shape:** {raw_credits.shape[0]:,} rows × {raw_credits.shape[1]} columns")
        st.markdown("**Key Columns:**")
        st.write(raw_credits[['movie_id', 'title', 'cast', 'crew']].head(10))
        with st.expander("View full dataset"):
            st.dataframe(raw_credits, use_container_width=True, height=400)

    st.divider()

    # Preprocessing Steps
    st.markdown("## 2️⃣ Preprocessing Steps")

    with st.expander("Step 1: Load & Merge", expanded=True):
        st.markdown("""
        **Action:** Merge movies and credits on `title` column

        - Movies: 4803 rows × 20 columns
        - Credits: 4803 rows × 3 columns
        - Result: 4806 rows × 23 columns (slight increase due to duplicate handling)
        """)

    with st.expander("Step 2: Drop Missing Values"):
        st.markdown("""
        **Action:** Remove rows with null values in key columns

        - Ensures data quality
        - Final dataset: **4806 movies**
        """)

    with st.expander("Step 3: Parse JSON Columns"):
        st.markdown("""
        **Action:** Extract values from JSON-formatted columns using `ast.literal_eval()`

        - **genres**: Extract `name` field → `[Action, Drama, Thriller]`
        - **keywords**: Extract tags → `[spy, secret agent, mi6]`
        - **cast**: Extract top 3 actor names → `[Daniel Craig, Christoph Waltz, Léa Seydoux]`
        - **crew**: Filter by `job == 'Director'` → `[Sam Mendes]`

        **Why:** Converts unstructured JSON strings into clean lists for vectorization
        """)

    with st.expander("Step 4: Remove Spaces from Names"):
        st.markdown("""
        **Action:** Collapse multi-word tokens with spaces

        Example transformations:
        - `Sam Worthington` → `SamWorthington`
        - `Science Fiction` → `ScienceFiction`
        - `east india trading` → `eastindiatrading`

        **Why:** Prevents the vectorizer from splitting compound names/terms into separate features
        """)

    with st.expander("Step 5: Build Unified Tags Column"):
        st.markdown("""
        **Action:** Concatenate all features into a single text field per movie

        ```
        tags = overview_words + genres + keywords + cast + crew
        ```

        **Example:**
        > "In the 22nd century a paraplegic Marine is dispatched to the moon...
        > Action Adventure Fantasy ScienceFiction cultureclash future spacewar
        > SamWorthington ZoeSaldana SigourneyWeaver JamesCameron"

        **Why:** Rich, multi-faceted representation combining plot, theme, cast, director
        """)

    with st.expander("Step 6: Vectorization (CountVectorizer)"):
        st.markdown("""
        **Action:** Convert tags text into a term-frequency matrix

        **Settings:**
        - `max_features=5000` — Keep 5,000 most frequent tokens
        - `stop_words='english'` — Remove common words (the, is, of, etc.)

        **Output:** Matrix shape **(4806 × 5000)**

        **Why:**
        - TF vectorizer captures word importance by frequency
        - Captures what matters: rare words (actor names, director, unique plot points) score high
        - Stops common words from diluting the signal
        """)

    with st.expander("Step 7: Compute Cosine Similarity"):
        st.markdown("""
        **Action:** Calculate pairwise similarity between all movie vectors

        **Formula:**
        ```
        similarity(A, B) = dot(A, B) / (||A|| * ||B||)
        ```

        **Output:** Matrix shape **(4806 × 4806)**

        **Properties:**
        - Diagonal is 1.0 (a movie is 100% similar to itself)
        - Symmetric (similarity(A, B) = similarity(B, A))
        - Values range [0, 1] where 1 = identical content, 0 = no overlap

        **Usage:** To find top-K similar movies to movie[idx], rank by scores in similarity[idx]
        """)

    st.divider()

    # Feature Distributions
    st.markdown("## 3️⃣ Feature Distributions")

    st.markdown("### 🎭 Top 10 Genres")
    if eda_stats['genres_top']:
        genres, counts = zip(*eda_stats['genres_top'])
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#1a1a2e')
        ax.barh(genres, counts, color='#8b5cf6', edgecolor='#2d2d44')
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='#cbd5e1')
        ax.set_xlabel('Count', color='#cbd5e1', fontsize=11)
        ax.set_title('Genre Distribution', color='#cbd5e1', fontsize=12, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_color('#2d2d44')
        st.pyplot(fig, use_container_width=True)

    st.markdown("### 🔑 Top 10 Keywords")
    if eda_stats['keywords_top']:
        keywords, counts = zip(*eda_stats['keywords_top'])
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#1a1a2e')
        ax.barh(keywords, counts, color='#ec4899', edgecolor='#2d2d44')
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='#cbd5e1')
        ax.set_xlabel('Count', color='#cbd5e1', fontsize=11)
        ax.set_title('Keyword Distribution', color='#cbd5e1', fontsize=12, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_color('#2d2d44')
        st.pyplot(fig, use_container_width=True)

    st.markdown("### ⭐ Top 10 Actors")
    if eda_stats['cast_top']:
        actors, counts = zip(*eda_stats['cast_top'])
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#1a1a2e')
        ax.barh(actors, counts, color='#a78bfa', edgecolor='#2d2d44')
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='#cbd5e1')
        ax.set_xlabel('Movies', color='#cbd5e1', fontsize=11)
        ax.set_title('Actor Frequency', color='#cbd5e1', fontsize=12, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_color('#2d2d44')
        st.pyplot(fig, use_container_width=True)

    st.markdown("### 📝 Overview Text Length Distribution")
    if len(eda_stats['overview_lengths']) > 0:
        fig, ax = plt.subplots(figsize=(10, 4), facecolor='#1a1a2e')
        ax.hist(eda_stats['overview_lengths'], bins=40, color='#6366f1', edgecolor='#2d2d44', alpha=0.8)
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='#cbd5e1')
        ax.set_xlabel('Character Count', color='#cbd5e1', fontsize=11)
        ax.set_ylabel('Frequency', color='#cbd5e1', fontsize=11)
        ax.set_title('Overview Length Distribution', color='#cbd5e1', fontsize=12, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_color('#2d2d44')
        st.pyplot(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Avg Length", f"{eda_stats['overview_lengths'].mean():.0f} chars")
        col2.metric("Min Length", f"{eda_stats['overview_lengths'].min():.0f} chars")
        col3.metric("Max Length", f"{eda_stats['overview_lengths'].max():.0f} chars")
