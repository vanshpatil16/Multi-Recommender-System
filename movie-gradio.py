import gradio as gr
import pickle
import requests
from textblob import TextBlob
from tmdbv3api import TMDb, Movie

# --- Load model data ---
movies = pickle.load(open('model/movie_list.pkl', 'rb'))
similarity = pickle.load(open('model/similarity.pkl', 'rb'))
movie_list = movies['title'].values.tolist()

# --- TMDb setup ---
tmdb = TMDb()
tmdb.api_key = 'd3ad6ecb2f316b362be3f9a976788936'
movie_api = Movie()

# --- Utility functions ---
def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US"
    data = requests.get(url).json()
    poster_path = data.get('poster_path')
    return "https://image.tmdb.org/t/p/w500/" + poster_path if poster_path else "https://via.placeholder.com/300x450?text=No+Image"

def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    names, posters = [], []
    for i in distances[1:6]:
        movie_id = movies.iloc[i[0]].movie_id
        names.append(movies.iloc[i[0]].title)
        posters.append(fetch_poster(movie_id))
    return names, posters

def sentiment_analysis(movie_title, all_reviews=False):
    result = movie_api.search(movie_title)
    if not result:
        return f"❌ Movie '{movie_title}' not found.", [], ""

    reviews = movie_api.reviews(result[0].id)
    if not reviews:
        return f"📝 No reviews found for '{movie_title}'.", [], ""

    review_list = [r.content if hasattr(r, "content") else str(r) for r in list(reviews)]
    selected_reviews = review_list if all_reviews else review_list[:5]

    polarities = [TextBlob(text).sentiment.polarity for text in selected_reviews]
    avg_polarity = sum(polarities) / len(polarities)

    sentiment = (
        "Positive 😊" if avg_polarity > 0.1 else
        "Negative 😞" if avg_polarity < -0.1 else
        "Neutral 😐"
    )

    return f"📊 Sentiment: {sentiment} ({avg_polarity:.2f})", selected_reviews, sentiment

def display_recommendations_and_update_dropdown(movie_name):
    recommended_names, recommended_posters = recommend(movie_name)

    html_output = "<div style='display:flex; gap:15px;'>"
    for name, poster in zip(recommended_names, recommended_posters):
        html_output += f"""
            <div style='text-align:center'>
                <img src='{poster}' width='120' style='border-radius:10px;'><br>
                <p style='font-size:12px;'>{name}</p>
            </div>
        """
    html_output += "</div>"

    return html_output, gr.update(choices=recommended_names, value=recommended_names[0])



def show_reviews_for_recommended(movie_name, show_all=False):
    sentiment_msg, reviews, _ = sentiment_analysis(movie_name, all_reviews=show_all)
    formatted = f"{sentiment_msg}\n\n"
    for i, review in enumerate(reviews):
        formatted += f"**Review {i+1}:** {review}\n\n"
    return formatted

def download_report(movie_name):
    sentiment_msg, reviews, _ = sentiment_analysis(movie_name, all_reviews=True)
    content = f"{sentiment_msg}\n\n"
    for i, review in enumerate(reviews):
        content += f"Review {i+1}:\n{review}\n\n"

    path = "sentiment_report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path

# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("# 🎬 Movie Recommender with Sentiment Analysis")

    movie_dropdown = gr.Dropdown(label="🎞️ Select a base movie", choices=movie_list)

    with gr.Row():
        rec_button = gr.Button("🎥 Show Recommendations")

    recommendation_output = gr.HTML()
    recommended_dropdown = gr.Dropdown(label="🎯 Choose a Recommended Movie", choices=[], allow_custom_value=True)

    show_all_toggle = gr.Checkbox(label="Show all reviews", value=False)

    sentiment_button = gr.Button("🧠 Show Reviews and Sentiment")
    review_output = gr.Markdown()

    download_button = gr.Button("⬇️ Download Sentiment Report")
    download_file = gr.File(label="📁 Your report")

    # --- Event Bindings ---
    rec_button.click(
        display_recommendations_and_update_dropdown,
        inputs=movie_dropdown,
        outputs=[recommendation_output, recommended_dropdown]
    )

    sentiment_button.click(
        fn=show_reviews_for_recommended,
        inputs=[recommended_dropdown, show_all_toggle],
        outputs=review_output
    )



# --- Launch App ---
demo.launch()
