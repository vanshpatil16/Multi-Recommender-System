import streamlit as st
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from tmdbv3api import TMDb, Movie

# --- TMDB Setup ---
tmdb = TMDb()
tmdb.api_key = 'd3ad6ecb2f316b362be3f9a976788936'
movie = Movie()

# --- Streamlit Page Config ---
st.set_page_config(page_title="🎬 Movie Review Sentiment Analyzer", layout="wide")
st.title("🎬 Movie Review Sentiment Analysis")

# --- Movie Search ---
movie_title = st.text_input("Enter Movie Name (e.g., Inception):", value="Inception")

# Button to fetch reviews from TMDB
if st.button("Fetch Reviews from TMDB"):
    with st.spinner("Fetching reviews..."):
        try:
            results = movie.search(movie_title)
            if not results:
                st.error("❌ Movie not found. Try another name.")
            else:
                movie_id = results[0].id
                fetched_reviews = movie.reviews(movie_id)

                if not fetched_reviews:
                    st.warning("No reviews found for this movie on TMDB.")
                else:
                    review_list = [r.content for r in fetched_reviews]
                    full_review_text = "\n\n---\n\n".join(review_list)

                    st.subheader("📝 TMDB Reviews")
                    st.text_area("Fetched Reviews", full_review_text, height=300)

                    # --- Sentiment Analysis for each review ---
                    st.subheader("🧠 Sentiment Analysis (Review-wise)")
                    polarity_scores = []
                    for idx, review in enumerate(review_list, 1):
                        blob = TextBlob(review)
                        polarity = blob.sentiment.polarity
                        sentiment = (
                            "Positive 😊" if polarity > 0.1
                            else "Negative 😞" if polarity < -0.1
                            else "Neutral 😐"
                        )
                        polarity_scores.append(polarity)
                        st.markdown(f"**Review {idx}:** {sentiment} (Polarity: {polarity:.2f})")

                    # --- Overall/Average Sentiment ---
                    avg_polarity = sum(polarity_scores) / len(polarity_scores)
                    overall_sentiment = (
                        "Overall Sentiment: Positive 😊"
                        if avg_polarity > 0.1
                        else "Overall Sentiment: Negative 😞"
                        if avg_polarity < -0.1
                        else "Overall Sentiment: Neutral 😐"
                    )
                    st.subheader("📊 Average Sentiment")
                    st.markdown(f"**{overall_sentiment}** (Average Polarity: {avg_polarity:.2f})")

                    # --- WordCloud ---
                    st.subheader("☁ Word Cloud of All Reviews")
                    wc = WordCloud(width=800, height=400, background_color='white').generate(full_review_text)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

# --- OR: Manual Input Analysis ---
st.markdown("---")
st.subheader("✍️ OR Manually Paste a Review Below:")
manual_review = st.text_area("Paste your movie review here:", height=200)

if st.button("Analyze Manual Review"):
    if manual_review.strip() == "":
        st.warning("Please paste a review first.")
    else:
        blob = TextBlob(manual_review)
        polarity = blob.sentiment.polarity
        sentiment = (
            "Positive 😊" if polarity > 0.1
            else "Negative 😞" if polarity < -0.1
            else "Neutral 😐"
        )
        st.markdown(f"**Sentiment:** {sentiment}")
        st.markdown(f"**Polarity Score:** {polarity:.2f}")
