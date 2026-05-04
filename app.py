import pickle
import streamlit as st
import requests
import streamlit as st
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from tmdbv3api import TMDb, Movie


def fetch_poster(movie_id):
    url = "https://api.themoviedb.org/3/movie/{}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US".format(movie_id)
    data = requests.get(url)
    data = data.json()
    poster_path = data['poster_path']
    full_path = "https://image.tmdb.org/t/p/w500/" + poster_path
    return full_path

def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    recommended_movie_names = []
    recommended_movie_posters = []
    for i in distances[1:6]:
        # fetch the movie poster
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movie_posters.append(fetch_poster(movie_id))
        recommended_movie_names.append(movies.iloc[i[0]].title)

    return recommended_movie_names,recommended_movie_posters


st.header('Movie Recommender System')
movies = pickle.load(open('model/movie_list.pkl','rb'))
similarity = pickle.load(open('model/similarity.pkl','rb'))

movie_list = movies['title'].values
selected_movie = st.selectbox(
    "Type or select a movie from the dropdown",
    movie_list
)

if st.button('Show Recommendation'):
    recommended_movie_names,recommended_movie_posters = recommend(selected_movie)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(recommended_movie_names[0])
        st.image(recommended_movie_posters[0])
    with col2:
        st.text(recommended_movie_names[1])
        st.image(recommended_movie_posters[1])

    with col3:
        st.text(recommended_movie_names[2])
        st.image(recommended_movie_posters[2])
    with col4:
        st.text(recommended_movie_names[3])
        st.image(recommended_movie_posters[3])
    with col5:
        st.text(recommended_movie_names[4])
        st.image(recommended_movie_posters[4])

if st.button('Show Sentiment Analysis'):
    recommended_movie_names,recommended_movie_posters = recommend(selected_movie)
    st.subheader("Sentiment Analysis of the  reviews")
    # --- TMDB Setup ---
    tmdb = TMDb()
    tmdb.api_key = 'd3ad6ecb2f316b362be3f9a976788936'
    movie = Movie()

    from textblob import TextBlob

# Create columns for displaying 5 recommended movies with sentiment
    col1, col2, col3, col4, col5 = st.columns(5)
    cols = [col1, col2, col3, col4, col5]

    for i in range(5):
        with cols[i]:
            st.text(recommended_movie_names[i])
            st.image(recommended_movie_posters[i])

            # --- Sentiment Analysis for the movie ---
            try:
                movie_result = movie.search(recommended_movie_names[i])
                if not movie_result:
                    st.write("❌ Movie not found on TMDB.")
                    continue

                movie_id = movie_result[0].id
                reviews = movie.reviews(movie_id)

                if not reviews:
                    st.write("📝 No reviews available.")
                    continue

                # Get top 3–5 reviews for faster performance
                reviews = list(movie.reviews(movie_id))  # Convert Result to list
                texts = [r.content if hasattr(r, 'content') else str(r) for r in reviews[:5]]


                polarities = [TextBlob(text).sentiment.polarity for text in texts]
                avg_polarity = sum(polarities) / len(polarities)

                # Label sentiment
                sentiment_label = (
                    "Positive 😊" if avg_polarity > 0.1 else
                    "Negative 😞" if avg_polarity < -0.1 else
                    "Neutral 😐"
                )

                st.markdown(f"**Sentiment:** {sentiment_label} ({avg_polarity:.2f})")

            except Exception as e:
                st.write("⚠️ Error:", str(e))
            
    # Dropdown + Show Reviews Button
st.markdown("### 📋 Show Reviews and Sentiment for a Recommended Movie")

# Dropdown for selecting a recommended movie
recommended_movie_names,recommended_movie_posters = recommend(selected_movie)
selected_movie = st.selectbox("Choose a movie:", recommended_movie_names)

# Button to fetch and show reviews
if st.button("Show Reviews and Sentiment"):
    try:
        tmdb = TMDb()
        tmdb.api_key = 'd3ad6ecb2f316b362be3f9a976788936'
        movie = Movie()
        movie_result = movie.search(selected_movie)
        if not movie_result:
            st.error("❌ Movie not found on TMDB.")
        else:
            movie_id = movie_result[0].id
            reviews = list(movie.reviews(movie_id))

            if not reviews:
                st.warning("📝 No reviews available for this movie.")
            else:
                # Extract review texts safely
                texts = []
                for r in reviews[:5]:
                    if hasattr(r, "content"):
                        texts.append(r.content)
                    elif isinstance(r, str):
                        texts.append(r)
                    else:
                        texts.append(str(r))

                # Display reviews
                st.markdown("#### ✍️ Top 5 Reviews")
                for i, text in enumerate(texts):
                    st.markdown(f"**Review {i+1}:** {text}")

                # Sentiment analysis
                polarities = [TextBlob(text).sentiment.polarity for text in texts]
                avg_polarity = sum(polarities) / len(polarities) if polarities else 0

                sentiment_label = (
                    "Positive 😊" if avg_polarity > 0.1 else
                    "Negative 😞" if avg_polarity < -0.1 else
                    "Neutral 😐"
                )

                st.markdown(f"### 📊 Sentiment: {sentiment_label} ({avg_polarity:.2f})")
    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")
