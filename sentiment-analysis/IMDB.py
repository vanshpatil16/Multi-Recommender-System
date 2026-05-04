from imdb import IMDb
ia = IMDb()
movie = ia.search_movie('Inception')[0]
ia.update(movie, 'reviews')
reviews = movie.get('reviews')
print(f"Reviews for {movie['title']}:")
print(reviews)
print(reviews[0]['content'] if reviews else "No reviews found.")
