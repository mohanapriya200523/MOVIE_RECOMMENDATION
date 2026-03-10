
# Movie Recommendation System 


import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading data... Please wait.")


movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")


movies = movies.merge(credits, on="title")

movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords']]
movies.dropna(inplace=True)

movies['title_lower'] = movies['title'].str.lower()

movies['tags'] = movies['overview'] + " " + movies['genres'] + " " + movies['keywords']

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)

print("✅ System Ready!")
print("Type a movie name to get recommendations.")

def recommend(movie_name):

    movie_name = movie_name.lower()

    if movie_name not in movies['title_lower'].values:
        print("\n❌ Movie not found.")
        print("\nTry one of these movies:\n")
        print(movies['title'].head(10).to_string(index=False))
        return

    movie_index = movies[movies['title_lower'] == movie_name].index[0]
    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\n🎬 Recommended Movies:\n")

    for i in movie_list:
        print(movies.iloc[i[0]].title)

while True:

    print("\nEnter movie name (or type 'exit'):")
    user_input = input().strip()

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    recommend(user_input)