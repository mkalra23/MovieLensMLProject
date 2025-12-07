from pathlib import Path
import pandas as pd


class MovieLensDataset:
    def __init__(self, ratings_path: str):
        self.ratings_path = Path(ratings_path)
        self.df = None
        self.movies_df = None

    def load(self):
        col_names = ["user_id", "movie_id", "rating", "timestamp"]
        self.df = pd.read_csv(
            self.ratings_path,
            sep="\t",
            names=col_names,
            engine="python"
        )

    def load_movies(self):
        movies_path = self.ratings_path.parent / "u.item"

        col_names = [
            "movie_id", "title", "release_date", "video_release_date",
            "imdb_url", "unknown", "Action", "Adventure", "Animation",
            "Children's", "Comedy", "Crime", "Documentary", "Drama",
            "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
            "Romance", "Sci-Fi", "Thriller", "War", "Western",
        ]

        self.movies_df = pd.read_csv(
            movies_path,
            sep="|",
            header=None,
            names=col_names,
            encoding="latin-1"
        )

    def create_binary_labels(self, threshold: int = 4):
        if self.df is None:
            raise ValueError("Call load() first.")
        self.df["liked"] = (self.df["rating"] >= threshold).astype(int)

    def summary(self):
        print("Basic MovieLens 100k summary")
        print(f"Total ratings: {len(self.df)}")
        print(f"Total users:   {self.df['user_id'].nunique()}")
        print(f"Total movies:  {self.df['movie_id'].nunique()}")

        print("\nRating distribution:")
        counts = self.df["rating"].value_counts().sort_index()
        for rating, cnt in counts.items():
            print(f"  Rating {rating}: {cnt}")

        if "liked" in self.df.columns:
            print("\nBinary label counts (liked column):")
            print(self.df["liked"].value_counts().rename_axis("liked").to_frame("count"))

    def show_top_movies(self, top_n=10):
        counts = self.df.groupby("movie_id")["rating"].count().rename("num_ratings")
        avg_r = self.df.groupby("movie_id")["rating"].mean().rename("avg_rating")
        pop = pd.concat([counts, avg_r], axis=1).sort_values("num_ratings", ascending=False).head(top_n)

        if self.movies_df is not None:
            pop = pop.merge(self.movies_df[["movie_id", "title"]], left_index=True, right_on="movie_id")
            pop = pop[["movie_id", "title", "num_ratings", "avg_rating"]]

        print("\nTop movies:")
        print(pop)

    def get_base_model_frame(self):
        return self.df[["user_id", "movie_id", "rating", "liked"]].copy()