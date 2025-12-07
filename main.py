from movielens_dataset import MovieLensDataset
from modeling import run_simple_models


def main():
    # Load dataset
    dataset = MovieLensDataset("ml-100k/u.data")
    dataset.load()
    dataset.load_movies()
    dataset.create_binary_labels()

    # Basic summaries
    dataset.summary()
    print()
    print("Top movies:")
    dataset.show_top_movies(top_n=10)

    # Train and evaluate models
    run_simple_models(dataset)


if __name__ == "__main__":
    main()