import pandas as pd
import matplotlib.pyplot as plt
from movielens_dataset import MovieLensDataset

dataset = MovieLensDataset("ml-100k/u.data")
dataset.load()
dataset.create_binary_labels()

counts = dataset.df["rating"].value_counts().sort_index()

plt.figure(figsize=(6,4))
plt.bar(counts.index, counts.values, color="skyblue")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.title("Rating Distribution (MovieLens 100k)")
plt.tight_layout()
plt.show()