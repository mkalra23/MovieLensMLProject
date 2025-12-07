import matplotlib.pyplot as plt

plt.figure(figsize=(14, 4))

# Title
plt.title("Model Pipeline Overview", fontsize=22, pad=20)

# Pipeline text blocks, centered and evenly spaced
plt.text(0.15, 0.5, "Input Features\n(user_id, movie_id)", fontsize=16, ha="center")
plt.text(0.50, 0.5, "One Hot Encoding", fontsize=16, ha="center")
plt.text(0.85, 0.5, "Model\n(Logistic Regression\nor\nRandom Forest)", fontsize=16, ha="center")

# Arrows
plt.annotate("", xy=(0.38, 0.5), xytext=(0.22, 0.5),
             arrowprops=dict(arrowstyle="->", lw=2))
plt.annotate("", xy=(0.72, 0.5), xytext=(0.58, 0.5),
             arrowprops=dict(arrowstyle="->", lw=2))

# Remove axes
plt.axis("off")

plt.tight_layout()
plt.show()