import matplotlib.pyplot as plt
import numpy as np

# Metrics from your printed results
logreg = [0.7138, 0.7243, 0.7800, 0.7512]
rf =     [0.6977, 0.7183, 0.7472, 0.7324]

labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8,4))
plt.bar(x - width/2, logreg, width, label="Logistic Regression", color="steelblue")
plt.bar(x + width/2, rf, width, label="Random Forest", color="orange")

plt.xticks(x, labels)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.ylim(0.6, 0.82)
plt.legend()
plt.tight_layout()
plt.show()