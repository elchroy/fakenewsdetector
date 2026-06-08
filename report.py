import seaborn as sns
import matplotlib.pyplot as plt

def plot_confusion_matrix(cm):
    sns.heatmap(cm, annot=True, fmt="d")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()