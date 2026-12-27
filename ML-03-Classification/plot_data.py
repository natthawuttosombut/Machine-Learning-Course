
import os
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR
from preprocess import drop_high_missing_columns

PLOT_DIR = os.path.join(BASE_DIR, "result_plot") ######

CLASS_NAMES = ["AFF", "ARR", "CHF", "NSR"]
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def plot_missing(df):
   
    missing = df.isna().mean() * 100
    missing = missing[missing > 0].sort_values()
    plt.figure(figsize=(9, 5))
    bars = plt.barh(missing.index, missing.values, color="steelblue")
    plt.bar_label(bars, fmt="%.1f%%", padding=3)
    plt.axvline(30, color="red", linestyle="--", label="Cut-off 30%")
    plt.title("Columns with missing values")
    plt.xlabel("Missing (%)")
    plt.xlim(0, 85)
    plt.legend(loc="lower right")
    save_fig("02_missing.png")


def plot_histogram(df):
    features = df.drop(columns=["RECORD", "ECG_signal"])
    features.hist(bins=30, figsize=(20, 18), layout=(7, 7),
                  color="steelblue", edgecolor="black", grid=False)
    plt.suptitle("Histogram of each feature (45 features)", fontsize=18, y=0.995)
    save_fig("02_histogram.png")


def plot_heart_rate(df):
    mean_rate = df.groupby("ECG_signal")["hbpermin"].mean()[CLASS_NAMES]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, mean_rate.values, color=CLASS_COLORS)
    plt.bar_label(bars, fmt="%.1f", padding=3)
    plt.title("Average heart rate by class")
    plt.ylabel("Beats per minute")
    plt.ylim(0, 110)
    save_fig("02_heart_rate.png")


def plot_class_distribution(df):
  
    count = df["ECG_signal"].value_counts()[CLASS_NAMES]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, count.values, color=CLASS_COLORS)
    plt.bar_label(bars, padding=3)
    plt.title("Class distribution")
    plt.ylabel("Count")
    plt.ylim(0, 350)
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(df):
    cols = ["NNTot", "RTdis", "RRmean", "hbpermin", "Pseg", "QRSseg"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x="ECG_signal", y=col, data=df, ax=ax, order=CLASS_NAMES,
                    hue="ECG_signal", hue_order=CLASS_NAMES,
                    palette=CLASS_COLORS, legend=False)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
    plt.suptitle("Features by class")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()

    plot_missing(df)
    plot_class_distribution(df)

    clean, _ = drop_high_missing_columns(df)
    plot_histogram(clean)
    plot_heart_rate(clean)
    plot_boxplot_by_class(clean)


if __name__ == "__main__":
    main()
