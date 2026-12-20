
import os  
import numpy as np  
import pandas as pd 
import matplotlib.pyplot as plt 
from matplotlib.colors import ListedColormap  
from matplotlib.patches import Patch  

out_dir = "RESULT_DATA"  
fig_dir = "FIGURES" 
fs = 128  
window_sec = 4  
region_order = ["Frontal", "Central", "Temporal", "Parietal", "Occipital"]  
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]  


def save(name):  
    plt.tight_layout()  
    plt.savefig(os.path.join(fig_dir, name), dpi=150)  
    plt.close()  
    print("Saved ->", os.path.join(fig_dir, name)) 


def plot_raw_signal(): 
    raw = pd.read_csv(os.path.join(out_dir, "eeg_raw.csv"))  
    signal_cols = [c for c in raw.columns if c.startswith("x")]  
    time = np.arange(len(signal_cols)) / fs 

    fig, axes = plt.subplots(len(region_order), 1, figsize=(12, 10), sharex=True) 
    for i, region in enumerate(region_order): 
        row = raw[(raw["region"] == region) & (raw["window"] == 0)].iloc[0] 
        axes[i].plot(time, row[signal_cols].values, color=colors[i], linewidth=0.6)  
        axes[i].set_title(region + "  (" + row["file"] + ")", fontsize=10)  
        axes[i].set_ylabel("Amplitude") 
    axes[-1].set_xlabel("Time (s)") 
    plt.suptitle("Raw EEG signal: one 4-second segment from each brain region")  
    save("1_raw_signal.png")  


def plot_feature_boxplot(): 
    feat = pd.read_csv(os.path.join(out_dir, "eeg_features.csv")) 
    res = pd.read_csv(os.path.join(out_dir, "cluster_result.csv"))  
    feat = feat.merge(res[["file", "cluster"]], on="file")  
    show = ["std", "line_length", "zero_cross", "rel_theta", "rel_alpha", "rel_beta"] 
    clusters = sorted(feat["cluster"].unique())  

    fig, axes = plt.subplots(2, 3, figsize=(14, 8)) 
    axes = axes.flatten() 
    for i, col in enumerate(show):  #วนทีละ feature
        data = [feat[feat["cluster"] == c][col] for c in clusters]  
        axes[i].boxplot(data) 
        axes[i].set_xticks(range(1, len(clusters) + 1))  
        axes[i].set_xticklabels(["Cluster " + str(c) for c in clusters])  
        axes[i].set_title(col)  
    plt.suptitle("Feature distribution by K-Means cluster") 
    save("2_feature_boxplot.png")


def plot_elbow():  
    elbow = pd.read_csv(os.path.join(out_dir, "elbow_result.csv")) 
    best_k = elbow.loc[elbow["silhouette"].idxmax(), "k"]  

    fig, ax1 = plt.subplots(figsize=(8, 5)) 
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")  
    ax1.set_xlabel("Number of clusters (k)")  
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")  

    ax2 = ax1.twinx()  
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")  
    ax2.set_ylabel("Silhouette score", color="tab:red") 
    ax1.axvline(best_k, color="gray", linestyle=":") 
    ax1.text(best_k + 0.1, elbow["inertia"].max(), "chosen k = " + str(int(best_k)), color="gray") 

    plt.title("Elbow method and Silhouette score") 
    save("3_elbow.png")


def plot_cluster_pca():  
    res = pd.read_csv(os.path.join(out_dir, "cluster_result.csv"))  

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))  
    for i, region in enumerate(region_order):  
        sub = res[res["region"] == region]  
        axes[0].scatter(sub["pc1"], sub["pc2"], s=15, color=colors[i], label=region) 
    axes[0].set_title("Colored by brain region (not used in training)")  
    for c in sorted(res["cluster"].unique()):  
        sub = res[res["cluster"] == c]  
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, color=colors[c], label="Cluster " + str(c))  
    axes[1].set_title("K-Means result (k=" + str(res["cluster"].nunique()) + ")")  
    for ax in axes: 
        ax.set_xlabel("PC1")  
        ax.set_ylabel("PC2")  
        ax.legend(fontsize=8)  
    save("4_cluster_pca.png") 


def plot_cluster_map():  
    res = pd.read_csv(os.path.join(out_dir, "cluster_result.csv")) 
    k = res["cluster"].nunique()  
    channels = list(res["channel"].unique())  
    table = res.pivot(index="channel", columns="window", values="cluster").reindex(channels)  

    fig, ax = plt.subplots(figsize=(12, 9))  
    ax.imshow(table.values, cmap=ListedColormap(colors[:k]), vmin=-0.5, vmax=k - 0.5, aspect="auto")  
    ax.set_xticks(range(len(table.columns)))  
    ax.set_xticklabels([str(w * window_sec) + "-" + str((w + 1) * window_sec) for w in table.columns], rotation=45)  
    ax.set_yticks(range(len(channels)))  
    ax.set_yticklabels(channels, fontsize=8)  
    ax.set_xlabel("Time window (s)") 
    ax.set_ylabel("Channel")  
    ax.legend(handles=[Patch(color=colors[c], label="Cluster " + str(c)) for c in range(k)],
              loc="upper left", bbox_to_anchor=(1.01, 1))  
    ax.set_title("Cluster of every segment (channel x time)")  
    save("5_cluster_map.png")  


def plot_crosstab(file_name, title, ylabel, out_name):  
    ct = pd.read_csv(os.path.join(out_dir, file_name), index_col=0)  

    fig, ax = plt.subplots(figsize=(7, max(4, 0.4 * len(ct) + 1.5))) 
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto") 
    ax.set_xticks(range(len(ct.columns)))  
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])  
    ax.set_yticks(range(len(ct.index)))  
    ax.set_yticklabels(ct.index)  
    for i in range(ct.shape[0]):  
        for j in range(ct.shape[1]):  
            v = ct.values[i, j]  
            color = "white" if v > ct.values.max() / 2 else "black"  
            ax.text(j, i, str(v), ha="center", va="center", color=color) 
    ax.set_xlabel("K-Means cluster")  
    ax.set_ylabel(ylabel) 
    ax.set_title(title)  
    plt.colorbar(im)  
    save(out_name) 


def plot_evaluation(): 
    ev = pd.read_csv(os.path.join(out_dir, "evaluation.csv"))  
    metrics = [c for c in ev.columns if c not in ["model", "n_clusters"]]  

    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4)) 
    for i, m in enumerate(metrics): 
        v = ev.loc[0, m]  
        axes[i].bar([ev.loc[0, "model"]], [v], color=colors[i]) 
        axes[i].text(0, v, str(round(v, 3)), ha="center", va="bottom") 
        direction = "lower better" if "davies" in m else "higher better"  
        axes[i].set_title(m + "\n(" + direction + ")")  
        axes[i].set_ylim(0, v * 1.2) 
    plt.suptitle("Clustering evaluation (internal metrics, no label)")  
    save("8_evaluation.png")  


def plot_tuning_scaler_k():  
    best = pd.read_csv(os.path.join(out_dir, "tuning_best_per_k.csv"))  

    fig, ax = plt.subplots(figsize=(8, 5))  
    for j, scaler in enumerate(["standard", "minmax", "robust"]): 
        sub = best[best["scaler"] == scaler] 
        ax.plot(sub["k"], sub["silhouette"], "o-", color=colors[j], label=scaler) 
    ax.set_xlabel("k")  
    ax.set_ylabel("Silhouette (higher better)") 
    ax.set_xticks(sorted(best["k"].unique())) 
    ax.legend()  
    ax.set_title("Tuning: effect of scaler and k (best setting of each)")  
    save("9_tuning_scaler_k.png") 


def plot_tuning_params(k_main): 
    t = pd.read_csv(os.path.join(out_dir, "tuning_result.csv")) 
    t = t[(t["scaler"] == "standard") & (t["k"] == k_main)] 
    params = ["init", "n_init", "max_iter", "algorithm"] 

    fig, axes = plt.subplots(2, 4, figsize=(16, 7)) 
    for i, p in enumerate(params): 
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean() 
        names = [str(v) for v in mean_score.index]  

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")  
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01) 
        axes[0, i].set_title(p + " -> inertia (lower better)") 

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")  
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01) 
        axes[1, i].set_title(p + " -> silhouette (higher better)")  
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=" + str(k_main) + ")")  
    save("10_tuning_params.png")  


def plot_tuning_stability(k_main): 
    st = pd.read_csv(os.path.join(out_dir, "tuning_stability.csv"))  
    groups = [] 
    names = [] 
    for init in ["k-means++", "random"]: 
        for n_init in [1, 10, 20]: 
            groups.append(st[(st["init"] == init) & (st["n_init"] == n_init)])  
            names.append(init + "\nn_init=" + str(n_init)) 

    fig, axes = plt.subplots(1, 2, figsize=(15, 5)) 
    for ax, col, title in [(axes[0], "inertia", "Inertia over 10 seeds (lower better)"),
                           (axes[1], "silhouette", "Silhouette over 10 seeds (higher better)")]:  
        ax.boxplot([g[col] for g in groups])  
        ax.set_xticks(range(1, len(names) + 1))  
        ax.set_xticklabels(names)  
        ax.set_title(title)  
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=" + str(k_main) + ")")  
    save("11_tuning_stability.png")  


if __name__ == "__main__": 
    os.makedirs(fig_dir, exist_ok=True)  
    k_main = pd.read_csv(os.path.join(out_dir, "cluster_result.csv"))["cluster"].nunique()  

    plot_raw_signal()  
    plot_feature_boxplot()  
    plot_elbow()  
    plot_cluster_pca() 
    plot_cluster_map()  
    plot_crosstab("crosstab_region.csv", "Brain region vs Cluster", "Brain region", "6_crosstab_region.png")  
    plot_crosstab("crosstab_window.csv", "Time window vs Cluster", "Time window", "7_crosstab_window.png") 
    plot_evaluation()  
   
    if os.path.exists(os.path.join(out_dir, "tuning_result.csv")):  
        plot_tuning_scaler_k() 
        plot_tuning_params(k_main) 
        plot_tuning_stability(k_main) 
        plot_crosstab("crosstab_tuned.csv", "Time window vs Cluster (tuned)", "Time window", "12_crosstab_tuned.png") 

    print("Saved all FIGURES in folder:", fig_dir) 