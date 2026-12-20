import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score)

out_dir = "RESULT_DATA"
id_cols = ["file", "channel", "region", "window"]
window_sec = 4


def evaluate(X, cluster, name):
    return{
        "model" : name,
        "n_clusters" : len(set(cluster)),
        "silhouette" : silhouette_score(X, cluster),
        "davies_bouldin" : davies_bouldin_score(X, cluster),
        "calinski_harabasz_score" : calinski_harabasz_score(X, cluster)


    }

if __name__ == "__main__":
    features = pd.read_csv(os.path.join(out_dir, "eeg_features.csv"))
    result = pd.read_csv(os.path.join(out_dir, "cluster_result.csv"))

    features_cols = [c for c in features.columns if c not in id_cols + ["mean"]]
    X = StandardScaler().fit_transform(features[features_cols])
    cluster = result["cluster"]
    k = cluster.nunique()



    scores = [evaluate(X, cluster, "K-means k = "+ str(k))]
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(out_dir, "evaluation.csv"), index = False)


    print("Evaluation (internal metrics)")
    print(scores.to_string(index = False))


    ct_region = pd.crosstab(result["region"], cluster)
    ct_region.to_csv(os.path.join(out_dir, "crosstab_region.csv"))


    time_label = result["window"].apply(lambda w: str(w * window_sec).zfill(2) +"-"+str((w+1)*window_sec).zfill(2)+"s")

    ct_window = pd.crosstab(time_label, cluster)
    ct_window.index.name = "time"
    ct_window.to_csv(os.path.join(out_dir, "crosstab_window.csv"))

    print("\n region vs cluster")
    print(ct_region)
    print("\n time window vs cluster")
    print(ct_window)

    small = cluster.value_counts().idxmin()
    small_channels = result.loc[cluster == small, "channel"].value_counts()
    print("\n channel in smallest cluster (cluster "+str(small)+")")
    print(small_channels.to_string())

    print("\n saved -> ", os.path.join(out_dir, "evaluation.csv"), ",",
          
            os.path.join(out_dir, "crosstab_region.csv"), ",",
            os.path.join(out_dir, "crosstab_window.csv")
          
          )
