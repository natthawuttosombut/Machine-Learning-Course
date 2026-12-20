import os 
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans #ปรับ scale
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score #จัดกลุ่มได้ดีเเค่ไหน

out_dir = "RESULT_DATA"
id_cols = ["file", "channel", "region", "window"] #load_data.py
k_min = 2 #k = น้อยที่สุด
k_max = 10 #k = มากที่สุด
random_state = 42 #ล็อคการสุ่ม Centroid 


def load_feature():
    df = pd.read_csv(os.path.join(out_dir, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in id_cols]
    feature_cols.remove("mean")
    return df, feature_cols

def run_elbow(X, k_min=k_min, k_max=k_max):
    result = []
    for k in range(k_min, k_max + 1 ):
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        label = model.fit_predict(X)
        sil = silhouette_score(X, label)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])

if __name__ == "__main__":
    df, feature_cols = load_feature()
    print("Use", len(feature_cols), "features: ", feature_cols)


    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])


    print("\n Elbow method")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(out_dir, "elbow_result.csv"), index=False)

    best_row = elbow.loc[elbow["silhouette"].idxmax()]
    K = int(best_row["k"])
    print("\n Besk k (highest) silhouette = ", K, " silhouette = ", round(best_row["silhouette"], 4))


    print(" Train K-Means k = ", K)
    km = KMeans(n_clusters=K, n_init=10, random_state=random_state)
    cluster = km.fit_predict(X)


    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance : ", pca.explained_variance_ratio_.round(3))


    result = df[id_cols].copy()
    result["cluster"] = cluster
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(out_dir, "cluster_result.csv"), index=False)


    center = scaler.inverse_transform(km.cluster_centers_)
    center = pd.DataFrame(center, columns=feature_cols)
    center.insert(0, "cluster", range(K))
    center.to_csv(os.path.join(out_dir, "cluster_centers.csv"), index=False)




    print("\nCluster size (k= " + str(K) + "): ")
    print(result["cluster"].value_counts().sort_index())
    print("Saved ->", os.path.join(out_dir, "elbow_result.csv"), ",",


            os.path.join(out_dir, "cluster_result.csv"), ",",
            os.path.join(out_dir, "cluster_centers.csv")
          
          )





    
