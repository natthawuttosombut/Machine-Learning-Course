import os
import pandas as pd
import time
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler  
from sklearn.cluster import KMeans 
from sklearn.metrics import silhouette_score, adjusted_rand_score 

out_dir = "RESULT_DATA"
id_cols = ["file", "channel", "region", "window"]
window_sec = 4
random_state = 42


scaler_list = ["standard", "minmax", "robust"]
k_list = [2, 3, 4, 5, 6]
init_list = ["k-means++", "random"]
n_init_list = [1, 10, 20]
max_iter_list = [10, 100, 300]
algoritrm_list = ["lloyd", "elkan"]

def get_scaler(name):
    if name == "standard" :
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()

def run_one(X, k, init, n_init, max_iter, algoritrm, seed):
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter, algorithm=algoritrm, random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time()-start

    return{
        "inertia" : model.inertia_,
        "n_iter" : model.n_iter_,
        "time_sec" : used_time,
        "silhouette" : silhouette_score(X, cluster),

    }, cluster

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(out_dir, "eeg_features.csv"))  
    base = pd.read_csv(os.path.join(out_dir, "cluster_result.csv")) 
    feature_cols = [c for c in df.columns if c not in id_cols + ["mean"]] 
    K = base["cluster"].nunique()  

    X_scaled = {}
    for s in scaler_list:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])



    print ("Experiment 1 : Grid Search")
    rows = []
    total = len(scaler_list) * len(k_list) * len(init_list) * len(n_init_list) * len(max_iter_list) * len(algoritrm_list)
    count = 0
    for scaler in scaler_list:
        for k in k_list:
            for init in init_list:
                for n_init in n_init_list:
                    for max_iter in max_iter_list:
                        for algorithm in algoritrm_list:
                            score, _= run_one(X_scaled[scaler], k, init, n_init, max_iter, algorithm, random_state)
                            row = {"scaler": scaler, "k" : k, "init" : init, "n_init": n_init,
                                "max_iter" : max_iter,  "algorithm" : algorithm
                                }
                            row.update(score)
                            rows.append(row)
                            count +=1
            print("scaler", scaler, "done (", count, "/", total, ")") 

        tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(out_dir, "tuning_result.csv"), index=False) 

    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False) 
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])  
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True) 
    best_per_k.to_csv(os.path.join(out_dir, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "algorithm", "inertia", "n_iter", "silhouette"] 
    print(best_per_k[show_cols].to_string(index=False)) 

    
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=" + str(K) + ") ===")  
    rows = [] 
    for init in init_list: 
        for n_init in n_init_list: 
            for seed in range(10): 
                score, _ = run_one(X_scaled["standard"], K, init, n_init, 300, "lloyd", seed) 
                row = {"init": init, "n_init": n_init, "seed": seed}  
                row.update(score)  
                rows.append(row)  
    stability = pd.DataFrame(rows).round(4) 
    stability.to_csv(os.path.join(out_dir, "tuning_stability.csv"), index=False)  

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
    ).round(4)  
    print(summary) 



    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == K)].iloc[0]  
    print("\nTuned model (standard, k=" + str(K) + "): init =", tuned["init"], ", n_init =", tuned["n_init"],
          ", max_iter =", tuned["max_iter"], ", algorithm =", tuned["algorithm"]) 

    _, cluster = run_one(X_scaled["standard"], K, tuned["init"], int(tuned["n_init"]),
                         int(tuned["max_iter"]), tuned["algorithm"], random_state) 

   
    same = adjusted_rand_score(base["cluster"], cluster)  
    print("Agreement with k_mean.py result (ARI):", round(same, 4)) 

   
    result = base[id_cols + ["pc1", "pc2"]].copy()  
    result["cluster_tuned"] = cluster  
    result.to_csv(os.path.join(out_dir, "cluster_result_tuned.csv"), index=False) 

    time_label = result["window"].apply(lambda w: str(w * window_sec).zfill(2) + "-" + str((w + 1) * window_sec).zfill(2) + "s")  
    ct = pd.crosstab(time_label, result["cluster_tuned"])  
    ct.index.name = "time"  
    ct.to_csv(os.path.join(out_dir, "crosstab_tuned.csv"))  
    print("\n=== Time window vs Cluster (tuned) ===")  
    print(ct)  #แสดงตาราง

    print("\nSaved ->", os.path.join(out_dir, "tuning_result.csv"), ",", os.path.join(out_dir, "tuning_best_per_k.csv"), ",",
          os.path.join(out_dir, "tuning_stability.csv"), ",", os.path.join(out_dir, "cluster_result_tuned.csv"), ",",
          os.path.join(out_dir, "crosstab_tuned.csv")) 