import os
import pandas as pd
import matplotlib.pyplot as plt   
from sklearn.tree import DecisionTreeClassifier, plot_tree   
from sklearn.model_selection import GridSearchCV, validation_curve   
import joblib

from plot_data import save_fig, PLOT_DIR 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(BASE_DIR, "result_csv")


def load_preprocessed_data():
    X_train = pd.read_csv(os.path.join(RESULT, "02_X_train.csv"), index_col=0)
    X_test = pd.read_csv(os.path.join(RESULT, "02_X_test.csv"), index_col=0)
    y_train = pd.read_csv(os.path.join(RESULT, "02_y_train.csv"), index_col=0).squeeze()
    y_test = pd.read_csv(os.path.join(RESULT, "02_y_test.csv"), index_col=0).squeeze()

    print("X_train :", X_train.shape, " X_test :", X_test.shape)
    return X_train, X_test, y_train, y_test


def run_grid_search(X_train, y_train):
   
    param_grid = {
        "max_depth": [3, 5, 7, 10, None], #ความลึก
        "min_samples_split": [2, 5, 10],  #ขั้นต่ำ (เเยกกิ่ง) ถ้าในกิ่งนั้นเหลือข้อมูลน้อยกว่านี้ ห้ามเเยกกิ่งต่อ (ต้องหยุด)
        "min_samples_leaf": [1, 2, 4], #ขั้นต่ำ (ปลายกิ่ง) เเต่ละอันต้องมีข้อมูลอย่างน้อยกี่เเถว
        "criterion": ["gini", "entropy"], #คำถามไหนดีสุด
    }



    #ใช้ GPU ไม่ได้ ได้เเค่ CPU
    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,          
    )

    print("\nกำลังค้นหาพารามิเตอร์ที่ดีที่สุด.....")
    grid_search.fit(X_train, y_train)

    print("\nBest parameters found :")
    print(grid_search.best_params_)
    print("Best cross-validation accuracy :", round(grid_search.best_score_, 4))

    return grid_search

def plot_depth_curve(X_train, y_train):
    depths = list(range(1, 26))
    train_scores, val_scores = validation_curve(
        DecisionTreeClassifier(random_state=42), X_train, y_train,
        param_name="max_depth", param_range=depths, cv=5, scoring="accuracy"
    )
    plt.figure(figsize=(9, 5))
    plt.plot(depths, train_scores.mean(axis=1), marker="o", label="Train")
    plt.plot(depths, val_scores.mean(axis=1), marker="o", label="Validation (5-fold)")
    plt.title("Accuracy vs max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    save_fig("04_depth_curve.png")

def plot_feature_importance(model):
    importance = pd.Series(model.feature_importances_, index=model.feature_names_in_)
    top10 = importance.sort_values().tail(10)
    plt.figure(figsize=(8, 5))
    plt.barh(top10.index, top10.values, color="teal")
    plt.title("Feature importance (tuned tree, top 10)")
    plt.xlabel("Importance")
    save_fig("04_feature_importance_tuned.png")


def plot_tuned_tree(model):
    plt.figure(figsize=(22, 10))
    plot_tree(model, max_depth=3, feature_names=list(model.feature_names_in_),
              class_names=list(model.classes_), filled=True, rounded=True, fontsize=12)
    plt.title("Tuned Decision Tree (top 3 levels)")
    save_fig("04_tuned_tree.png")


def main():
    os.makedirs(RESULT, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)   

    
    X_train, X_test, y_train, y_test = load_preprocessed_data()

    
    grid_search = run_grid_search(X_train, y_train)


    best_model = grid_search.best_estimator_

    
    best_params_df = pd.DataFrame([grid_search.best_params_])
    best_params_df["cv_accuracy"] = grid_search.best_score_
    best_params_df.to_csv(os.path.join(RESULT, "04_best_params.csv"), index=False)

    
    cv_results_df = pd.DataFrame(grid_search.cv_results_)
    cv_results_df.to_csv(os.path.join(RESULT, "04_cv_results.csv"), index=False)

    
    joblib.dump(best_model, os.path.join(RESULT, "04_fine_tuned_model.pkl"))

    print("\nSaved results to result_csv/ (04_best_params.csv, 04_cv_results.csv, "
          "04_fine_tuned_model.pkl)")


    plot_depth_curve(X_train, y_train)
    plot_feature_importance(best_model)
    plot_tuned_tree(best_model)


if __name__ == "__main__":
    main()