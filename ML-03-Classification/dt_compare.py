import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt   
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay   

from plot_data import save_fig, PLOT_DIR  

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(BASE_DIR, "result_csv")


def load_test_data():
    #เฉพาะไฟล์ test
    X_test = pd.read_csv(os.path.join(RESULT, "02_X_test.csv"), index_col=0)
    y_test = pd.read_csv(os.path.join(RESULT, "02_y_test.csv"), index_col=0).squeeze()
    return X_test, y_test


def load_models():
    baseline_model = joblib.load(os.path.join(RESULT, "03_decision_tree_model.pkl"))
    tuned_model = joblib.load(os.path.join(RESULT, "04_fine_tuned_model.pkl"))
    return baseline_model, tuned_model


def evaluate(model, X_test, y_test, model_name):
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)

    print(f"\n=== {model_name} ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix :\n", cm_df)

    return accuracy, report, cm_df

def plot_confusion_matrix(cm_df, name):
    disp = ConfusionMatrixDisplay(cm_df.values, display_labels=cm_df.columns)
    disp.plot(cmap="Blues")
    plt.title("Confusion matrix - " + name)
    save_fig("05_confusion_matrix_" + name + ".png")

def plot_compare_models(comparison_df):
    compare = comparison_df.set_index("model")
    compare.index = ["baseline", "tuned"]
    compare.columns = ["accuracy", "precision", "recall", "f1"]

    ax = compare.T.plot(kind="bar", figsize=(9, 5), color=["gray", "seagreen"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.25)
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    plt.xticks(rotation=0)
    plt.legend(title="model", loc="upper right", ncols=2)
    save_fig("05_compare_models.png")


def main():
    os.makedirs(RESULT, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)   

    X_test, y_test = load_test_data()
    baseline_model, tuned_model = load_models()

    baseline_acc, baseline_report, baseline_cm = evaluate(
        baseline_model, X_test, y_test, "Baseline (default parameters)"
    )

    
    tuned_acc, tuned_report, tuned_cm = evaluate(
        tuned_model, X_test, y_test, "Fine-tuned (GridSearchCV)"
    )

    
    comparison_df = pd.DataFrame({
        "model": ["Baseline", "Fine-tuned"],
        "accuracy": [baseline_acc, tuned_acc],
        "precision_macro": [
            baseline_report["macro avg"]["precision"],
            tuned_report["macro avg"]["precision"],
        ],
        "recall_macro": [
            baseline_report["macro avg"]["recall"],
            tuned_report["macro avg"]["recall"],
        ],
        "f1_macro": [
            baseline_report["macro avg"]["f1-score"],
            tuned_report["macro avg"]["f1-score"],
        ],
    })

    print("\n=== Comparison : Baseline vs Fine-tuned ===")
    print(comparison_df)

    comparison_df.to_csv(os.path.join(RESULT, "05_model_comparison.csv"), index=False)
    baseline_cm.to_csv(os.path.join(RESULT, "05_baseline_confusion_matrix.csv"))
    tuned_cm.to_csv(os.path.join(RESULT, "05_tuned_confusion_matrix.csv"))

    print("\nSaved results to result_csv/ (05_model_comparison.csv, "
          "05_baseline_confusion_matrix.csv, 05_tuned_confusion_matrix.csv)")
    
    plot_confusion_matrix(baseline_cm, "baseline")
    plot_confusion_matrix(tuned_cm, "tuned")
    plot_compare_models(comparison_df)


if __name__ == "__main__":
    main()