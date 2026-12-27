import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier ######
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(BASE_DIR, "result_csv")


def load_preprocessed_data():

    X_train = pd.read_csv(os.path.join(RESULT, "02_X_train.csv"), index_col=0)
    X_test = pd.read_csv(os.path.join(RESULT, "02_X_test.csv"), index_col=0)

 
    y_train = pd.read_csv(os.path.join(RESULT, "02_y_train.csv"), index_col=0).squeeze()
    y_test = pd.read_csv(os.path.join(RESULT, "02_y_test.csv"), index_col=0).squeeze()

    print("X_train :", X_train.shape, " X_test :", X_test.shape)
    print("y_train :", y_train.shape, " y_test :", y_test.shape)
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
   
    model = DecisionTreeClassifier(random_state=42) ###### เรียกใช้ model
    model.fit(X_train, y_train)
    print("\nDecision Tree Training.....")
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy : {accuracy:.4f}")

    report = classification_report(y_test, y_pred)
    print("\nClassification report :\n", report)

    
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
    print("\nConfusion matrix :\n", cm_df)

    return accuracy, report, cm_df


def get_feature_importance(model, feature_names):
    
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\n--- Top 10 Feature Importance ---")
    print(importance_df.head(10))
    return importance_df


def main():
    os.makedirs(RESULT, exist_ok=True)

    #load_preprocess form line : 13 - 18
    X_train, X_test, y_train, y_test = load_preprocessed_data()

    
    model = train_model(X_train, y_train)

    #accuracy
    accuracy, report, cm_df = evaluate_model(model, X_test, y_test)

    
    importance_df = get_feature_importance(model, X_train.columns)

    #save
    pd.DataFrame({"accuracy": [accuracy]}).to_csv(
        os.path.join(RESULT, "03_accuracy.csv"), index=False
    )
    with open(os.path.join(RESULT, "03_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    cm_df.to_csv(os.path.join(RESULT, "03_confusion_matrix.csv"))
    importance_df.to_csv(os.path.join(RESULT, "03_feature_importance.csv"), index=False)

   
    joblib.dump(model, os.path.join(RESULT, "03_decision_tree_model.pkl"))

    print("\nSaved results to result_csv/ (03_accuracy.csv, 03_classification_report.txt, "
          "03_confusion_matrix.csv, 03_feature_importance.csv, 03_decision_tree_model.pkl)")


if __name__ == "__main__":
    main()