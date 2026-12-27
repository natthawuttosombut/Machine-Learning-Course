import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "CSV_DATA")
RESULT = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "ECGCvdata.csv")

MISSING_THRESHOLD = 0.30 #ตัดข้อมูลที่มีความผืดพลาดเกิน 30 % = 30/100 = 0.30 ดูได้ที่ Others/show_missing.py


def load_data(file_path=DATA_FILE):
 
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)
    print("Data shape :", df.shape)
    return df


def drop_high_missing_columns(df, threshold=MISSING_THRESHOLD):
  
    missing_ratio = df.isna().mean()
    cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()

    print(f"\n--- Dropping columns with missing > {threshold*100:.0f}% ---")
    print(cols_to_drop)
    print(f"Dropped {len(cols_to_drop)} columns")

    df_clean = df.drop(columns=cols_to_drop)
    return df_clean, cols_to_drop


def handle_remaining_missing(df):
   
    remaining_missing = df.isna().sum().sum()
    print(f"\nRemaining missing values before fill : {remaining_missing}")

    if remaining_missing > 0:
        numeric_cols = df.select_dtypes(include="number").columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        print("Filled remaining missing values with column median")
    else:
        print("No remaining missing values, nothing to fill")

    return df


def split_features_label(df):
    
    X = df.drop(columns=["RECORD", "ECG_signal"])
    y = df["ECG_signal"]

    print("\n--- Features / Label shape ---")
    print("X shape :", X.shape)
    print("y shape :", y.shape)
    return X, y


def main():
    os.makedirs(RESULT, exist_ok=True)

    df = load_data()

   
    df, dropped_cols = drop_high_missing_columns(df)


    df = handle_remaining_missing(df)

    
    X, y = split_features_label(df)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42 #ปรับ test train (test 20 , train 80)
    )
    print("\n--- Train/Test split ---")
    print("X_train :", X_train.shape, " X_test :", X_test.shape)
    print("y_train distribution :\n", y_train.value_counts())
    print("y_test distribution :\n", y_test.value_counts())


    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

    
    X_train_scaled.to_csv(os.path.join(RESULT, "02_X_train.csv"))
    X_test_scaled.to_csv(os.path.join(RESULT, "02_X_test.csv"))
    
    y_train.to_csv(os.path.join(RESULT, "02_y_train.csv"))
    y_test.to_csv(os.path.join(RESULT, "02_y_test.csv"))

    pd.Series(dropped_cols, name="dropped_column").to_csv(
        os.path.join(RESULT, "02_dropped_columns.csv"), index=False
    )

    print("\nSaved preprocessed data to result_csv/ (02_X_train.csv, 02_X_test.csv, 02_y_train.csv, 02_y_test.csv)")


if __name__ == "__main__":
    main()