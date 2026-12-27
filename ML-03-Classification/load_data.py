import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "CSV_DATA") #เก็บ Path
RESULT = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "ECGCvdata.csv")


def load_data(file_path=DATA_FILE):
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)      
    print("Data shape :", df.shape)
    return df


#เช็ค dataset
def data_summary(df):
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    return summary


def main():
    os.makedirs(RESULT, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Label distribution ---")
    print(df["ECG_signal"].value_counts())     

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary)


    summary.to_csv(os.path.join(RESULT, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(RESULT, "01_data_head.csv")) #ถ้าอยากเอาข้อมูลไปดูเป็นตัวอย่างว่าได้เเบบนี้
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()