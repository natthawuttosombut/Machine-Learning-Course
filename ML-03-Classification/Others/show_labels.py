#print ด้านใน ECG_signal ว่ามีอะไรบ้าง

import os
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) #ไฟล์ label.py อยู่ในโฟลเดอร์ COUNT_LABELS
DATA_DIR = os.path.join(BASE_DIR, "CSV_DATA")
RESULT = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "ECGCvdata.csv")


def load_data(file_path=DATA_FILE):
   
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)
    print("Data shape :", df.shape)

    print(df["ECG_signal"].value_counts())


    return df ####

if __name__ == "__main__":
    load_data()
