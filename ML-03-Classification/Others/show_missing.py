import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "CSV_DATA")
RESULT = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "ECGCvdata.csv")
MISSING_THRESHOLD = 0.30


def load_data(file_path=DATA_FILE):
    
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)
    print("Data shape :", df.shape)
    return df

def print_missing_group_summary(df, threshold=MISSING_THRESHOLD):

  
    count_normal = 0
    count_problem = 0

   
    problem_columns = []

  
    for column_name in df.columns:
       
        number_of_missing = df[column_name].isna().sum()

        total_rows = len(df)

        missing_percent = (number_of_missing / total_rows) * 100

        if missing_percent > threshold * 100:
            count_problem = count_problem + 1
            problem_columns.append([column_name, round(missing_percent, 2)])
        else:
            count_normal = count_normal + 1

    print("")
    print("สรุปจำนวนคอลัมน์")
    print("-------------------------------")
    print("กลุ่มที่ข้อมูลปกติ     :", count_normal, "คอลัมน์")
    print("กลุ่มที่ข้อมูลมีปัญหา  :", count_problem, "คอลัมน์")
    print("-------------------------------")


    if count_problem > 0:
        print("")
        print("รายชื่อคอลัมน์ที่มีปัญหา (missing)")
        for item in problem_columns:
            name = item[0]
            percent = item[1]
            print(" -", name, ":", percent, "%")

if __name__ == "__main__":
    df = load_data()                      
    print_missing_group_summary(df)                 