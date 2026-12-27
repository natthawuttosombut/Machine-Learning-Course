# ML-03-Classification

 LAB02 Classification ผมได้เลือกโจทย์ที่ 3 คือ ข้อมูลการตรวจวัดสัญญาณไฟฟ้าที่เกิดจากการทำงานของหัวใจผ่านขั้วไฟฟ้า (Electrocardiogram: ECG) เเละได้ใช้ Data จากลิงค์ที่ 2 คือ (https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) ข้อมูลมีทั้งหมด 1,200 เเถว เเละมี Label ทั้ง 4 class ได้เเเก่ ARR, AFF, CHF, NSR เเละต่อไปนี้ก็จะเป็น ขั้นตอนของการ Process ตลอดในการทำ Lab03 ในครั้งนี้ครับ

## ⚙️ Dataset and Experiment Setup (ข้อมูลดิบและการตั้งค่าต่างๆ)

| Setting | Value |
| --- | --- |
| Dataset | ECG of Cardiac Ailments Dataset (https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) |
| Raw data | 1,200 แถว × 56 คอลัมน์ เป็นค่าที่วัดจากคลื่นไฟฟ้าหัวใจ (ECG) |
| Missing values | 9 คอลัมน์ที่ข้อมูลหาย 35.5% – 64.1% (เกณฑ์ 30%) |
| Preprocessing | StandardScaler (mean = 0, std = 1) |
| Features | 45 features เช่น NNTot, RTdis, IBISD, hbpermin, Pseg, QRSseg |
| Removed features | QRtoQSdur, RStoQSdur, PonPQang, PQRang, QRSang, RSTang, STToffang, QRslope, RSslope |
| Class label | ECG_signal มี 4 คลาส ได้เเก่ ARR, AFF, CHF, NSR หรือสามารถดูได้ผ่าน /Other/show_labels.py |
| Train / Test | Train 960 แถว (80%), Test 240 แถว (20%) |
| Algorithm | DecisionTreeClassifier, random_state=42 |
| Models | Baseline และ Tuned  |
| Tuning | GridSearchCV, 5-fold stratified CV, 90 parameter sets, scoring = accuracy |
| Metrics | Accuracy, Precision, Recall, F1-score, confusion matrix |

## 📂 Project Structure (โครงสร้างต่างๆของโปรเจค)

```text
ML-03-Classification/
├── run.py                # รันทุกไฟล์ตามลำดับพร้อมกันในไฟล์เดียว
├── load_data.py          # โหลด Data
├── preprocess.py         # ตัดคอลัมน์ที่ข้อมูลหาย แบ่ง train/test
├── decision_tree.py      # เทรนโมเดลแรกด้วยค่า default
├── fine_tune.py          # ปรับจูนหาพารามิเตอร์ที่ดีที่สุด
├── dt_compare.py         # ทดสอบและเทียบ 2 โมเดล
├── plot_data.py          # กราฟข้อมูล
├── README.md             # คำอธิบาย
├── CSV_DATA/             # ข้อมูลดิบที่ download มาจาก Kaggle
├── Others/               # ไฟล์เสริมสำหรับดู label เเละ missing
│   ├── show_labels.py
│   └── show_missing.py
├── result_csv/           # ผลลัพธ์ของแต่ละขั้นตอน
└── result_plot/          # รูปกราฟทั้งหมด
```

### 📊 Classification Performance (ผลการจำแนก)

| Model | Accuracy | Precision | Recall | F1 | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, baseline | 0.946 | 0.946 | 0.946 | 0.946 | 12 | 25 |
| Decision Tree, tuned | 0.946 | 0.946 | 0.946 | 0.946 | 12 | 25 |

| Class (tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| AFF | 0.889 | 0.933 | 0.911 |
| ARR | 0.983 | 0.983 | 0.983 |
| CHF | 0.912 | 0.867 | 0.889 |
| NSR | 1.000 | 1.000 | 1.000 |

**หมายเหตุ:** ผลของ baseline กับ tuned เท่ากัน เพราะหลังจากลองปรับพารามิเตอร์ 90 แบบแล้ว แบบที่ดีที่สุดคือค่าเริ่มต้น (default) ที่ baseline ใช้อยู่แล้ว

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_confusion_matrix_tuned.png"></td>
    <td align="center" width="50%"><img src="result_plot/04_feature_importance_tuned.png"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix</b><br>ทายถูก 227 จาก 240 แถว ส่วนที่ผิดส่วนใหญ่คือ AFF สลับกับ CHF</td>
    <td align="center"><b>Feature importance</b><br> NNTot และ RTdis มีผลรวมกันประมาณ 86%</td>
  </tr>
 
</table>

### 🔧 Fine-Tuning (การปรับจูนพารามิเตอร์)

| Parameter | ค่าที่ลอง → CV accuracy | ผลที่ได้ |
|---|---|---|
| max_depth | 3 --> 0.925, 5 --> 0.958, 7 --> 0.967, 10 --> 0.972, None --> 0.974 | มีผลมากที่สุด ยิ่งลึกยิ่งดี แต่เพิ่มขึ้นน้อยมากหลังความลึก 7 |
| min_samples_split | 2 --> 0.974, 5 --> 0.971, 10 --> 0.970 | ใกล้เคียงกัน |
| min_samples_leaf | 1 --> 0.974, 2 --> 0.965, 4 --> 0.964 | ค่ามากขึ้น คะแนนลดลงเล็กน้อย |
| criterion | gini --> 0.974, entropy --> 0.970 | ใกล้เคียงกัน |

<table>
  <tr>
    <td align="center"><img src="result_plot/04_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center"><img src="result_plot/05_compare_models.png" alt="Baseline vs Tuned"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy vs max_depth</b><br>คะแนน Validation เริ่มนิ่งที่ประมาณ 97%</td>
    <td align="center"><b>Baseline vs Tuned</b><br>ได้คะแนนเท่ากันที่ 0.946</td>
  </tr>
</table>
</table>

## 🛠️ Tech Stack (เครื่องมือที่ใช้)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)


## 📝 Summary (สรุปผล)
Lab03 (Classification) ผมได้เลือกโจทย์ที่ 3 คือ ข้อมูลการตรวจวัดสัญญาณไฟฟ้าที่เกิดจากการทำงานของหัวใจผ่านขั้วไฟฟ้า ข้อมูลมีทั้งหมด 1,200 เเถวเเละได้ทำการตัดคอลัมน์ที่ข้อมูลหายเกิน 30% แล้วแบ่งเป็น train 960 แถว และ test 240 แถว (train 80%, test 20%)จากนั้นใช้ Decision Tree ในการจำแนก

ในส่วนของการปรับจูน ผมลองทั้งหมด 90 แบบ ได้เเก่  
 - "max_depth": [3, 5, 7, 10, None], #ความลึก
 - "min_samples_split": [2, 5, 10],  #ขั้นต่ำ (เเยกกิ่ง) ถ้าในกิ่งนั้นเหลือข้อมูลน้อยกว่านี้ ห้ามเเยกกิ่งต่อ (ต้องหยุด)
 - "min_samples_leaf": [1, 2, 4], #ขั้นต่ำ (ปลายกิ่ง) เเต่ละอันต้องมีข้อมูลอย่างน้อยกี่เเถว
 - "criterion": ["gini", "entropy"] #คำถามไหนดีสุด

ผลที่ได้เท่ากับ baseline เพราะค่าที่ดีที่สุดคือค่า default อยู่แล้ว และเมื่อลองเปลี่ยนค่าของ max_depth เป็น [3, 4, 5] ได้ accuracy 0.954 ซึ่งต่างจากเดิมแค่ 2 แถว จึงถือว่าใกล้เคียงกัน แต่คะแนน CV ต่ำกว่า (0.958 กับ 0.974) ผมจึงใช้แบบ 90 แบบเป็นผลหลัก

## ⚙️ค่า max_depth ที่ลองเปลี่ยน
<table>
  <tr>
    <td align="center"><img src="result_plot/04_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center"><img src="result_plot/05_compare_models.png" alt="Baseline vs Tuned"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy vs max_depth</b><br>คะแนน Validation เริ่มนิ่งที่ประมาณ 97%</td>
    <td align="center"><b>Baseline vs Tuned</b><br>ได้คะแนนเท่ากันที่ 0.946</td>
  </tr>
</table>
</table>

