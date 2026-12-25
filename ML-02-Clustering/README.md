# ML-02-Clustering
 
 LAB02 Clustering หรือเเปลเป็นไทยว่า การจัดกลุ่มของข้อมูล ซึ่งข้อมูลดิบผมจะใช้คำว่า Raw data เเทน Dataset เพระา Dataset อ่านจะผ่านการประมวลผลมาเเล้ว จากโจทย์ที่ได้มา 3 โจทย์ผมเลือก Raw data เพราะเเน่นอนว่า Unsupervised ไม่จำเป็นต้องมี Target ก่อนให้ AI Train โดยผมได้ใช้โจทย์เเรกมาเพื่อนำมาใช้ในการทำ Lab ซึ่งหัวข้อก็คือ "ข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG)" โดยลิงค์ Raw Data คือลิงค์ https://www.kaggle.com/datasets/samnikolas/eeg-dataset ส่วนตัวลองไปเปรียบเทียบมาเเล้วคือว่า ลิงค์เเรกข้อมูลของเเถวของค่าที่วัดได้มีเยอะมากว่า ลิงค์สองถึง 10.8 เท่า โดยลิงค์เเรกมีข้อมูล rows = 8,064 cols = 32 เเละลิงค์ที่สองมี rows = 2,000 cols = 12 ซึ่งถ้ามีข้อมูลมากเท่าไหร่ Centroid (จุดศูนย์กลาง) ยิ่งแม่นขึ้น เเละเรื่องการที่ labels ที่ให้มาอาจไม่สัมพันธ์กันกับ Raw Data เเต่ข้อเสียของลิงค์เเรกก็คือว่า พวก labels ไม่มีมาให้ การที่จะเอามาประเมินประสิทธิภาพหรือตัวชี้วัด(Accuracy, Precision, Recall, F1-score หรือ RMSE  )เลยไม่สามารถทำได้ (หรือปล่าว อันนี้ก็ต้องศึกษาต่อไป) เเละต่อไปนี้ก็จะเป็น ขั้นตอนของการ Process ตลอดในการทำ Lab02 ในครั้งนี้ครับ

### ⚙️Dataset and Experiment Setup (การตั้งค่าเเละข้อมูลดิบต่างๆ)

| Setting | Value |
| --- | --- | 
| Dataset | https://www.kaggle.com/datasets/samnikolas/eeg-dataset (EEG Dataset)
| Segments | 32 ช่อง × 15 segment ต่อช่อง = 480 segments
| Segment length | วัดความยาวคลื่น ยาว 4 วินาที , 512 จุดข้อมูล, เครื่องวัดค่า 128 ครั้งต่อวินาที
| Channels | 32 ช่อง แบ่งเป็น 5 บริเวณสมอง (region_info)
| Preprocessing | Butterworth low-pass filter 40 Hz เเต่ถ้าเกิน 40 Hz คือ สัญญาณรวบกวน
| Features | 18 Feature ได้เเก่ (เวลา 10ตัว คือ std, min, max, range, skewness, kurtosis, line l ength, zero crossing ) , (ความถี่ 10ตัว คือ log + 5 คลื่น , relative + 5 คลื่น)
| Scaling | ค่าเฉลี่ย(mean = 0), ส่วนเบี่ยงเบนมาตรฐาน(std = 1)
| Algorithm | K-Means
| Models | K = 3
| Choosing k | Elbow method (inertia) + silhouette score, k = 2–10 
| Visualization | Visualization | PCA to 2D (PC1 + PC2 explain 78.0% of the variance)


## 📂Project Structure (โครงสร้างต่างๆของโปรเจค) 

```text
ML-02-Clustering/
├── run.py                # รันโปรเจคภายในโปรเจคพร้อมกันภายในไฟล์นี้
├── load_data.py          # Step 1: CSV_DATA/features_raw.csv -> RESULT_DATA/eeg_raw.csv (โหลดข้อมูลดิบเตรียมไว้)
├── preprocess.py         # Step 2: filter + features -> RESULT_DATA/eeg_features.csv (คัดกรองข้อมูลพวก Hz เพื่อให้ง่ายต่อขั้นตอน K-means)
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> RESULT_DATA/cluster_result.csv (ทำการจัดกลุ่ม (Clustering โดยใช้ K-means))
├── evaluation.py         # Step 4: metrics + crosstab -> RESULT_DATA/evaluation.csv (ทำการวัดผล K-means แต่ละกลุ่มหมายถึงอะไร)
├── tune_kmean.py         # Step 5: fine-tune K-Means parameters -> RESULT_DATA/tuning_*.csv (จูน hyperparameter ของ K-Means แล้วดูว่าผลดีขึ้นหรือไม้)
├── plot.py               # Step 6: read csv -> FIGURES/*.png (รวมไฟล์ผลลัพธ์ทั้งหมด เอามาเป็นภาพ)
├── README.md             # Project description (Readme)
├── CSV_DATA/             # Raw data: features_raw.csv (folder ที่เอาไว้เก็บไฟล์ Raw data ที่ dowload มาจากลิงค์)
├── RESULT_DATA/          # All output .csv files (ผลลัพท์ของการ process ต่างๆของไฟล์นั้นๆ เพื่อที่จะนำเอาไฟล์นี้ไปใช้ต่อได้อีก)
└── FIGURES/              # All output .png figures (เอาไว้เก็บรูปภาพโดย บันทึกจากไฟล์ plot.py สงมาที่ folder นี้)
```
### Clustering Performance

⚠️ อย่างที่ผมบอกไปข้างต้นว่า ลิงค์ : https://www.kaggle.com/datasets/samnikolas/eeg-dataset/suggestions ไม่ได้มี label ซึ่งตัวผมก็ไม่รู้ว่ามันสามารถสร้างเองได้ไหมเพราะตัวเว็บนี้ไม่ได้บอก label มาตราฐานมาให้เหมือนกับ ใน ML-02-Clustering ตัวอย่าง : https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering ซึ่งผมก็ได้ไป Re-search ข้อมูลมาได้ดังนี้ 

1.ไฟล์ต้นฉบับจากมหาวิทยาลัยบอนน์ ที่ระบุ labels ให้กับ RawData : <br>
(https://www.ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads/)<br>

<img src="IMG/bonn_files.png" alt="Bonn EEG dataset files" width="700">

2.ไฟล์ข้อมูลดิบ : <br>
(https://www.kaggle.com/datasets/quands/eeg-dataset)

<img src="IMG/rawData.png" alt="Bonn EEG dataset files" width="700">

| Set | ไฟล์ ZIP | ความหมาย (label) |
|---|---|---|
| A | Z.zip | คนปกติ ลืมตา |
| B | O.zip | คนปกติ หลับตา |
| C | N.zip | ผู้ป่วยลมชัก ช่วงไม่ชัก (สมองซีกตรงข้ามกับจุดก่อชัก) |
| D | F.zip | ผู้ป่วยลมชัก ช่วงไม่ชัก (ตรงจุดก่อชัก) |
| E | S.zip | ผู้ป่วยลมชัก กำลังชัก |

เเละในส่วนของ ประเมินประสิทธิภาพหรือตัวชี้วัด (Accuracy, Precision, Recall, F1-score หรือ RMSE) ผมก็ได้ศึกษาเพิ่มเติมมาดังนี้

| ตัวชี้วัด | ใช้กับงาน | ความหมาย | สูตร | ช่วงค่า | ค่าที่ดี |
|---|---|---|---|---|---|
| **Accuracy** | Classification | ทายถูกกี่ % จากข้อมูลทั้งหมด | (TP + TN) / ทั้งหมด | 0 – 1 | สูง |
| **Precision** | Classification | ที่ทายว่าเป็นคลาสนี้ ถูกจริงกี่ % | TP / (TP + FP) | 0 – 1 | สูง |
| **Recall** | Classification | ข้อมูลที่เป็นคลาสนี้จริง จับได้กี่ % | TP / (TP + FN) | 0 – 1 | สูง |
| **F1-score** | Classification | ค่าเฉลี่ยแบบสมดุลระหว่าง Precision กับ Recall | 2 × P × R / (P + R) | 0 – 1 | สูง |
| **RMSE** | Regression | ทายตัวเลขคลาดจากค่าจริงเฉลี่ยเท่าไหร่ | √(ค่าเฉลี่ยของ (ค่าจริง − ค่าที่ทาย)²) | 0 ขึ้นไป | **ต่ำ** |

เนื่องด้วยจาก Raw Data ที่ผมใช้ไม่ได้ Labels ที่จะสามารถทำการประเมินประสิทธิภาพหรือตัวชี้วัด จึงใช้ตัวชี้วัดทั้ง 5 ตัวไม่ได้ และใช้ตัวชี้วัดภายในแทน เเต่ทั้งนี้ผมไม่รู้ว่ามันสามารถใช้Accuracy, Precision, Recall, F1-score หรือ RMSE ในการรประเมินประสิทธิภาพได้หรือไม่ ถ้าในอนาคตผมศึกษาเเล้วว่ามันสามารถทำได้ผมจะกลับมาอัปเดทให้นะครับ

| ตัวชี้วัดภายใน | ความหมาย | ค่าที่ดี | ผลของโปรเจกต์นี้ |
|---|---|---|---|
| **Silhouette** | แต่ละ segment อยู่ใกล้กลุ่มตัวเองมากกว่ากลุ่มอื่นแค่ไหน | สูง (เต็ม 1) | 0.364 |
| **Davies-Bouldin** | ความกระจายในกลุ่ม เทียบกับระยะห่างระหว่างกลุ่ม | ต่ำ | 1.023 |
| **Calinski-Harabasz** | ระยะห่างระหว่างกลุ่ม เทียบกับความกระจายในกลุ่ม | สูง | 281.8 |

ซึ่งได้ผลดังนี้ : 

| Model | Silhouette  | Davies-Bouldin  | Calinski-Harabasz  |
|---|---:|---:|---:|
| K-Means, k = 3 | 0.364 | 1.023 | 281.8 |
| K-Means, k = 3 (หลังจูน) | **0.369** | – | – |

**Summary:** K-Means ที่ k = 3 แบ่งกลุ่มได้ในระดับพอใช้ (silhouette 0.364) 

<table>
  <tr>
    <td align="center"><img src="FIGURES/4_cluster_pca.png" alt="PCA: brain region vs K-Means clusters"></td>
  </tr>
</table>

## 🔧Fine-Tuning K-Means Parameters (การปรับจูน K-means ว่าลองเปลี่ยน hyperparameter แต่ละตัวแล้วผลจะเปลี่ยนอย่างไรบ้าง)

| Parameter | ค่าที่ลอง | ผลที่ได้ |
|---|---|---|
| `scaler` | standard, minmax, robust | robust ได้ silhouette สูงสุด (0.567 ที่ k = 2) แต่ silhouette ของแต่ละ scaler คำนวณในสเกลต่างกัน จึงเทียบได้เฉพาะใน scaler เดียวกัน ใช้ standard ต่อเพื่อเทียบกับโมเดลหลัก |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 3 ดีที่สุดสำหรับ standard (silhouette 0.369) และ silhouette ลดลงเมื่อ k ตั้งแต่ 4 ขึ้นไป |
| `n_init` | 1, 10, 20 | ยิ่งมาก inertia ยิ่งต่ำและผลยิ่งนิ่ง ถ้าใช้ init = random กับ n_init = 1 ผลแกว่งมาก (std ของ inertia 374) แต่ n_init ตั้งแต่ 10 ขึ้นไป std ต่ำกว่า 2 |
| `init` | k-means++, random | k-means++ ใช้รอบน้อยกว่า (เฉลี่ย 4.7 รอบ เทียบกับ 10.3 รอบ) และนิ่งกว่าเมื่อ n_init = 1 |
| `max_iter` | 10, 100, 300 | 100 รอบเพียงพอ ได้ผลเท่ากับ 300 (ใช้จริงไม่เกิน 15 รอบ) |
| `algorithm` | lloyd, elkan | ได้ผลเหมือนกันทุกอย่าง ต่างกันแค่ความเร็ว |


<table>
  <tr>
   <br>
   ค่า silhouette ที่ดีที่สุดของแต่ละ scaler และ k จาก (tuning_best_per_k.csv) 
    <td align="center"><img src="FIGURES/9_tuning_scaler_k.png" alt="Scaler and k" width="600"></td>
   
   | k | standard (ฟ้า) | minmax (ส้ม) | robust (เขียว) |
   |---|---:|---:|---:|
   | 2 | 0.347 | **0.398** | **0.567** |
   | 3 | **0.369** | 0.340 | 0.397 |
   | 4 | 0.325 | 0.298 | 0.323 |
   | 5 | 0.302 | 0.273 | 0.315 |
   | 6 | 0.278 | 0.269 | 0.309 |
  </tr>
  <tr>
</table>

 <br>
 
 **ถ้าเปรียบเทียบค่า K = 3 ว่าดีที่สุด โดยผ่านกราฟ Elbow method จะได้ภาพดังนี้**


<img src="IMG/inertia and silhouette.jpg" alt="Elbow method: inertia and silhouette" width="700">


**ตารางเปรียบเทียบ Inertia และ Silhouette**

| k | Inertia (ต่ำดี) | ลดลงจาก k ก่อนหน้า | Silhouette (สูงดี) |
|---:|---:|---:|---:|
| 2 | 5,412.5 | – | 0.346 |
| **3** | **3,960.5** | **−1,452.0** | **0.364** |
| 4 | 3,266.6 | −693.9 | 0.320 |
| 5 | 2,750.2 | −516.4 | 0.302 |
| 6 | 2,491.6 | −258.6 | 0.259 |
| 7 | 2,254.7 | −236.9 | 0.267 |
| 8 | 2,089.2 | −165.6 | 0.255 |
| 9 | 1,938.3 | −150.8 | 0.260 |
| 10 | 1,846.7 | −91.6 | 0.231 |

 <table>
 <tr>
  <tr>
   <br>

 
   **tuning_stability คือการที่ต้องการรู้ว่า ถ้าสุ่มจุดเริ่มต้นใหม่ ผลการจัดกลุ่มจะเปลี่ยนไปแค่ไหน?**
   <td align="center"><img src="FIGURES/11_tuning_stability.png" alt="Stability"></td>

  
   | การตั้งค่า | inertia เฉลี่ย (ต่ำดี) | silhouette เฉลี่ย (สูงดี) | ความนิ่ง |
   |---|---:|---:|:---:|
   | k-means++, n_init = 10 | 3,961.5 | 0.365 | ✅ |
   | random, n_init = 10 | 3,964.2 | 0.363 | ✅ | 
   | random, n_init = 1 | 4,147.5 | 0.342 | ❌ | 
  </tr>
 </tr>
</table>
<br>

## 🛠️Tech Stack (เครื่องมือที่ใช้)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## 📝Summary (สรุปผล)

สรุปผลการทำ lab02 (Clustering) ผมได้ใช้ raw data จากลิงค์ที่ 1 สัญญาณดิบ 32 ช่อง ยาว 63 วินาที แต่ไม่มี label มาให้ ผมเลยได้หั่นสัญญาณเป็น segment ละ 4 วินาที ได้ทั้งหมด 480 segment เเล้วกรองสัญญาณ ที่มากกว่า40hz นั้นคือสัญญาณรบกวนออกก่อนเข้ากระบวนการ K-means เพื่อทำการ clustering โดย ค่า K ที่ได้คือ 3 คือค่าที่ดีสุดสำหรับการ clustering เเละค่า silhouette และ Elbow method ชี้ตรงกันว่า K = 3 (ดูได้จากที่ภาพ เปรียบเทียบค่า K = 3 ว่าดีที่สุด โดยผ่านกราฟ Elbow method) ตามที่ผมได้ตีเส้นสีฟ้าเเละสีเเดงไว้เเล้ว ต่อมาคือการปรับจูน hyperparameter ซึ่งช่วยได้น้อยมาก (silhouette 0.364 -> 0.369) ซึ่งไฟล์ผลลัพธ์สามารถเปิดได้ที่ RESULT_DATA/cluster_result.csv หรือสามารถดูภาพการ clustering ที่ภาพ Summary: K-Means ที่ k = 3 แบ่งกลุ่มได้ในระดับพอใช้ (silhouette 0.364)

**ข้อจำกัด**
- ข้อมูลไม่มี label จึงใช้ Accuracy, Precision, Recall, F1-score ไม่ได้ วัดผลได้แค่ตัวชี้วัดภายในตามที่สรุปเป็นตารางไปข้างต้น
- ในส่วนลิงค์ที่ 2 มี labels เเต่อาจจะไม่สำพันธ์กับข้อมูลเช่น valence, arousal, stress ซึ่งผมมองว่าอาจจะยังไม่สอดคล้องกับการที่จะเอามา clustering เท่าไหร่

**สิ่งที่จะทำต่อ**
- ถ้าใน lab ถัดๆไป ผมสามารถ deep deep learning ได้มากกว่านี้ เช่น สามารถรู้หลักการในการสร้าง labels เองโดยที่ไม่ทำให้กลุ่มข้อมูลเพี้ยน หรือ นำ labels ที่มันไม่มีความสอดคล้องกันมาทำการ clustering ผมจะลองกลับมาทำ
- ศึกษาหาเกี่ยวกับเรื่อง คำศัพท์ต่างๆ เเละเรียนรู้ความหมายของมันให้มากกว่านี้

