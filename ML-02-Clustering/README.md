# ML-02-Clustering
 
 LAB02 Clustering หรือเเปลเป็นไทยว่า การจัดกลุ่มของข้อมูล ซึ่งข้อมูลดิบผมจะใช้คำว่า Raw data เเทน Dataset เพระา Dataset อ่านจะผ่านการประมวลผลมาเเล้ว จากโจทย์ที่ได้มา 3 โจทย์ผมเลือก Raw data เพราะเเน่นอนว่า Unsupervised ไม่จำเป็นต้องมี Target ก่อนให้ AI Train โดยผมได้ใช้โจทย์เเรกมาเพื่อนำมาใช้ในการทำ Lab ซึ่งหัวข้อก็คือ "ข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG)" โดยลิงค์ Raw Data คือลิงค์ https://www.kaggle.com/datasets/samnikolas/eeg-dataset ส่วนตัวลองไปเปรียบเทียบมาเเล้วคือว่า ลิงค์เเรกข้อมูลของเเถวของค่าที่วัดได้มีเยอะมากว่า ลิงค์สองถึง 10.8 เท่า โดยลิงค์เเรกมีข้อมูล rows = 8,064 cols = 32 เเละลิงค์ที่สองมี rows = 2,000 cols = 12 ซึ่งถ้ามีข้อมูลมากเท่าไหร่ Centroid (จุดศูนย์กลาง) ยิ่งแม่นขึ้น เเต่ข้อเสียของลิงค์เเรกก็คือว่า พวก labels ไม่มีมาให้ การที่จะเอามาประเมินประสิทธิภาพหรือตัวชี้วัดเลยไม่สามารถทำได้ (หรือปล่าว อันนี้ก็ต้องศึกษาต่อไป) เเละต่อไปนี้ก็จะเป็น ขั้นตอนของการ Process ตลอดในการทำ Lab02 ในครั้งนี้ครับ

### Dataset and Experiment Setup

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
