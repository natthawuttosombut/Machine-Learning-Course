

import subprocess  #ใช้รันโปรเเกรมอื่นด้วย
import sys 

steps = ["load_data.py", "preprocess.py", "k_mean.py", "evaluation.py", "tune_kmean.py", "plot_result.py"]  #รายชื่อไฟล์ เรียงตามลำดับที่ต้องรัน

for step in steps: 
    print("\n", step)  
    subprocess.run([sys.executable, step], check=True)  

print("\nDone! See RESULT_DATA/ (csv) and figures/ (png)") 