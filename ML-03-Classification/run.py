import subprocess
import sys
steps = ["load_data.py", "preprocess.py", "decision_tree.py", "fine_tune.py", "dt_compare.py", "plot_data.py"]

for step in steps:
    print("\n", step)
    subprocess.run([sys.executable, step],check=True)
print("\n Done!")