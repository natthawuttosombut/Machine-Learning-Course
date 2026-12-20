import os
import numpy as np
import pandas as pd


data_dir = "CSV_DATA"
out_dir = "RESULT_DATA"
file_name = "features_raw.csv"

fs = 128
window_sec = 4
window = fs * window_sec

region_info = {

    #key dict
    "Frontal" : ["Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8"],
    "Central" : ["FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4"],
    "Temporal" : ["T7", "T8"],
    "Parietal" : ["CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8"],
    "Occipital" : ["PO3", "PO4", "O1", "Oz", "O2"],

}

def get_region(channel):
    for region in region_info:
        if channel in region_info[region]: #["Fp1"]
            return region
    return "Unknown"

#หั่น
def load_all_data():
    df = pd.read_csv(os.path.join(data_dir, file_name),usecols=range(32))
    n_window = len(df) // window
    print("Recording : ", df.shape, "->", n_window, "window x", df.shape[1], "channels")  #rows = 8064, cols = 32 

    rows = []
    for channel in df.columns :
        region = get_region(channel)
        signal_all = df[channel].values

    
        for w in range (n_window):
            signal = signal_all[w * window:(w + 1) * window]
            segment_name = channel + "_w" + str(w).zfill(2)
            row = [segment_name, channel, region, w] + list(signal)
            rows.append(row)

    n_point = len(rows[0]) - 4
    columns = ["file", "channel", "region", "window"] + ["x" + str(i) for i in range (n_point)]
    return pd.DataFrame(rows, columns=columns)



if __name__ == "__main__":
    os.makedirs(out_dir, exist_ok=True)

    df = load_all_data()
    print("Data shape : ", df.shape)
    print(df["region"].value_counts().sort_index())

    df.to_csv(os.path.join(out_dir, "eeg_raw.csv"), index=False)
    print("Saved ->", os.path.join(out_dir, "eeg_raw.csv"))

