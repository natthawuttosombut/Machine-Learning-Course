import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch #ความถี่
from scipy.stats import skew, kurtosis #รูปคลื่น

OUT_DIR = "RESULT_DATA"
FS = 128
CUT_OFF = 40
ID_COLS = ["file", "channel", "region", "window"] #load_data.py

#standard wave_signal
BANDS = {

    "delta" : [0.5, 4], 
    "theta" : [4, 8],
    "alpha" : [8, 13],
    "beta" : [13, 30],
    "gamma" : [30, 40]
}

#low_pass_filter
def lowpass_filter(signal, cut_off = CUT_OFF, fs = FS, order = 4):
    nyq = fs / 2
    b, a = butter(order, cut_off / nyq, btype="low")
    return filtfilt(b, a, signal)

def band_power(signal, fs=FS):
    freqs, psd = welch(signal, fs = fs, nperseg=256)
    powers = {}
    for name in BANDS:
        low = BANDS[name][0]
        high = BANDS[name][1]
        idx = (freqs >= low) & (freqs < high)
        powers[name] = np.sum(psd[idx]) * (freqs[1] - freqs[0])
    return powers


def extract_features(signal):
    f = {}

    f["mean"] = np.mean(signal)
    f["std"] = np.std(signal)
    f["min"] = np.min(signal)
    f["max"] = np.max(signal)
    f["range"] = np.max(signal) - np.min(signal)
    f["skewness"] = skew(signal)
    f["kurtosis"] = kurtosis(signal)
    f["line_length"] = np.sum(np.abs(np.diff(signal)))
    f["zero_cross"] = np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0)


    powers = band_power(signal)
    total = sum(powers.values())
    for name in powers:
        f["log_" + name] = np.log10(powers[name] + 1e-10)
        f["rel_" + name] = powers[name] / total
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))        
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    print("Raw data : ", raw.shape)

feature_rows = []
for i in range(len(raw)):
    signal = raw.loc[i, signal_cols].values.astype(float)
    signal = lowpass_filter(signal)
    feats = extract_features(signal)
    for c in ID_COLS:
        feats[c] = raw.loc[i, c]
    feature_rows.append(feats)
feature = pd.DataFrame(feature_rows)


cols = ID_COLS + [c for c in feature.columns if c not in ID_COLS]
feature = feature[cols]

feature.to_csv(os.path.join(OUT_DIR, "eeg_features.csv"), index=False)
print("Feature Table : ", feature.shape)
print("Saved -> ", os.path.join(OUT_DIR, "eeg_features.csv"))









