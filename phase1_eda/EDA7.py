"""
EDA-7: Time-based train/test split and fairness check
Input : eda6_output.csv  (590,540 rows x 189 columns, rows already in time order)
Output: nothing saved. Only printed checks.
Why   : the model must be tested on transactions that happen AFTER the ones it trained on.
        Rows are in time order, so the first 80% = past (train), the last 20% = future (test).
"""
import pandas as pd

PATH = r"C:\Users\pc\eda6_output.csv"  # change ONLY this if your file is elsewhere

# ---- 1. Load and prove it is the right file ----
df = pd.read_csv(PATH)
print("Loaded shape:", df.shape)                       # expect (590540, 189)
assert df.shape == (590540, 189), "Wrong file: this is not the final EDA-6 table"
assert df.select_dtypes('object').shape[1] == 0        # no text columns left

# ---- 2. Separate the answer (isFraud) from the features ----
y = df['isFraud']
X = df.drop(columns=['isFraud'])
print("Feature columns:", X.shape[1])                  # expect 188

# ---- 3. Split by position, no shuffling ----
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Train rows: {len(X_train):,}  fraud: {y_train.mean()*100:.2f}%")   # expect 472,432 and about 3.51%
print(f"Test rows : {len(X_test):,}  fraud: {y_test.mean()*100:.2f}%")     # expect 118,108 and about 3.44%
assert len(X_train) == 472432 and len(X_test) == 118108
assert X_train.index.max() < X_test.index.min()        # train is entirely before test

# ---- 4. Class-imbalance weight for XGBoost, from TRAIN only ----
scale_pos_weight = round((y_train == 0).sum() / (y_train == 1).sum(), 2)
print("scale_pos_weight (train only):", scale_pos_weight)                  # expect about 27.46

X_train.to_csv(r"C:\Users\pc\X_train.csv", index=False)
X_test.to_csv(r"C:\Users\pc\X_test.csv", index=False)
y_train.to_csv(r"C:\Users\pc\y_train.csv", index=False)
y_test.to_csv(r"C:\Users\pc\y_test.csv", index=False)

print("\n[SUCCESS] Preprocessing Pipeline complete! Files saved:")
print("→ X_train.csv, X_test.csv, y_train.csv, y_test.csv")
