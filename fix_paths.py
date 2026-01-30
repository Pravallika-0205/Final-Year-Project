import pandas as pd
import os

# ---------------- PATHS ----------------
FULL_DF = r"E:\Hrushikesh\Ocular_Disease\ocular\full_df.csv"
IMG_DIR = r"E:\Hrushikesh\Ocular_Disease\ocular\ODIR-5K\Training Images"
OUT_CSV = r"E:\Hrushikesh\Ocular_Disease\ocular\fixed_full_df.csv"

# ---------------- LABEL MAPPING ----------------
def keyword_to_onehot(text):
    onehot = [0]*8  # [N,D,G,C,A,H,M,O]

    if pd.isna(text):
        return onehot

    text = str(text).lower()

    if "normal" in text:
        onehot[0] = 1
    if "diabetes" in text or "diabetic" in text or "retinopathy" in text:
        onehot[1] = 1
    if "glaucoma" in text:
        onehot[2] = 1
    if "cataract" in text or "lens" in text:
        onehot[3] = 1
    if "amd" in text or "macular" in text or "drusen" in text:
        onehot[4] = 1
    if "hypertension" in text or "hypertensive" in text:
        onehot[5] = 1
    if "myopia" in text:
        onehot[6] = 1

    # Other
    if sum(onehot[1:7]) == 0 and onehot[0] == 0:
        onehot[7] = 1

    return onehot


# ---------------- BUILD CLEAN DATA ----------------
df = pd.read_csv(FULL_DF)
rows = []

for _, row in df.iterrows():

    # -------- LEFT IMAGE --------
    left_img = os.path.join(IMG_DIR, str(row["Left-Fundus"]))
    if os.path.exists(left_img):
        labels = keyword_to_onehot(row["Left-Diagnostic Keywords"])
        rows.append([left_img] + labels)

    # -------- RIGHT IMAGE --------
    right_img = os.path.join(IMG_DIR, str(row["Right-Fundus"]))
    if os.path.exists(right_img):
        labels = keyword_to_onehot(row["Right-Diagnostic Keywords"])
        rows.append([right_img] + labels)

# ---------------- SAVE ----------------
cols = ["filepath","N","D","G","C","A","H","M","O"]
clean_df = pd.DataFrame(rows, columns=cols)

clean_df = clean_df.drop_duplicates(subset=["filepath"])
clean_df.to_csv(OUT_CSV, index=False)

print("✅ fixed_full_df.csv created")
print("Total samples:", len(clean_df))
print("Existing images:", clean_df["filepath"].apply(os.path.exists).sum())
