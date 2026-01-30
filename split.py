import pandas as pd
import os
import shutil
import random

# ---------------- INPUTS ----------------
IMG_SRC_DIR = r"E:\Hrushikesh\Ocular_Disease\ocular\ODIR-5K\Training Images"
FULL_DF = r"E:\Hrushikesh\Ocular_Disease\ocular\full_df.csv"

# ---------------- OUTPUTS ----------------
BASE_OUT = r"E:\Hrushikesh\Ocular_Disease\ocular"
TRAIN_IMG_DIR = os.path.join(BASE_OUT, "train_folder")
TEST_IMG_DIR = os.path.join(BASE_OUT, "test_folder")

TRAIN_CSV = os.path.join(BASE_OUT, "train.csv")
TEST_CSV = os.path.join(BASE_OUT, "test.csv")

TEST_SIZE = 784
RANDOM_SEED = 42

# ---------------- LABEL PARSER ----------------
def keyword_to_onehot(text):
    onehot = [0]*8  # [N,D,G,C,A,H,M,O]
    if pd.isna(text):
        return onehot

    text = str(text).lower().replace("，", ",")

    if "normal" in text:
        onehot[0] = 1
    if "diabetes" in text or "diabetic retinopathy" in text:
        onehot[1] = 1
    if "glaucoma" in text:
        onehot[2] = 1
    if "cataract" in text or "lens" in text:
        onehot[3] = 1
    if "age-related macular degeneration" in text or "amd" in text or "drusen" in text:
        onehot[4] = 1
    if "hypertensive" in text or "hypertension" in text:
        onehot[5] = 1
    if "myopia" in text:
        onehot[6] = 1

    if sum(onehot[:7]) == 0:
        onehot[7] = 1

    return onehot


# ---------------- CREATE DIRS ----------------
os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
os.makedirs(TEST_IMG_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv(FULL_DF)
rows = []

for _, row in df.iterrows():

    # LEFT
    left_img = os.path.join(IMG_SRC_DIR, str(row["Left-Fundus"]))
    if os.path.exists(left_img):
        labels = keyword_to_onehot(row["Left-Diagnostic Keywords"])
        rows.append((left_img, labels))

    # RIGHT
    right_img = os.path.join(IMG_SRC_DIR, str(row["Right-Fundus"]))
    if os.path.exists(right_img):
        labels = keyword_to_onehot(row["Right-Diagnostic Keywords"])
        rows.append((right_img, labels))

print("Total valid images:", len(rows))

# ---------------- RANDOM SPLIT ----------------
random.seed(RANDOM_SEED)
random.shuffle(rows)

test_rows = rows[:TEST_SIZE]
train_rows = rows[TEST_SIZE:]

# ---------------- COPY IMAGES + CSV ----------------
train_data, test_data = [], []

def copy_and_record(src, dst_dir, labels, store):
    fname = os.path.basename(src)
    dst = os.path.join(dst_dir, fname)
    shutil.copy2(src, dst)
    store.append([dst] + labels)

for img, labels in train_rows:
    copy_and_record(img, TRAIN_IMG_DIR, labels, train_data)

for img, labels in test_rows:
    copy_and_record(img, TEST_IMG_DIR, labels, test_data)

# ---------------- SAVE CSVs ----------------
cols = ["filepath","N","D","G","C","A","H","M","O"]

pd.DataFrame(train_data, columns=cols).to_csv(TRAIN_CSV, index=False)
pd.DataFrame(test_data, columns=cols).to_csv(TEST_CSV, index=False)

print("✅ Train images:", len(train_data))
print("✅ Test images:", len(test_data))
print("NO OVERLAP:", set([r[0] for r in train_data]).isdisjoint([r[0] for r in test_data]))
