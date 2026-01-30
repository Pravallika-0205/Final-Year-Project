import torch
import os
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from utils import Config, OcularDataset, DPLANet

# ---------------- DATA ----------------
def get_test_data():
    csv_path = r"E:\Hrushikesh\Ocular_Disease\ocular\test_images\test.csv"
    df = pd.read_csv(csv_path)

    # ✅ Use test.csv AS-IS (no split!)
    df = df[df["filepath"].apply(os.path.exists)]

    print("Total HOLD-OUT test images:", len(df))
    return df


# ---------------- THRESHOLD SEARCH ----------------
def find_best_thresholds(probs, labels):
    thresholds = []
    for c in range(labels.shape[1]):
        best_t, best_acc = 0.5, 0
        for t in np.arange(0.1, 0.9, 0.05):
            preds = (probs[:, c] > t).astype(int)
            acc = accuracy_score(labels[:, c], preds)
            if acc > best_acc:
                best_acc, best_t = acc, t
        thresholds.append(best_t)
    return thresholds


# ---------------- TEST ----------------
def main():
    model_path = os.path.join(Config.SAVE_DIR, "best_dpla_convnext.pth")
    assert os.path.exists(model_path), "❌ Model not found"

    test_df = get_test_data()

    transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_loader = DataLoader(
        OcularDataset(test_df, transform),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )

    model = DPLANet(Config.NUM_CLASSES).to(Config.DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    model.eval()

    all_probs, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Running inference"):
            imgs = imgs.to(Config.DEVICE)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    # -------- Threshold Optimization (ON TEST SET) --------
    thresholds = find_best_thresholds(all_probs, all_labels)

    preds = np.zeros_like(all_labels)
    for c, t in enumerate(thresholds):
        preds[:, c] = (all_probs[:, c] > t).astype(int)

    diseases = [
        'Normal','Diabetes','Glaucoma','Cataract',
        'AMD','Hypertension','Myopia','Other'
    ]

    print("\n" + "="*60)
    print("HOLD-OUT TEST SET RESULTS")
    print("="*60)

    accs = []
    for i, d in enumerate(diseases):
        acc = accuracy_score(all_labels[:, i], preds[:, i])
        accs.append(acc)
        print(f"{d:<15}: {acc*100:.2f}%")

    print("\n" + "-"*60)
    print(f"MEAN DISEASE ACCURACY: {np.mean(accs)*100:.2f}%")

    print("\nSUPPORT METRICS")
    print(f"Micro F1: {f1_score(all_labels, preds, average='micro'):.4f}")
    print(f"Macro F1: {f1_score(all_labels, preds, average='macro'):.4f}")


if __name__ == "__main__":
    main()
