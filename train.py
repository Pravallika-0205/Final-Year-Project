import os
import glob
import pandas as pd
import torch
import torch.optim as optim
import torch.nn as nn
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from utils import Config, OcularDataset, DPLANet
from loss import FocalLoss

# ---------------- DATA ----------------
def get_train_val_data():
    csv_path = r"E:\Hrushikesh\Ocular_Disease\ocular\train_images\train.csv"
    df = pd.read_csv(csv_path)

    # ✅ USE CSV PATHS DIRECTLY (THEY ARE ALREADY CORRECT)
    df = df[df["filepath"].apply(os.path.exists)]

    print("Total valid images:", len(df))

    return train_test_split(df, test_size=0.15, random_state=42)



def compute_pos_weights(df):
    targets = ['N','D','G','C','A','H','M','O']
    pos = df[targets].sum()
    neg = len(df) - pos
    weights = neg / (pos + 1e-6)
    return torch.tensor(weights.values, dtype=torch.float32)


# ---------------- TRAIN ----------------
def main():
    os.makedirs(Config.SAVE_DIR, exist_ok=True)

    train_df, val_df = get_train_val_data()

    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    # --------- Transforms (Fundus-Optimized) ---------
    train_tf = transforms.Compose([
        transforms.Resize((420, 420)),
        transforms.RandomCrop(Config.IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1,0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_loader = DataLoader(
        OcularDataset(train_df, train_tf),
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        OcularDataset(val_df, val_tf),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # --------- Model ---------
    model = DPLANet(Config.NUM_CLASSES).to(Config.DEVICE)

    # --------- LOSS (CRITICAL) ---------
    pos_weight = compute_pos_weights(train_df).to(Config.DEVICE)
    criterion = FocalLoss(gamma=2)

    # --------- STAGE 1: Freeze Backbone ---------
    for p in model.features.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4
    )

    scaler = torch.cuda.amp.GradScaler()

    best_val = float("inf")

    print("🚀 Stage 1: Training Heads Only")
    for epoch in range(10):
        model.train()
        train_loss = 0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/10"):
            imgs = imgs.to(Config.DEVICE)
            labels = labels.to(Config.DEVICE)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        print(f"Stage1 Epoch {epoch+1} Loss: {train_loss/len(train_loader):.4f}")

    # --------- STAGE 2: Fine-tune Backbone ---------
    for p in model.features[-2:].parameters():
        p.requires_grad = True

    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-5,
        weight_decay=1e-4
    )

    print("🔥 Stage 2: Fine-tuning Backbone")
    for epoch in range(25):
        model.train()
        train_loss = 0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/25"):
            imgs = imgs.to(Config.DEVICE)
            labels = labels.to(Config.DEVICE)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        # --------- Validation ---------
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(Config.DEVICE)
                labels = labels.to(Config.DEVICE)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item()

        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), os.path.join(Config.SAVE_DIR, "best_dpla_convnext.pth"))
            print("💾 Model Saved")


if __name__ == "__main__":
    main()
