
import torch
import torch.nn as nn
import pandas as pd
import shutil

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from ml.src.models.resnet import CattleResNet
from ml.src.data.transforms import get_train_transforms, get_eval_transforms


# ================= CONFIGURATION =================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Cattle_Resized"
MANIFEST_DIR = ROOT / "ml/artifacts/manifests"
SAVE_DIR = ROOT / "ml/artifacts/checkpoints"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 16
ADDITIONAL_EPOCHS = 15

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

PATIENCE = 5
MIN_DELTA = 0.001

CHECKPOINT_PATH = SAVE_DIR / "resnet_best.pth"
BACKUP_PATH = SAVE_DIR / "resnet_previous_best.pth"


# ================= DATASET =================

class CattleDataset(Dataset):

    def __init__(self, csv_path, class_names, transform):
        self.df = pd.read_csv(csv_path)
        self.class_names = class_names

        self.class_to_idx = {
            name: i for i, name in enumerate(class_names)
        }

        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = DATA_DIR / row["image_path"]

        image = Image.open(image_path).convert("RGB")

        label = self.class_to_idx[row["class_name"]]

        if self.transform:
            image = self.transform(image)

        return image, label


# ================= TRAIN / VALIDATION =================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# ================= MAIN =================

def main():

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load manifests
    train_df = pd.read_csv(MANIFEST_DIR / "train.csv")

    class_names = sorted(train_df["class_name"].unique())

    print("Number of breeds:", len(class_names))
    print("Training images:", len(train_df))

    # Datasets
    train_dataset = CattleDataset(
        MANIFEST_DIR / "train.csv",
        class_names,
        get_train_transforms(224)
    )

    val_dataset = CattleDataset(
        MANIFEST_DIR / "val.csv",
        class_names,
        get_eval_transforms(224)
    )

    test_dataset = CattleDataset(
        MANIFEST_DIR / "test.csv",
        class_names,
        get_eval_transforms(224)
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Check existing checkpoint
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Existing ResNet checkpoint not found. "
            "Cannot resume training."
        )

    # Backup previous best model
    shutil.copy2(CHECKPOINT_PATH, BACKUP_PATH)

    print("\nLoading existing ResNet checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["class_names"] != class_names:
        raise ValueError(
            "Checkpoint classes do not match dataset classes."
        )

    # Create model and load previous weights
    model = CattleResNet(
        num_classes=len(class_names),
        backbone="resnet50",
        pretrained=False,
        freeze_backbone=False
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Resuming from epoch:", checkpoint["epoch"])

    # Unfreeze selected ResNet layers
    model.unfreeze_layers(["layer3", "layer4", "fc"])

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Lower LR for pretrained backbone, higher for classifier
    optimizer = torch.optim.AdamW([
        {
            "params": [
                p for n, p in model.model.named_parameters()
                if p.requires_grad and "fc" not in n
            ],
            "lr": LEARNING_RATE
        },
        {
            "params": [
                p for n, p in model.model.named_parameters()
                if p.requires_grad and "fc" in n
            ],
            "lr": LEARNING_RATE
        }
    ], weight_decay=WEIGHT_DECAY)

    # Early stopping
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    print("\nStarting ResNet fine-tuning...")

    for epoch in range(ADDITIONAL_EPOCHS):

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion
        )

        print(
            f"\nEpoch {epoch + 1}/{ADDITIONAL_EPOCHS}"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2%}"
        )

        # Save only when validation loss improves
        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "model_name": "resnet",
                "epoch": checkpoint["epoch"] + epoch + 1
            }, CHECKPOINT_PATH)

            print("Best checkpoint saved!")

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Early stopping
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered!")
            break

    # ================= FINAL TEST =================

    print("\nLoading best checkpoint...")

    best_checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    test_loss, test_acc = run_epoch(
        model, test_loader, criterion
    )

    print("\n========== FINAL RESULTS ==========")

    print("Best fine-tuning epoch:", best_epoch)
    print("Test Loss:", round(test_loss, 4))
    print("Test Accuracy:", f"{test_acc:.2%}")

    print("Checkpoint:", CHECKPOINT_PATH)

    print("===================================")


if __name__ == "__main__":
    main()
