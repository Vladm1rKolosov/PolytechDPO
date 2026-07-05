import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader
import multiprocessing
from dataset import PipeConnectionsDataset
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from torchvision import transforms

DATASET_PATH = "E:/Python/RD_1/data/crop_dataset/annotations"


class PointEdgeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.conv1d = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 + 4, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, image, pt1, pt2):

        features = self.backbone(image)  # [B, 512, 1, 10]
        features = features.squeeze(2)  # [B, 512, 10]

        line_features = self.conv1d(features)  # [B, 128, 1]
        line_features = line_features.squeeze(-1)  # [B, 128]

        _, _, h, w = image.shape
        coords = torch.cat(
            [pt1[:, 0:1] / w, pt1[:, 1:2] / h, pt2[:, 0:1] / w, pt2[:, 1:2] / h], dim=1
        )  # [B, 4]

        combined = torch.cat([line_features, coords], dim=1)
        return self.classifier(combined)


if __name__ == "__main__":
    multiprocessing.freeze_support()

    transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    dataset = PipeConnectionsDataset(DATASET_PATH, transform=transform)
    dataset = torch.utils.data.Subset(dataset, range(250000))

    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=6,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    model = PointEdgeClassifier().cuda()

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    scaler = GradScaler("cuda")

    best_val_loss = float("inf")
    stop = 5
    stop_counter = 0
    epochs = range(20)

    for epoch in epochs:
        model.train()
        epoch_loss = 0

        for images, pts1, pts2, labels in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{epochs[-1] + 1}", leave=True
        ):
            images, pts1, pts2, labels = (
                images.cuda(non_blocking=True),
                pts1.cuda(non_blocking=True),
                pts2.cuda(non_blocking=True),
                labels.cuda(non_blocking=True),
            )

            with autocast("cuda"):
                loss = criterion(model(images, pts1, pts2).squeeze(), labels.float())

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, pts1, pts2, labels in val_loader:
                images, pts1, pts2, labels = (
                    images.cuda(),
                    pts1.cuda(),
                    pts2.cuda(),
                    labels.cuda(),
                )
                with autocast("cuda"):
                    val_loss += criterion(
                        model(images, pts1, pts2).squeeze(), labels.float()
                    ).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stop_counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            stop_counter += 1
            if stop_counter >= stop:
                print(f"Ранний стоп")
                break

        print(
            f"Epoch {epoch+1}/{epochs[-1] + 1} | train: {epoch_loss/len(train_loader):.4f} | val: {val_loss:.4f}"
        )

    torch.save(model.state_dict(), "edge_classifier.pth")
