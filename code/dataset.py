from torch.utils.data import Dataset
from pathlib import Path
import torch
import cv2
import orjson


class PipeConnectionsDataset(Dataset):
    def __init__(self, annotations_path, transform=None, size=None):
        super().__init__()
        self.size = size
        self.transform = transform
        self.annotations_path = annotations_path
        self.pairs = list(
            map(str, Path(self.annotations_path).glob("image_*crop_*.json"))
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        with open(self.pairs[idx], "rb") as file:
            pair = orjson.loads(file.read())

        image_path = (
            self.pairs[idx].replace(".json", ".jpg").replace("annotations", "images")
        )

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.size:
            image = cv2.resize(image, self.size)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        if self.transform:
            image = self.transform(image)

        source = torch.tensor(pair["source"], dtype=torch.float32)
        target = torch.tensor(pair["target"], dtype=torch.float32)
        pair_class = torch.tensor(pair["label"], dtype=torch.float32)

        return image, source, target, pair_class
