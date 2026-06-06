import torch
from torch.utils.data import DataLoader, Dataset


class ArrayImageDataset(Dataset):
    """Dataset over in-memory image-like arrays."""

    def __init__(self, images, labels, transform=None):
        if len(images) != len(labels):
            raise ValueError("images and labels must have the same length")
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = torch.tensor(self.images[idx], dtype=torch.float32)
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label


def make_image_loader(dataset, batch_size=2):
    """Batch a custom image Dataset."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

