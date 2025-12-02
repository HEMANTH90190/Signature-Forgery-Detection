# utils/data.py
import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class SignatureDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.signers = sorted(os.listdir(root_dir))
        self.data = {}
        for signer in self.signers:
            signer_path = os.path.join(root_dir, signer)
            images = [os.path.join(signer_path, f) for f in os.listdir(signer_path) if f.endswith(".png")]
            self.data[signer] = images

    def __len__(self):
        return 10000

    def __getitem__(self, idx):
        same_class = random.randint(0, 1)
        signer1 = random.choice(self.signers)
        img1_path = random.choice(self.data[signer1])
        img1 = Image.open(img1_path).convert("L")

        if same_class:
            img2_path = img1_path
            while img2_path == img1_path:
                img2_path = random.choice(self.data[signer1])
            label = 1
        else:
            signer2 = signer1
            while signer2 == signer1:
                signer2 = random.choice(self.signers)
            img2_path = random.choice(self.data[signer2])
            label = 0

        img2 = Image.open(img2_path).convert("L")

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor([label], dtype=torch.float32)

def get_transforms():
    return transforms.Compose([
        transforms.Resize((100, 100)),  # smaller size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
