# train.py
import torch
from torch.utils.data import DataLoader
from utils.data import SignatureDataset, get_transforms
from utils.model import SiameseCNN
from utils.loss import ContrastiveLoss
import torch.optim as optim
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dir = "preprocessed/cedar"
model_path = "models/siamese_ckpt.pth"
os.makedirs("models", exist_ok=True)

transform = get_transforms()
dataset = SignatureDataset(train_dir, transform=transform)
train_loader = DataLoader(dataset, batch_size=8, shuffle=True)  # smaller batch for CPU

model = SiameseCNN().to(device)
criterion = ContrastiveLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

epochs = 10
for epoch in range(1, epochs+1):
    model.train()
    running_loss = 0.0
    for batch_idx, (img1, img2, label) in enumerate(train_loader):
        img1, img2, label = img1.to(device), img2.to(device), label.to(device)
        optimizer.zero_grad()
        out1, out2 = model(img1, img2)
        loss = criterion(out1, out2, label)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if (batch_idx+1) % 50 == 0:
            print(f"Epoch [{epoch}/{epochs}], Step [{batch_idx+1}], Loss: {loss.item():.4f}")
    print(f"✅ Epoch [{epoch}/{epochs}] completed, Avg Loss: {running_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), model_path)
print(f"✅ Model saved at {model_path}")
