# utils/enroll_verify.py
import numpy as np
import torch
from utils.model import SiameseCNN
from PIL import Image
from torchvision import transforms
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SiameseCNN().to(device)
model.load_state_dict(torch.load("models/siamese_ckpt.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((100,100)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def get_embedding(img_path):
    img = Image.open(img_path).convert("L")
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb, _ = model.forward(img, img)
    return emb.cpu().numpy().flatten()

def enroll(user_name, img_path):
    emb = get_embedding(img_path)
    os.makedirs("templates", exist_ok=True)
    np.save(f"templates/{user_name}.npy", emb)
    print(f"✅ {user_name} enrolled!")

def verify(user_name, img_path, threshold=0.5):
    try:
        if not os.path.exists(f"templates/{user_name}.npy"):
            print(f"❌ User '{user_name}' not enrolled")
            return False, 0.0, "User not enrolled"
        
        emb_saved = np.load(f"templates/{user_name}.npy")
        emb_new = get_embedding(img_path)
        dist = np.linalg.norm(emb_saved - emb_new)
        
        # Calculate confidence based on distance
        # Lower distance = higher confidence for genuine signatures
        # Higher distance = lower confidence for forged signatures
        confidence = max(0.0, min(1.0, 1.0 - (dist / threshold)))
        
        is_genuine = dist < threshold
        
        if is_genuine:
            print(f"✅ Signature verified as GENUINE for {user_name} (distance: {dist:.4f})")
        else:
            print(f"❌ Signature verified as FORGED for {user_name} (distance: {dist:.4f})")
            
        return is_genuine, confidence, f"Distance: {dist:.4f}"
        
    except Exception as e:
        print(f"❌ Error during verification: {str(e)}")
        return False, 0.0, f"Verification error: {str(e)}"
