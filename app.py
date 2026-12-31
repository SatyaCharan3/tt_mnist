import base64
import io
from pathlib import Path
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms
from safetensors.torch import load_model
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ==========================================
# 1. SETUP & MODEL DEFINITION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "mnist_production.safetensors"
device = "cuda" if torch.cuda.is_available() else "cpu"

class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# Load production weights into memory
model = MNISTNet().to(device)
load_model(model, WEIGHTS_PATH, device=device)
model.eval()

app = FastAPI()

class DrawingPayload(BaseModel):
    image_data: str  # Base64 PNG string from HTML canvas

# ==========================================
# 2. IMAGE PREPROCESSING (Matches MNIST)
# ==========================================
def preprocess_canvas_image(base64_str: str) -> torch.Tensor:
    # Strip header ("data:image/png;base64,") and decode
    header, encoded = base64_str.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")  # Grayscale (0=Black, 255=White)

    # Crop to bounding box of the drawn digit and center it (crucial for MNIST accuracy)
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
        # Pad into a square with margin so digit isn't stretched
        max_side = max(img.size)
        padded = Image.new("L", (int(max_side * 1.4), int(max_side * 1.4)), 0)
        paste_x = (padded.width - img.width) // 2
        paste_y = (padded.height - img.height) // 2
        padded.paste(img, (paste_x, paste_y))
        img = padded

    # Resize to 28x28 and convert to Tensor [1, 1, 28, 28]
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    return tensor

# ==========================================
# 3. ROUTES
# ==========================================
@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "index.html")

@app.post("/predict")
def predict_digit(payload: DrawingPayload):
    tensor = preprocess_canvas_image(payload.image_data)
    
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        confidence, pred = torch.max(probs, dim=0)

    return {
        "digit": int(pred.item()),
        "confidence": round(float(confidence.item()) * 100, 2),
        "all_probs": [round(float(p) * 100, 1) for p in probs]
    }
