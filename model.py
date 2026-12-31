from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from safetensors.torch import save_model, load_model

# ==========================================
# 1. SETUP: PATHS & HARDWARE DEVICE
# ==========================================
# Always anchor file paths to the folder where THIS script lives
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WEIGHTS_PATH = BASE_DIR / "mnist_production.safetensors"

# Use GPU if available, otherwise fall back to CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {device}")


# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()          # Converts 28x28 image into 784 numbers
        self.fc1 = nn.Linear(28 * 28, 128)   # Hidden layer (784 inputs -> 128 neurons)
        self.relu = nn.ReLU()                # Activation function
        self.fc2 = nn.Linear(128, 10)        # Output layer (10 scores for digits 0-9)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


# ==========================================
# 3. TRAINING & EXPORT FUNCTION
# ==========================================
def train_and_export(epochs: int = 3):
    print("\n--- Starting Training Phase ---")
    
    # Download and load MNIST training dataset
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

    # Initialize model, loss function, and optimizer
    model = MNISTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(epochs):
        model.train()  # Enable training mode
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()            # 1. Clear old gradients
            outputs = model(images)          # 2. Forward pass (make predictions)
            loss = criterion(outputs, labels)# 3. Measure prediction error
            loss.backward()                  # 4. Calculate gradients (backprop)
            optimizer.step()                 # 5. Update model weights

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {avg_loss:.4f}")

    # Save weights safely for production
    model.eval()
    model.to("cpu")  # Move to CPU before saving so any server can load it later
    save_model(model, WEIGHTS_PATH)
    print(f"Training complete! Weights saved to: {WEIGHTS_PATH}")


# ==========================================
# 4. PRODUCTION INFERENCE FUNCTION
# ==========================================
def run_production_test():
    print("\n--- Starting Production Inference Phase ---")
    
    # 1. Create a fresh, empty model and inject the saved safetensors weights
    prod_model = MNISTNet().to(device)
    load_model(prod_model, WEIGHTS_PATH, device=device)
    prod_model.eval()  # Lock model into inference/prediction mode

    # 2. Grab 1 real image from the MNIST test set to test our production model
    test_data = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    sample_image, actual_label = test_data[0]  # Shape: [1, 28, 28]
    
    # Add a batch dimension so shape becomes [1, 1, 28, 28] (Batch=1, Channel=1, H=28, W=28)
    input_batch = sample_image.unsqueeze(0).to(device)

    # 3. Run prediction without tracking gradients (saves memory & runs faster)
    with torch.no_grad():
        logits = prod_model(input_batch)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    print(f"Actual Digit:    {actual_label}")
    print(f"Predicted Digit: {predicted_class.item()}")
    print(f"Confidence:      {confidence.item() * 100:.2f}%")


# ==========================================
# 5. MAIN EXECUTION ENTRY POINT
# ==========================================
if __name__ == "__main__":
    # Only train if the weights file doesn't exist yet
    if not WEIGHTS_PATH.exists():
        train_and_export(epochs=3)
    else:
        print(f"Found existing weights at {WEIGHTS_PATH}, skipping training.")

    # Run prediction using the saved .safetensors file
    run_production_test()
