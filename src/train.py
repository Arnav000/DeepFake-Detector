import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataset import get_data_loaders
from model import DeepfakeDetector
import os
from sklearn.metrics import accuracy_score, f1_score

def train_model(data_dir, num_epochs=10, batch_size=32, learning_rate=0.001):
    # Setup Data Loaders (use small sample sizes if dataset is not downloaded yet)
    print("Initializing Data Loaders...")
    train_loader, val_loader = get_data_loaders(data_dir, batch_size=batch_size)
    
    if train_loader is None:
        print("Data load failed. Cannot start training.")
        return

    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize Model, Loss Function, and Optimizer
    model = DeepfakeDetector(pretrained=True).to(device)
    criterion = nn.BCELoss() # Binary Cross Entropy for probability output (0 to 1)
    optimizer = optim.Adam(model.base_model.fc.parameters(), lr=learning_rate) # Train only final layers

    best_val_acc = 0.0

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # Training Phase
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]") as pbar:
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * images.size(0)
                pbar.set_postfix({'loss': loss.item()})
                
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            with tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]") as pbar:
                for images, labels in pbar:
                    images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    
                    # Store predictions for Scikit-learn metrics
                    preds = (outputs > 0.5).float()
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score(all_labels, all_preds)
        val_f1 = f1_score(all_labels, all_preds)

        print(f"Epoch {epoch+1} Results -> Train Loss: {epoch_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Accuracy: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        # Save the best model locally
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_deepfake_model.pth")
            print("Saved new best model checkpoint!")
            
    print(f"Training Complete. Best Validation Accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    # Point this to the data/ folder where your real/fake images are
    DATA_DIRECTORY = "data/" 
    
    print("Initializing Deepfake Detector Training Pipeline...")
    train_model(DATA_DIRECTORY, num_epochs=10, batch_size=32)
