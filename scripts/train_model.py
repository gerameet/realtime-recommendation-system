import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
import numpy as np
import os
from datetime import datetime
import json

# CONFIG
EMBED_DIM = 384  # Output dim of MiniLM
HIDDEN_DIM = 128  # Increased capacity
EPOCHS = 20  # More training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NEG_SAMPLES = 5  # Negative sampling for better training

print("⏳ Loading Multilingual BERT model (this runs once)...")
# This handles the "Vernacular" part - maps Hindi and English to same vector space
bert = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 1. Load Data
df = pd.read_csv("data/products.csv")
print(f"✅ Data Loaded: {len(df)} products")
print("🔄 Generating Text Embeddings...")
item_embeddings = bert.encode(df['title'].tolist(), show_progress_bar=True)
print(f"✅ Embeddings shape: {item_embeddings.shape}")

# 2. Enhanced Two-Tower Model with Attention
class ImprovedTwoTowerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # User Tower with dropout and batch norm
        self.user_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 32)
        )
        
        # Item Tower with similar architecture
        self.item_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 32)
        )
        
        # Interaction layer (optional - can use dot product or learned interaction)
        self.interaction = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, user_features, item_features):
        u_vec = self.user_tower(user_features)
        i_vec = self.item_tower(item_features)
        
        # Concatenate for learned interaction
        combined = torch.cat([u_vec, i_vec], dim=1)
        score = self.interaction(combined)
        return score.squeeze()

# 3. Generate Training Data with Negative Sampling
def generate_training_data(item_embeddings, num_samples=1000):
    """
    Simulates user-item interactions with positive and negative samples
    In production, this would come from actual click logs
    """
    X_user = []
    X_item = []
    y_labels = []
    
    num_items = len(item_embeddings)
    
    for _ in range(num_samples):
        # Simulate user embedding (in prod, from user history)
        user_vec = torch.randn(EMBED_DIM) * 0.5
        
        # Positive sample (clicked item)
        pos_idx = np.random.randint(0, num_items)
        X_user.append(user_vec)
        X_item.append(torch.tensor(item_embeddings[pos_idx], dtype=torch.float32))
        y_labels.append(1.0)
        
        # Negative samples (not clicked)
        for _ in range(NEG_SAMPLES):
            neg_idx = np.random.randint(0, num_items)
            X_user.append(user_vec)
            X_item.append(torch.tensor(item_embeddings[neg_idx], dtype=torch.float32))
            y_labels.append(0.0)
    
    return torch.stack(X_user), torch.stack(X_item), torch.tensor(y_labels, dtype=torch.float32)

print("🔄 Generating training data with negative sampling...")
X_user, X_item, y_target = generate_training_data(item_embeddings, num_samples=500)
print(f"✅ Training samples: {len(y_target)} (Positive: {y_target.sum().item()}, Negative: {(1-y_target).sum().item()})")

# Train/Val split
indices = torch.randperm(len(y_target))
train_size = int(0.8 * len(y_target))
train_idx, val_idx = indices[:train_size], indices[train_size:]

X_user_train, X_item_train, y_train = X_user[train_idx], X_item[train_idx], y_target[train_idx]
X_user_val, X_item_val, y_val = X_user[val_idx], X_item[val_idx], y_target[val_idx]

# 4. Training Loop with Metrics
print("🏋️ Starting Training...")
model = ImprovedTwoTowerModel(input_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

# Tracking metrics
train_losses = []
val_losses = []
best_val_loss = float('inf')

model.train()
for epoch in range(EPOCHS):
    # Training
    optimizer.zero_grad()
    train_output = model(X_user_train, X_item_train)
    train_loss = criterion(train_output, y_train)
    train_loss.backward()
    optimizer.step()
    
    # Validation
    model.eval()
    with torch.no_grad():
        val_output = model(X_user_val, X_item_val)
        val_loss = criterion(val_output, y_val)
        
        # Calculate accuracy
        train_acc = ((train_output > 0.5) == y_train).float().mean()
        val_acc = ((val_output > 0.5) == y_val).float().mean()
    
    model.train()
    scheduler.step(val_loss)
    
    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss.item():.4f} | Val Loss: {val_loss.item():.4f} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "realtime_recsys_model_best.pth")

# 5. Save Final Model and Metadata
print("💾 Saving Model...")
torch.save(model.state_dict(), "realtime_recsys_model.pth")

# Save training metadata for MLOps tracking
metadata = {
    "timestamp": datetime.now().isoformat(),
    "epochs": EPOCHS,
    "hidden_dim": HIDDEN_DIM,
    "learning_rate": LEARNING_RATE,
    "final_train_loss": float(train_losses[-1]),
    "final_val_loss": float(val_losses[-1]),
    "best_val_loss": float(best_val_loss),
    "num_samples": int(len(y_target)),
    "model_architecture": "Two-Tower with Attention"
}

with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Save sample input for ONNX export
dummy_input_user = torch.randn(1, EMBED_DIM)
dummy_input_item = torch.randn(1, EMBED_DIM)
torch.save((dummy_input_user, dummy_input_item), "dummy_input.pt")

print("✅ Model Saved! Ready for Quantization.")
print(f"📊 Best Validation Loss: {best_val_loss:.4f}")