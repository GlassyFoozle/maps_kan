import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, top_k_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from kan import KAN
import time
import numpy as np

# --- 1. Custom Model with Embedding Layers ---
class KANWithEmbeddings(nn.Module):
    def __init__(self, n_weather, n_ship_type, n_classes, emb_dim=8):
        super().__init__()
        self.weather_emb = nn.Embedding(n_weather, emb_dim)
        self.ship_type_emb = nn.Embedding(n_ship_type, emb_dim)
        kan_input_dim = emb_dim + emb_dim + 2
        # Increased model capacity as recommended before
        self.kan = KAN(width=[kan_input_dim, 64, 32, n_classes], grid=5, k=3)

    def forward(self, x_cat, x_num):
        weather_e = self.weather_emb(x_cat[:, 0])
        ship_type_e = self.ship_type_emb(x_cat[:, 1])
        x = torch.cat([weather_e, ship_type_e, x_num], dim=1)
        return self.kan(x)

# --- NEW: Reusable Evaluation Function for Top-K Accuracy ---
@torch.no_grad()
def evaluate_model(model, loader, device, k=3):
    model.eval()
    all_preds = []
    all_labels = []
    for x_cat_batch, x_num_batch, y_batch in loader:
        x_cat_batch, x_num_batch = x_cat_batch.to(device), x_num_batch.to(device)
        outputs = model(x_cat_batch, x_num_batch)
        all_preds.append(outputs.cpu().numpy())
        all_labels.append(y_batch.numpy())
    
    y_true = np.concatenate(all_labels)
    y_pred_probs = np.concatenate(all_preds)
    y_pred_labels = y_pred_probs.argmax(axis=1)

    top1 = accuracy_score(y_true, y_pred_labels)
    topk = top_k_accuracy_score(y_true, y_pred_probs, k=k, labels=np.arange(y_pred_probs.shape[1]))
    
    return top1, topk, y_true, y_pred_labels

# --- Main Training and Evaluation Script ---
def main():
    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data Loading and Preprocessing ---
    # (This section remains the same)
    try:
        df = pd.read_csv('data.csv', encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv('data.csv', encoding='cp949')

    print(f"Successfully loaded data with {len(df)} rows.")

    encoders = {
        col: LabelEncoder().fit(df[col])
        for col in ['Weather', 'Ship_Type', 'Accident_Type']
    }
    df['weather_le'] = encoders['Weather'].transform(df['Weather'])
    df['ship_type_le'] = encoders['Ship_Type'].transform(df['Ship_Type'])
    df['accident_type_le'] = encoders['Accident_Type'].transform(df['Accident_Type'])

    X_cat = df[['weather_le', 'ship_type_le']].values.astype(np.int64)
    X_num = df[['latitude', 'longitude']].values.astype(np.float32)
    y = df['accident_type_le'].values.astype(np.int64)

    X_cat_train, X_cat_temp, X_num_train, X_num_temp, y_train, y_temp = train_test_split(
        X_cat, X_num, y, test_size=0.2, random_state=42, stratify=y)
    
    X_cat_val, X_cat_test, X_num_val, X_num_test, y_val, y_test = train_test_split(
        X_cat_temp, X_num_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    scaler = StandardScaler()
    X_num_train_scaled = scaler.fit_transform(X_num_train)
    X_num_val_scaled = scaler.transform(X_num_val)
    X_num_test_scaled = scaler.transform(X_num_test)

    # --- Create DataLoaders ---
    batch_size = 256
    train_dataset = TensorDataset(torch.tensor(X_cat_train), torch.tensor(X_num_train_scaled), torch.tensor(y_train))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(torch.tensor(X_cat_val), torch.tensor(X_num_val_scaled), torch.tensor(y_val))
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_dataset = TensorDataset(torch.tensor(X_cat_test), torch.tensor(X_num_test_scaled), torch.tensor(y_test))
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # --- Model, Optimizer, and Loss Function ---
    model = KANWithEmbeddings(
        n_weather=len(encoders['Weather'].classes_),
        n_ship_type=len(encoders['Ship_Type'].classes_),
        n_classes=len(encoders['Accident_Type'].classes_),
        emb_dim=8
    ).to(device)

    # **CRITICAL FIX 2:** Soften the class weights using a square root
    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    softened_weights = np.sqrt(class_weights)
    class_weights_tensor = torch.tensor(softened_weights, dtype=torch.float32).to(device)
    print("Class weights softened.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4) # Using the lower learning rate
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    # **CHANGE:** Scheduler now monitors the Top-3 validation score (higher is better)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=8)

    # --- Training Loop ---
    epochs = 100 # Allow more epochs
    best_val_top3 = -1.0
    patience_limit = 10 # Increased patience
    patience_counter = 0
    best_model_state = None

    print("\nStarting enhanced model training with softened weights and Top-3 focus...")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        for x_cat_batch, x_num_batch, y_batch in train_loader:
            # (Standard training step)
            x_cat_batch, x_num_batch, y_batch = x_cat_batch.to(device), x_num_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_cat_batch, x_num_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        # Validation using the new evaluation function
        val_top1, val_top3, _, _ = evaluate_model(model, val_loader, device, k=3)
        scheduler.step(val_top3)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}], Val Top-1: {val_top1:.4f}, Val Top-3: {val_top3:.4f}")

        # **CHANGE:** Early stopping now monitors the Top-3 validation score
        if val_top3 > best_val_top3:
            best_val_top3 = val_top3
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")

    # --- Final Evaluation ---
    print("\nEvaluating best model on the test set...")
    model.load_state_dict(best_model_state)
    
    test_top1, test_top3, y_true, y_pred = evaluate_model(model, test_loader, device, k=3)

    print(f"\nTest Top-1 Accuracy: {test_top1 * 100:.2f}%")
    print(f"Test Top-3 Accuracy: {test_top3 * 100:.2f}% (Best Val Top-3 was {best_val_top3:.4f})")
    
    target_names = encoders['Accident_Type'].classes_
    print("\nClassification Report (Top-1):")
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))

if __name__ == "__main__":
    main()