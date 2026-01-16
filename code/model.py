import datetime
import os
import pickle

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader


current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


class CustomLoss(nn.Module):
    """
    Hybrid loss function combining MSE and MAE.
    Larger target values are emphasized via a binary mask.
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

    def forward(self, inputs, targets):
        mask = (targets > 0.03).float()
        return (
            0.7 * self.mse(inputs * mask, targets * mask)
            + 0.3 * self.mae(inputs * (1 - mask), targets * (1 - mask))
        )


def load_and_preprocess_data(file_path, scaler_info=None, is_train=True):
    """
    Load CSV data and apply feature standardization.
    Feature columns are automatically inferred during training and reused for evaluation.
    """
    df = pd.read_csv(file_path)
    target_col = 'delta_S'

    if is_train:
        feature_cols = df.filter(regex=r'^S_(.*)$').columns.tolist()
        features = df[feature_cols].values.astype(np.float32)
        targets = df[[target_col]].values.astype(np.float32)

        scaler = StandardScaler()
        features = scaler.fit_transform(features)

        scaler_info = {
            'scaler': scaler,
            'feature_cols': feature_cols
        }

    else:
        if scaler_info is None:
            raise ValueError("scaler_info must be provided for evaluation data")

        scaler = scaler_info['scaler']
        feature_cols = scaler_info['feature_cols']

        df_features = df.reindex(columns=feature_cols, fill_value=0)
        features = scaler.transform(df_features.values.astype(np.float32))
        targets = df[[target_col]].values.astype(np.float32)

    features = torch.tensor(features, dtype=torch.float32)
    targets = torch.tensor(targets, dtype=torch.float32)

    return features, targets, scaler_info


class EnhancedMLP(nn.Module):
    """
    Feed-forward neural network used for ΔS prediction.
    """
    def __init__(self, input_dim, output_dim=1):
        super().__init__()

        hidden_dims = [512, 32]
        dropouts = [0.0, 0.0]

        layers = []
        for i in range(len(hidden_dims)):
            layers.append(
                nn.Linear(
                    input_dim if i == 0 else hidden_dims[i - 1],
                    hidden_dims[i]
                )
            )
            layers.append(nn.GELU())
            if dropouts[i] > 0:
                layers.append(nn.Dropout(dropouts[i]))

        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_model(
    model,
    model_path,
    train_features,
    train_targets,
    val_features,
    val_targets,
    epochs=200,
    batch_size=128,
    lr=1e-4,
    patience=20,
    min_delta=1e-5
):
    """
    Train the model with early stopping based on validation loss.
    """
    train_loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_features, val_targets),
        batch_size=batch_size
    )

    criterion = CustomLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.004
    )

    best_val_loss = float('inf')
    counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)

        model.eval()
        val_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                batch_size = inputs.size(0)
                val_loss += criterion(outputs, targets).item() * batch_size
                total_samples += batch_size

        train_loss = epoch_loss / len(train_loader.dataset)
        val_loss = val_loss / total_samples

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            counter = 0
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )


def evaluate_model(model, features, targets, eval_file_path):
    """
    Evaluate a trained model and save predictions to CSV.
    """
    model.eval()
    with torch.no_grad():
        predictions = model(features)
        predictions = torch.clamp(predictions, min=0)

    mse = nn.MSELoss()(predictions, targets).item()
    r2 = 1 - torch.var(targets - predictions) / torch.var(targets)

    print("\nTest Results:")
    print(f"MSE: {mse:.4f}")
    print(f"R^2: {r2.item():.4f}")

    df_test = pd.read_csv(eval_file_path)
    df_test['test_value'] = predictions.numpy()

    file_name = os.path.basename(eval_file_path)
    df_test.to_csv(
        f"test_{current_time}_{file_name}",
        index=False
    )
