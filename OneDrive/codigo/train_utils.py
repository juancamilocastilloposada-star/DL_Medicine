"""
train_utils.py - Bucle de entrenamiento reutilizable con early stopping y guardado de pesos.
Soporta entrenamiento con datos tabulares, series temporales e imagenes.
"""
import copy
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    return DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=shuffle)


def train_model(model, train_loader, val_loader, criterion, optimizer,
                max_epochs, patience, device="cpu", verbose=True,
                save_path: Optional[str] = None) -> Dict:
    model = model.to(device)
    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    stop_epoch = None
    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(max_epochs):
        model.train()
        tl = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tl += loss.item()
        train_losses.append(tl / len(train_loader))

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vl += criterion(model(xb), yb).item()
        val_losses.append(vl / len(val_loader))

        if val_losses[-1] < best_loss:
            best_loss = val_losses[-1]
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoca {epoch+1:03d}/{max_epochs} | Train {train_losses[-1]:.4f} | Val {val_losses[-1]:.4f} | Mejor {best_loss:.4f}")

        if epochs_no_improve >= patience:
            stop_epoch = epoch + 1
            if verbose:
                print(f"  Early stopping epoca {stop_epoch} (mejor: {best_loss:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path and best_state is not None:
        torch.save({"model_state_dict": best_state, "train_losses": train_losses, 
                     "val_losses": val_losses, "best_val_loss": best_loss}, save_path)
        if verbose:
            print(f"  Pesos guardados: {save_path}")

    return {"model": model, "train_losses": train_losses, "val_losses": val_losses,
            "best_val_loss": best_loss, "stop_epoch": stop_epoch}


def predict(model, loader, device="cpu") -> Tuple[np.ndarray, np.ndarray]:
    """Devuelve probabilidades (sigmoid) y etiquetas reales."""
    model = model.to(device)
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
            trues.append(yb.cpu().numpy())
    return np.concatenate(probs).flatten(), np.concatenate(trues).flatten()


def predecir_y_metricas(model, loader, device="cpu", nombre="Modelo"):
    """Evalua un modelo y retorna metricas completas.
    Usar esta funcion en lugar de predict() para evaluacion final."""
    from evaluation import format_report
    y_prob, y_true = predict(model, loader, device)
    return format_report(y_true, y_prob, nombre)


def predict_multimodal(model, loader, device="cpu"):
    """Predice con modelo multimodal (acepta img, seq)."""
    model = model.to(device)
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                x_img, x_seq, yb = batch
                x_img, x_seq = x_img.to(device), x_seq.to(device)
                probs.append(torch.sigmoid(model(x_img, x_seq)).cpu().numpy())
                trues.append(yb.cpu().numpy())
    return np.concatenate(probs).flatten(), np.concatenate(trues).flatten()
def train_multimodal(model, train_loader, val_loader, criterion, optimizer,
                     max_epochs, patience, device="cpu", verbose=True,
                     save_path: Optional[str] = None) -> Dict:
    """Entrena el modelo multimodal (CNN + RNN + Fusion) con DataLoader que entrega (img, seq, y)."""
    model = model.to(device)
    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    stop_epoch = None
    train_losses = []
    val_losses = []

    for epoch in range(max_epochs):
        model.train()
        tl = 0.0
        for batch in train_loader:
            if len(batch) == 3:
                x_img, x_seq, yb = batch
                x_img, x_seq, yb = x_img.to(device), x_seq.to(device), yb.to(device)
            else:
                continue
            optimizer.zero_grad()
            loss = criterion(model(x_img, x_seq), yb)
            loss.backward()
            optimizer.step()
            tl += loss.item()
        train_losses.append(tl / max(len(train_loader), 1))

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    x_img, x_seq, yb = batch
                    x_img, x_seq, yb = x_img.to(device), x_seq.to(device), yb.to(device)
                    vl += criterion(model(x_img, x_seq), yb).item()
        val_losses.append(vl / max(len(val_loader), 1))

        if val_losses[-1] < best_loss:
            best_loss = val_losses[-1]
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch + 1) % 5 == 0:
            print(f"  Epoca {epoch+1:03d}/{max_epochs} | Train {train_losses[-1]:.4f} | Val {val_losses[-1]:.4f} | Mejor {best_loss:.4f}")

        if epochs_no_improve >= patience:
            stop_epoch = epoch + 1
            if verbose:
                print(f"  Early stopping epoca {stop_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path and best_state is not None:
        torch.save({"model_state_dict": best_state}, save_path)
        if verbose:
            print(f"  Pesos multimodal guardados: {save_path}")

    return {"model": model, "train_losses": train_losses, "val_losses": val_losses,
            "best_val_loss": best_loss, "stop_epoch": stop_epoch}
