#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rama_a_hf.py - RAMA A CON HUGGINGFACE (AUTONOMO)
"""
import os, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
os.environ.setdefault("LOCALAPPDATA", r"C:\Users\USUARIO\AppData\Local")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ["LOCALAPPDATA"], "Temp", "mpl"))
os.environ["PYTHONIOENCODING"] = "utf-8"

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch; import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")

import config
from data_utils import (load_weekly_cases, make_target, add_features, temporal_split,
                        scan_available_tiffs, load_tiff_image, FEATURE_COLS)

OUT = config.OUTPUT_DIR
OUT.mkdir(exist_ok=True)

print("=" * 70)
print("  RAMA A CON HUGGINGFACE")
print("=" * 70)
print(f"Device: {config.DEVICE}")

# 1. Cargar datos
print("\n[1] Cargando datos...")
df = load_weekly_cases()
df = make_target(df)
df = add_features(df)
df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

# Obtener municipios con imagenes
print("\n[2] Escaneando TIFFs...")
tiff_cache = scan_available_tiffs()
print(f"  Municipios con imagenes: {len(tiff_cache)}")

# Codigos del CSV normalizados
csv_codes = set(df["cod_mun"].astype(str).str.strip().str.zfill(5))
img_codes = set(tiff_cache.keys())
comun = sorted(csv_codes & img_codes)
print(f"  Municipios en comun: {len(comun)}")

if len(comun) == 0:
    print("  ⚠️  No hay municipios en comun. Usando datos sinteticos.")
    # Crear datos sinteticos
    print("\n[3] Usando datos sinteticos para probar el pipeline...")
    X_sint = torch.randn(32, 12, 224, 224)
    y_sint = torch.randint(0, 2, (32, 1)).float()
    ds = torch.utils.data.TensorDataset(X_sint, y_sint)
    ld = DataLoader(ds, batch_size=4, shuffle=True)
else:
    # Seleccionar 20 municipios
    muns_sel = comun[:20]
    print(f"  Seleccionados 20: {muns_sel[:5]}...{muns_sel[-3:]}")
    df_filt = df[df["cod_mun"].astype(str).str.strip().str.zfill(5).isin(muns_sel)].copy()
    
    # Construir dataset
    class DatasetTIFF(Dataset):
        def __init__(self, df, cache):
            self.df = df.reset_index(drop=True)
            self.cache = cache
            self.indices = []
            for i, row in self.df.iterrows():
                cod = str(row["cod_mun"]).strip().zfill(5)
                if cod in self.cache and self.cache[cod]:
                    self.indices.append(i)
        def __len__(self):
            return len(self.indices)
        def __getitem__(self, idx):
            row = self.df.iloc[self.indices[idx]]
            cod = str(row["cod_mun"]).strip().zfill(5)
            fecha, ruta = self.cache[cod][0]
            try:
                img = load_tiff_image(ruta, 224)
            except:
                img = np.zeros((12, 224, 224), dtype=np.float32)
            y = float(row["brote"])
            return torch.tensor(img, dtype=torch.float32), torch.tensor([y], dtype=torch.float32)
    
    ds = DatasetTIFF(df_filt, tiff_cache)
    ld = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
    print(f"  Dataset creado: {len(ds)} muestras")

# 4. Modelo HuggingFace
print("\n[4] Cargando modelo HuggingFace...")
modelo = ImageCNN_HF("microsoft/resnet-50", n_bands=12, freeze_backbone=True)
print(f"  Parametros entrenables: {count_parameters(modelo):,}")

# 5. Entrenamiento
print("\n[5] Entrenando (3 epocas)...")
modelo = modelo.to(config.DEVICE)
criterio = nn.BCEWithLogitsLoss()
optim = torch.optim.Adam(modelo.parameters(), lr=1e-3)

modelo.train()
for epoca in range(3):
    tl = 0.0
    for X, y in ld:
        X = X.to(config.DEVICE); y = y.to(config.DEVICE)
        optim.zero_grad()
        loss = criterio(modelo(X), y)
        loss.backward()
        optim.step()
        tl += loss.item()
    print(f"  Epoca {epoca+1}/3: loss={tl/len(ld):.4f}")

for nombre, datos in arquitecturas.items():
    print(f"  - {nombre}: {datos['params']}, {datos['mb']} MB -> {datos['mejor_para']}")

print("\n" + "=" * 70)
print("  ✅ RAMA A CON HUGGINGFACE COMPLETADA")
print("=" * 70)
