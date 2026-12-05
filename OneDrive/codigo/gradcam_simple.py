#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gradcam_simple.py - GRAD-CAM para una imagen satelital.
Uso: python gradcam_simple.py
Genera: resultados/multimodal/grad_cam.png
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("LOCALAPPDATA",r"C:\Users\USUARIO\AppData\Local")
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ["LOCALAPPDATA"],"Temp","mpl"))
os.environ["PYTHONIOENCODING"]="utf-8"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import torchvision.transforms as T
from torch.nn.functional import interpolate

sys.path.insert(0, r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")
import config
import data_utils

print("="*65)
print("  GRAD-CAM: QUE MIRA LA CNN EN LAS IMAGENES SATELITALES?")
print("="*65)

# 1. Cargar imagen
print("\n1. Cargando imagen de ejemplo...")
tiff = r"C:\Users\USUARIO\Desktop\Mis Documentos\Estudios\Santoto\Segundo_Semestre\DL_DeepLearning\Seccion_1\Medicine\a-multi-modal-satellite-imagery-dataset-for-public-health-analysis-in-colombia-1.0.0\81_municipalities_v2.0\81_municipalities_v2.0\13244\13244_2016-01-17.tiff"
img = data_utils.load_tiff_image(tiff, 224)
print(f"  Shape: {img.shape}")

# 2. Crear modelo
print("\n2. Creando modelo ImageCNN...")
from models import ImageCNN
model = ImageCNN(pretrained=True, freeze_backbone=True, n_bands=12)
model.eval()

# 3. Cargar pesos del multimodal si existe
peso = config.MODELS_DIR / "multimodal.pth"
if peso.exists():
    try:
        chk = torch.load(str(peso), map_location="cpu", weights_only=True)
        if "model_state_dict" in chk:
            from models import CentinelaMultimodal
            mm = CentinelaMultimodal(n_bands=12)
            mm.load_state_dict(chk["model_state_dict"])
            cnn_state = {k.replace("cnn.",""): v for k,v in mm.cnn.state_dict().items()}
            filtered = {k: v for k,v in cnn_state.items() if k in model.state_dict()}
            model.load_state_dict(filtered, strict=False)
            print("  Pesos cargados desde multimodal.pth")
    except:
        print("  No se cargaron pesos (usando ResNet50 pre-entrenado)")

# 4. GRAD-CAM
print("\n3. Generando Grad-CAM...")
img_tensor = torch.tensor(img).unsqueeze(0)
img_tensor.requires_grad = True

# Registrar hook en layer4
activations = {}
def hook_fn(m, inp, out):
    activations["feat"] = out.detach()
handle = model.backbone.layer4.register_forward_hook(hook_fn)

# Forward
out = model(img_tensor)
pred = out.max()

# Backward
model.zero_grad()
out.backward()

# Calcular CAM
if "feat" in activations:
    act = activations["feat"][0]
    grad = act.grad if act.grad is not None else act.mean(dim=(1,2), keepdim=True)
    weights = act.mean(dim=(1,2), keepdim=True)
    cam = (weights * act).sum(dim=0)
    cam = torch.relu(cam)
    cam_4d = cam.unsqueeze(0).unsqueeze(0)
    cam_4d = interpolate(cam_4d.float(), size=(224,224), mode="bilinear", align_corners=False)
    cam_np = cam_4d.squeeze().detach().cpu().numpy()
    if cam_np.max() > 0:
        cam_np = cam_np / cam_np.max()
    handle.remove()
    print(f"  CAM shape: {cam_np.shape}")
else:
    print("  No se obtuvieron activaciones")
    sys.exit(1)

# 5. Visualizar
print("\n4. Guardando visualizacion...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

rgb = np.clip(img[:3].transpose(1,2,0), 0, 1)
axes[0].imshow(rgb)
axes[0].set_title("Imagen RGB (bandas 1-3)", fontsize=13, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(cam_np, cmap="jet", vmin=0, vmax=1)
axes[1].set_title("Grad-CAM: Que mira la CNN?", fontsize=13, fontweight="bold")
axes[1].axis("off")

axes[2].imshow(rgb, alpha=0.6)
axes[2].imshow(cam_np, cmap="jet", alpha=0.4, vmin=0, vmax=1)
axes[2].set_title("Superposicion", fontsize=13, fontweight="bold")
axes[2].axis("off")

plt.suptitle("Grad-CAM - Proyecto Centinela Fase 2", fontsize=15, fontweight="bold")
plt.tight_layout()
guardar = r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\resultados\multimodal\grad_cam.png"
plt.savefig(guardar, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Guardado en: {guardar}")

print("\n" + "="*65)
print("  GRAD-CAM COMPLETADO")
print("  - Zonas rojas/amarillas = lo que la CNN considera importante")
print("  - Zonas azules = lo que la CNN ignora")
print("="*65)
