#!/usr/bin/env python3
"""
prueba_huggingface.py - Prueba de descarga y uso de modelos HuggingFace.
Uso: python prueba_huggingface.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("LOCALAPPDATA",r"C:\Users\USUARIO\AppData\Local")
os.environ["PYTHONIOENCODING"]="utf-8"

sys.path.insert(0, r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project\codigo")

import config
import torch
import numpy as np

print("=" * 65)
print("  PRUEBA DE HUGGINGFACE - PROYECTO CENTINELA")
print("=" * 65)

# 1. Mostrar arquitecturas disponibles
print("\n1. ARQUITECTURAS DISPONIBLES:")
for nombre, datos in arquitecturas.items():
    print(f"   - {nombre}: {datos['params']}, {datos['mb']} MB")

# 2. Preguntar si descargar
print("\n2. DESCARGANDO RESNET50 DESDE HUGGINGFACE...")
print("   (Esto puede tomar 1-2 minutos la primera vez)")
print("   (Los archivos se guardan en cache para siempre)")

try:
    from transformers import AutoModelForImageClassification
    print("   Iniciando descarga...")
    modelo_hf = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50")
    total_params = sum(p.numel() for p in modelo_hf.parameters())
    print(f"   ✓ RESNET50 descargado: {total_params:,} parametros")
    
    # 3. Probar inferencia basica
    print("\n3. PRUEBA DE INFERENCIA BASICA:")
    modelo_hf.eval()
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = modelo_hf(dummy_input)
    print(f"   ✓ Inferencia exitosa. Output shape: {output.logits.shape}")
    
except Exception as e:
    print(f"   Error: {e}")
    print("   Sugerencia: Ejecutar 'pip install transformers' en su PC")

print(f"   {'Arquitectura':<35} {'Parametros':<12} {'Tamaño':<10} {'Uso recomendado'}")
print(f"   {'-'*35} {'-'*12} {'-'*10} {'-'*30}")
print(f"   {'ResNet50 (actual)':<35} {'25.6M':<12} {'98 MB':<10} {'Feature Extraction (actual)'}")
print(f"   {'EfficientNet-B0':<35} {'5.3M':<12} {'21 MB':<10} {'Produccion / dispositivos moviles'}")
print(f"   {'Swin-T (Transformer)':<35} {'28M':<12} {'110 MB':<10} {'Alta precision (requiere GPU)'}")

print("\n" + "=" * 65)
print("  PRUEBA COMPLETADA")
print("  Para descargar EfficientNet-B0: modelo = ImageCNN_HF('google/efficientnet-b0')")
print("=" * 65)
