"""
config.py - Configuracion centralizada del Proyecto Centinela (Fase 2)
Una sola fuente de verdad para rutas, datos e hiperparametros.
Incluye rutas para imagenes satelitales (Rama A - CNN).
"""
from pathlib import Path

# --- Rutas base ---
BASE_DIR = Path(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
MEDICINE_DIR = Path(r"C:\Users\USUARIO\Desktop\Mis Documentos\Estudios\Santoto\Segundo_Semestre\DL_DeepLearning\Seccion_1\Medicine")
METADATA_PATH = MEDICINE_DIR / "metadata.csv"
DATASET_DIR = MEDICINE_DIR / "a-multi-modal-satellite-imagery-dataset-for-public-health-analysis-in-colombia-1.0.0"
IMGS_V1_DIR = DATASET_DIR / "81_municipalities_v1.0" / "81_municipalities_v1.0"
IMGS_V2_DIR = DATASET_DIR / "81_municipalities_v2.0" / "81_municipalities_v2.0"
IMGS_10_DIR = DATASET_DIR / "10_municipalities"

# --- Salida ---
OUTPUT_DIR = BASE_DIR / "resultados"
MODELS_DIR = BASE_DIR / "modelos" / "entrenados"
# MODELS_DIR ahora se define como "modelos/entrenados" - ver línea anterior

# --- Datos ---
YEARS = (2016, 2017, 2018)
TARGET_QUANTILE = 0.80
LAGS = (1, 2, 3, 4, 6, 8)
ROLLING_WINDOW = 4
LOOKBACK = 14

# --- Imagenes satelitales ---
IMG_SIZE = 224           # Tamanio para ResNet50 (224x224)
IMG_BANDS = 12           # Bandas espectrales de Sentinel-2
IMG_MEAN = 44.52         # Media aproximada (calculada del TIFF de ejemplo)
IMG_STD = 15.0           # Desviacion estandar aproximada
N_MUNICIPIOS_81 = 81     # Total en v2.0

# --- Entrenamiento ---
SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 1000
PATIENCE = 100
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
POS_WEIGHT = (1 - 0.168) / 0.168
THRESHOLD = 0.5

def get_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except:
        return "cpu"

DEVICE = get_device()
