"""
data_utils.py - Carga de datos: metadata.csv + imagenes TIFF (Rama A + Rama B)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from pathlib import Path

import config

FEATURE_COLS = [f"lag{i}" for i in config.LAGS] + [
    "roll_mean", "roll_std", "diff1", "sin_semana", "cos_semana"
]

# Cache de archivos TIFF disponibles
_TIFF_CACHE = {}

def load_weekly_cases(path=None) -> pd.DataFrame:
    """Carga metadata.csv a formato largo (cod_mun, ano, semana, casos)."""
    path = path or config.METADATA_PATH
    df = pd.read_csv(path)
    code_col = "Municipality code" if "Municipality code" in df.columns else "cod_mun_o"
    week_cols = [c for c in df.columns if "/w" in c]
    long = df.melt(id_vars=[code_col], value_vars=week_cols,
                   var_name="ano_semana", value_name="casos")
    long["ano"] = long["ano_semana"].str.split("/").str[0].astype(int)
    long["semana"] = long["ano_semana"].str.split("/").str[1].str.replace("w","").astype(int)
    long["casos"] = pd.to_numeric(long["casos"], errors="coerce").fillna(0).astype(float)
    long = long.rename(columns={code_col: "cod_mun"})
    long = long[long["ano"].isin(config.YEARS)]
    long = long.sort_values(["cod_mun","ano","semana"]).reset_index(drop=True)
    return long[["cod_mun","ano","semana","casos"]]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rezagos, medias moviles y estacionalidad."""
    df = df.copy()
    for lag in config.LAGS:
        df[f"lag{lag}"] = df.groupby("cod_mun")["casos"].shift(lag)
    df["roll_mean"] = df.groupby("cod_mun")["casos"].transform(
        lambda x: x.shift(1).rolling(config.ROLLING_WINDOW).mean())
    df["roll_std"] = df.groupby("cod_mun")["casos"].transform(
        lambda x: x.shift(1).rolling(config.ROLLING_WINDOW).std())
    df["diff1"] = df["lag1"] - df["lag2"]
    df["sin_semana"] = np.sin(2 * np.pi * df["semana"] / 52)
    df["cos_semana"] = np.cos(2 * np.pi * df["semana"] / 52)
    return df

def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Crea target 'brote' usando el percentil 80% historico.
    
    NOTA: Esta funcion calcula el percentil sobre LOS DATOS PASADOS.
    Para evitar data leakage, el percentil debe calcularse SOLO sobre
    el conjunto de entrenamiento y luego aplicarse a validacion y prueba.
    
    Ver: make_target_splits() para la version correcta sin leakage.
    """
    df = df.copy()
    df["umbral"] = df.groupby("cod_mun")["casos"].transform(
        lambda x: x.quantile(config.TARGET_QUANTILE))
    df["brote"] = (df["casos"] > df["umbral"]).astype(int)
    return df


def make_target_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple:
    """Crea target 'brote' SIN data leakage.
    
    El percentil 80% se calcula SOLO con los datos de entrenamiento
    y luego se aplica a validacion y prueba.
    
    Args:
        train_df, val_df, test_df: DataFrames con columna 'casos'
    
    Retorna:
        (train_df, val_df, test_df) con columna 'brote' anadida
    """
    # Calcular percentil SOLO en entrenamiento
    umbrales = train_df.groupby("cod_mun")["casos"].transform(
        lambda x: x.quantile(config.TARGET_QUANTILE))
    train_df = train_df.copy()
    train_df["umbral"] = umbrales
    train_df["brote"] = (train_df["casos"] > train_df["umbral"]).astype(int)
    
    # Aplicar el mismo umbral a validacion y prueba
    for df in [val_df, test_df]:
        df = df.copy()
        if "cod_mun" in df.columns:
            df["umbral"] = df["cod_mun"].map(
                train_df.groupby("cod_mun")["casos"].quantile(config.TARGET_QUANTILE))
            df["umbral"] = df["umbral"].fillna(df["casos"].quantile(config.TARGET_QUANTILE))
            df["brote"] = (df["casos"] > df["umbral"]).astype(int)
    
    return train_df, val_df, test_df

def temporal_split(df: pd.DataFrame) -> Tuple:
    train = df["ano"] <= 2017
    val = (df["ano"] == 2018) & (df["semana"] <= 26)
    test = (df["ano"] == 2018) & (df["semana"] > 26)
    return df[train], df[val], df[test]

def build_sequences(df: pd.DataFrame, lookback=None):
    lookback = lookback or config.LOOKBACK
    X, y = [], []
    for _, g in df.groupby("cod_mun"):
        g = g.sort_values(["ano","semana"])
        vals = g["casos"].values.astype(np.float32)
        b = g["brote"].values.astype(np.float32)
        for i in range(lookback, len(vals)):
            X.append(vals[i-lookback:i])
            y.append(b[i])
    if not X:
        return np.zeros((0,lookback,1), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.array(X, dtype=np.float32)[:, :, None], np.array(y, dtype=np.float32)


# =========================================================================
# FUNCIONES PARA CARGA DE IMAGENES SATELITALES (Rama A)
# =========================================================================


def _normalizar_codigo(cod) -> str:
    """Normaliza codigo municipal a string de 5 digitos con zero-padding.
    
    El CSV usa codigos DANE como int64 (05001 -> 5001).
    Las imagenes usan codigos DANE directos (05001, 13244, etc.)
    Esta funcion normaliza ambos a string de 5 digitos.
    """
    return str(cod).strip().zfill(5)

def scan_available_tiffs() -> dict:
    """Escanea el directorio de imagenes y crea un indice de TIFFs disponibles.
    
    Retorna:
        dict: { cod_mun: [(fecha, ruta_completa), ...] }
    """
    cache = {}
    for img_dir in [config.IMGS_V2_DIR]:
        if not img_dir.exists():
            continue
        for mun_dir in img_dir.iterdir():
            if not mun_dir.is_dir():
                continue
            cod_mun_raw = mun_dir.name
            cod_mun = _normalizar_codigo(cod_mun_raw)
            tiffs = []
            for tf in sorted(mun_dir.glob("*.tiff")):
                # Extraer fecha del nombre: CODIGO_YYYY-MM-DD.tiff
                parts = tf.stem.split("_")
                if len(parts) >= 2:
                    fecha = parts[-1]  # YYYY-MM-DD
                    tiffs.append((fecha, str(tf)))
            if tiffs:
                cache[cod_mun] = tiffs
    return cache

def load_tiff_image(tiff_path: str, target_size=224) -> np.ndarray:
    """Carga un TIFF y lo redimensiona a target_size x target_size.
    
    IMPORTANTE: Los TIFFs de Sentinel-2 vienen en uint8 (0-255).
    Se normalizan a [0,1] dividiendo por 255.0 para ResNet50.
    """
    import rasterio
    from skimage.transform import resize as sk_resize
    
    with rasterio.open(tiff_path) as src:
        data = src.read()  # (12, H, W) - uint8
    
    # Redimensionar si es necesario
    if data.shape[1] != target_size or data.shape[2] != target_size:
        data_resized = np.zeros((data.shape[0], target_size, target_size), dtype=np.float32)
        for b in range(data.shape[0]):
            data_resized[b] = sk_resize(data[b], (target_size, target_size),
                                        preserve_range=True, anti_aliasing=True)
        data = data_resized
    
    # Normalizar a [0,1] para ResNet50
    # Primero asegurar que esté en 0-255 (uint8) antes de dividir
    data = data.astype(np.float32)
    if data.max() > 1.0:
        data = data / 255.0
    
    return data


def load_tiff_image_debug(tiff_path: str) -> dict:
    """Carga un TIFF y devuelve estadisticas para debug."""
    import rasterio
    with rasterio.open(tiff_path) as src:
        data = src.read()
    return {
        "shape": data.shape,
        "dtype": data.dtype,
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "std": float(data.std()),
    }
