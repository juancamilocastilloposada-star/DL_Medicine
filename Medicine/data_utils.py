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
    df = df.copy()
    df["umbral"] = df.groupby("cod_mun")["casos"].transform(
        lambda x: x.quantile(config.TARGET_QUANTILE))
    df["brote"] = (df["casos"] > df["umbral"]).astype(int)
    return df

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
    
    Args:
        tiff_path: Ruta al archivo TIFF
        target_size: Tamanio de salida (default 224 para ResNet50)
    
    Retorna:
        np.ndarray (12, target_size, target_size) normalizado
    """
    import rasterio
    from skimage.transform import resize as sk_resize
    
    with rasterio.open(tiff_path) as src:
        # Leer todas las bandas
        data = src.read()  # (12, H, W)
    
    # Redimensionar a target_size si es necesario
    if data.shape[1] != target_size or data.shape[2] != target_size:
        data_resized = np.zeros((data.shape[0], target_size, target_size), dtype=np.float32)
        for b in range(data.shape[0]):
            data_resized[b] = sk_resize(data[b], (target_size, target_size), 
                                        preserve_range=True, anti_aliasing=True)
        data = data_resized
    
    # Normalizar a [0, 1] para ResNet50
    data = data.astype(np.float32) / 255.0
    
    return data

def match_images_to_metadata(df: pd.DataFrame, tiff_cache: dict) -> pd.DataFrame:
    """Empareja las imagenes TIFF disponibles con los registros de metadata.
    Para cada (cod_mun, ano, semana), busca la imagen mas cercana en el tiempo.
    """
    from datetime import datetime, timedelta
    
    def semana_a_fecha(ano, semana):
        inicio = datetime(ano, 1, 1)
        return (inicio + timedelta(weeks=semana-1)).strftime("%Y-%m-%d")
    
    df = df.copy()
    df["tiene_imagen"] = False
    df["ruta_imagen"] = ""
    from datetime import datetime
    
    for idx, row in df.iterrows():
        cod = str(row["cod_mun"])
        cod_norm = _normalizar_codigo(cod)
        if cod_norm in tiff_cache:
            fecha_aprox = semana_a_fecha(int(row["ano"]), int(row["semana"]))
            mejores = sorted(tiff_cache[cod_norm], key=lambda x: abs(datetime.strptime(x[0], '%Y-%m-%d') - datetime.strptime(fecha_aprox, '%Y-%m-%d')))
            if mejores:
                df.at[idx, "tiene_imagen"] = True
                df.at[idx, "ruta_imagen"] = mejores[0][1]
    return df

def get_municipios_con_imagenes() -> List[str]:
    """Retorna lista de codigos municipales con imagenes disponibles."""
    cache = scan_available_tiffs()
    return list(cache.keys())

def get_municipios_con_imagenes_normalized() -> List[str]:
    """Retorna codigos normalizados (5 digitos)."""
    return [_normalizar_codigo(m) for m in get_municipios_con_imagenes()]

def get_municipios_en_comun(df: pd.DataFrame) -> List[str]:
    """Retorna municipios que existen TANTO en metadata.csv como en imagenes.
    
    Los codigos del CSV pueden ser int64 (5001) mientras que los de imagenes
    son strings con zero-padding (05001). Normalizamos ambos.
    """
    muns_csv = set(str(c).strip().zfill(5) for c in df["cod_mun"].unique())
    muns_img = set(get_municipios_con_imagenes_normalized())
    comun = sorted(muns_csv & muns_img)
    return comun
