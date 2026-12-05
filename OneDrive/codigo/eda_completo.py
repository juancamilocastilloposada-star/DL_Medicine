#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eda_completo.py - ANALISIS EXPLORATORIO DE DATOS COMPLETO
Genera 10+ graficos sobre los datos de dengue.

Uso: python eda_completo.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("LOCALAPPDATA",r"C:\Users\USUARIO\AppData\Local")
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ["LOCALAPPDATA"],"Temp","mpl"))
os.environ["PYTHONIOENCODING"]="utf-8"
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")

import config, data_utils
from data_utils import FEATURE_COLS, load_weekly_cases, make_target, add_features

OUT = Path("resultados")
OUT.mkdir(exist_ok=True)

print("="*65)
print("  EDA COMPLETO - PROYECTO CENTINELA FASE 2")
print("="*65)

# Cargar datos
df = load_weekly_cases()
df = make_target(df)
df = add_features(df)
df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

print(f"\nRegistros totales: {len(df):,}")
print(f"Municipios: {df['cod_mun'].nunique():,}")
print(f"Anios: {sorted(df['ano'].unique())}")
print(f"Semanas: {df['semana'].min()} a {df['semana'].max()}")
print(f"Rango casos: {df['casos'].min():.0f} a {df['casos'].max():.0f}")
print(f"Media casos: {df['casos'].mean():.1f}")
print(f"Mediana casos: {df['casos'].median():.1f}\n")

# 1. DISTRIBUCION DE CASOS
print("[1/10] Distribucion de casos ...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].hist(df["casos"], bins=50, color="steelblue", edgecolor="black")
axes[0].set_xlabel("Casos por semana"); axes[0].set_ylabel("Frecuencia")
axes[0].set_title("Distribucion de casos semanales")
axes[0].axvline(df["casos"].mean(), color="r", ls="--", label=f"Media={df['casos'].mean():.1f}")
axes[0].legend()

df.boxplot(column="casos", by="ano", ax=axes[1])
axes[1].set_title("Casos por ano"); axes[1].set_xlabel("Ano")

top_muns = df.groupby("cod_mun")["casos"].sum().sort_values(ascending=False).head(15)
axes[2].barh(range(len(top_muns)), top_muns.values, color="coral")
axes[2].set_yticks(range(len(top_muns))); axes[2].set_yticklabels(top_muns.index, fontsize=7)
axes[2].set_xlabel("Total casos"); axes[2].set_title("Top 15 municipios mas afectados")
plt.suptitle(""); plt.tight_layout()
plt.savefig(OUT/"eda_distribucion_casos.png", dpi=120); plt.close()
print("  OK")

# 2. SERIES TEMPORALES
print("[2/10] Serie temporal de casos ...")
plt.figure(figsize=(16, 5))
for mun in df["cod_mun"].unique()[:5]:
    m_df = df[df["cod_mun"] == mun].sort_values(["ano", "semana"])
    # Crear indice temporal
    m_df = m_df.copy()
    m_df["tiempo"] = m_df["ano"] + m_df["semana"] / 52
    plt.plot(m_df["tiempo"], m_df["casos"], label=f"Mun {mun}", alpha=0.8)
plt.xlabel("Tiempo (anos)"); plt.ylabel("Casos semanales")
plt.title("Evolucion temporal de casos (5 municipios)")
plt.legend(fontsize=8); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT/"eda_serie_temporal.png", dpi=120); plt.close()
print("  OK")

# 3. BALANCE DE CLASES
print("[3/10] Balance de clases ...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
prop_brote = df["brote"].mean()
axes[0].pie([1-prop_brote, prop_brote], labels=["No Brote", "Brote"],
            autopct="%1.1f%%", colors=["#3498db", "#e74c3c"], startangle=90)
axes[0].set_title(f"Balance: {prop_brote*100:.1f}% brotes")

sns.countplot(x="ano", hue="brote", data=df, ax=axes[1])
axes[1].set_title("Brotes por ano"); axes[1].legend(["No Brote", "Brote"])
plt.tight_layout(); plt.savefig(OUT/"eda_balance_clases.png", dpi=120); plt.close()
print(f"  Proporcion brotes: {prop_brote:.3f} ({prop_brote*100:.1f}%)")
print(f"  Linea base (siempre No Brote): Accuracy = {max(prop_brote, 1-prop_brote):.4f}")
print("  OK")

# 4. ESTACIONALIDAD
print("[4/10] Estacionalidad ...")
plt.figure(figsize=(14, 5))
semana_avg = df.groupby("semana")["casos"].agg(["mean", "std"]).reset_index()
plt.plot(semana_avg["semana"], semana_avg["mean"], "b-", lw=2, label="Media")
plt.fill_between(semana_avg["semana"], 
                 semana_avg["mean"] - semana_avg["std"],
                 semana_avg["mean"] + semana_avg["std"], alpha=0.2, label="+/- 1 std")
plt.xlabel("Semana epidemiologica"); plt.ylabel("Casos promedio")
plt.title("Estacionalidad del dengue en Colombia")
plt.legend(); plt.grid(alpha=0.3); plt.xticks(range(1, 53, 4))
plt.tight_layout(); plt.savefig(OUT/"eda_estacionalidad.png", dpi=120); plt.close()
print("  OK")

# 5. CORRELACIONES
print("[5/10] Matriz de correlacion ...")
plt.figure(figsize=(16, 14))
corr_cols = FEATURE_COLS + ["brote"]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0,
            annot=True, fmt=".2f", linewidths=0.5, square=True,
            cbar_kws={"shrink": 0.8})
plt.title("Matriz de correlacion - Features y Target", fontsize=14, fontweight="bold")
plt.xticks(rotation=90, fontsize=8); plt.yticks(fontsize=8)
plt.tight_layout(); plt.savefig(OUT/"eda_correlaciones.png", dpi=120); plt.close()
print("  OK")

# 6. IMPORTANCIA UNIVARIADA (AUC por feature)
print("[6/10] AUC univariado por feature ...")
from sklearn.metrics import roc_auc_score
aucs = []
for col in FEATURE_COLS:
    mask = df[col].notna()
    if mask.sum() > 10:
        try:
            aucs.append((col, roc_auc_score(df.loc[mask, "brote"], df.loc[mask, col])))
        except:
            aucs.append((col, 0.5))
aucs.sort(key=lambda x: -x[1])

plt.figure(figsize=(10, 6))
plt.barh([a[0] for a in aucs], [a[1] for a in aucs], color="steelblue")
plt.axvline(0.5, color="r", ls="--", label="Alea torio (0.5)")
plt.xlabel("AUC univariado"); plt.title("Poder predictivo individual de cada feature")
plt.legend(); plt.grid(axis="x", alpha=0.3); plt.tight_layout()
plt.savefig(OUT/"eda_auc_univariado.png", dpi=120); plt.close()
print("  Top 5:")
for col, a in aucs[:5]:
    print(f"    {col}: AUC={a:.4f}")
print("  OK")

# 7. MAPA DE CALOR DE CASOS (semana vs ano)
print("[7/10] Mapa de calor: casos por ano-semana ...")
heatmap_data = df.groupby(["ano", "semana"])["casos"].mean().unstack(0)
plt.figure(figsize=(14, 8))
sns.heatmap(heatmap_data.T, cmap="YlOrRd", cbar_kws={"label": "Casos promedio"})
plt.xlabel("Semana"); plt.ylabel("Ano")
plt.title("Mapa de calor: intensidad de casos por ano y semana")
plt.tight_layout(); plt.savefig(OUT/"eda_mapa_calor.png", dpi=120); plt.close()
print("  OK")

# 8. DETECCION DE VALORES ATIPICOS (IQR)
print("[8/10] Deteccion de valores atipicos (IQR) ...")
Q1 = df["casos"].quantile(0.25)
Q3 = df["casos"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = df[(df["casos"] < lower) | (df["casos"] > upper)]
print(f"  Limite inferior: {lower:.1f}, Superior: {upper:.1f}")
print(f"  Valores atipicos: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")

plt.figure(figsize=(12, 5))
sns.boxplot(x="ano", y="casos", data=df)
plt.axhline(upper, color="r", ls="--", label=f"Limite superior ({upper:.0f})")
plt.title("Detec cion de valores atipicos por ano"); plt.legend()
plt.tight_layout(); plt.savefig(OUT/"eda_atipicos.png", dpi=120); plt.close()
print("  OK")

# 9. TOP MUNICIPIOS CON B ROTES
print("[9/10] Top municipios con brotes ...")
mun_brote = df.groupby("cod_mun")["brote"].mean().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
plt.bar(range(20), mun_brote.head(20).values, color="coral", edgecolor="darkred")
plt.xticks(range(20), mun_brote.head(20).index, rotation=90, fontsize=8)
plt.ylabel("Proporcion de semanas con brote")
plt.title("Top 20 municipios con mayor proporcion de brotes")
plt.axhline(df["brote"].mean(), color="r", ls="--", label=f"Media global: {df['brote'].mean():.3f}")
plt.legend(); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(OUT/"eda_top_municipios.png", dpi=120); plt.close()
print("  OK")

# 10. RESUMEN ESTADISTICAS
print("[10/10] Tabla resumen ...")
summary = pd.DataFrame({
    "Estadistica": ["Media", "Mediana", "Std", "Min", "Max", "Q1", "Q3", "Brotes %"],
    "Casos": [df["casos"].mean(), df["casos"].median(), df["casos"].std(),
              df["casos"].min(), df["casos"].max(), Q1, Q3, df["brote"].mean() * 100]
})
print(summary.to_string(index=False))
summary.to_csv(OUT/"eda_resumen.csv", index=False)

print(f"\n{'='*65}")
print(f"  EDA COMPLETO - 10 graficos guardados en {OUT}")
print(f"  Archivos generados:")
for f in sorted(OUT.glob("eda_*.png")):
    print(f"    {f.name}")
print("="*65)
