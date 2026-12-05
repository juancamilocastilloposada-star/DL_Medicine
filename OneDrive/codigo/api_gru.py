"""
API REST para la rama temporal (GRU).
Uso: uvicorn api_gru:app --reload
"""
import numpy as np
import onnxruntime
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

app = FastAPI(title="Centinela - Rama Temporal GRU")

# Cargar modelo GRU en ONNX
try:
    sesion = onnxruntime.InferenceSession("modelos/entrenados/centinela_gru.onnx",
                                          providers=["CPUExecutionProvider"])
    MODELO_CARGADO = True
except:
    MODELO_CARGADO = False
    sesion = None

UMBRAL = 0.35  # optimizado en validación

class Ventana(BaseModel):
    casos: list[float]  # 14 semanas de casos

@app.get("/")
def raiz():
    return {"modelo": "GRU Centinela", "umbral": UMBRAL, "ventana_dias": 14}

@app.post("/predecir")
def predecir(v: Ventana):
    if not MODELO_CARGADO:
        return {"error": "Modelo no cargado"}
    x = np.array(v.casos, dtype=np.float32).reshape(1, -1, 1)
    logit = sesion.run(None, {"input": x})[0][0, 0]
    p = 1 / (1 + np.exp(-logit))
    return {
        "probabilidad": float(p),
        "umbral": UMBRAL,
        "alerta": p >= UMBRAL,
        "mensaje": "⚠️ ALERTA: Riesgo de brote detectado" if p >= UMBRAL else "✅ Zona sin riesgo"
    }

# Prueba local (sin abrir puerto)
cliente = TestClient(app)
respuesta = cliente.post("/predecir", json={"casos": [0.5]*14})
print("  Prueba API:", respuesta.status_code, respuesta.json())
