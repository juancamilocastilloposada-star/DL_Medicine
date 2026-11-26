# PROYECTO CENTINELA - FASE 2
## Sistema de Alerta Temprana de Brotes de Dengue

### Arquitecturas: MLP, LSTM, GRU, RNN + Random Forest
### Datos: 1,121 municipios colombianos (metadata.csv) + 81 municipios con imagenes satelitales

---

## USO RAPIDO
'''bash
cd "C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project"

# Prueba rapida (~2 min, 40 municipios, 8 epocas)
python run.py --quick

# Completo (~40-75 min en CPU, 1121 municipios, 1000 epocas)
python run.py
'''

## MODULOS
| Archivo | Proposito |
|---------|-----------|
| config.py | Rutas, hiperparametros y configuracion |
| data_utils.py | Carga de datos, features temporales, TIFFs |
| models.py | MLP, ImageCNN, RecurrentModel, FusionHead, CentinelaMultimodal |
| train_utils.py | Entrenamiento con early stopping y guardado de pesos |
| evaluation.py | Metricas (AUC, F1, precision, recall) |
| run.py | Pipeline principal - un solo comando |

## RESULTADOS (prueba rapida, 40 municipios)
| Modelo | AUC | F1 |
|--------|-----|-----|
| MLP | 0.814 | 0.474 |
| LSTM | 0.849 | 0.571 |
| GRU | 0.848 | 0.571 |
| RNN | 0.861 | 0.523 |
| RF | 0.753 | 0.365 |

Los modelos recurrentes (LSTM, GRU, RNN) superan al MLP y Random Forest.
