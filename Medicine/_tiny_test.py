import os, sys, warnings
os.environ.setdefault("LOCALAPPDATA",r"C:\Users\USUARIO\AppData\Local")
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ["LOCALAPPDATA"],"Temp","mpl"))
warnings.filterwarnings("ignore")
sys.path.insert(0,r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
import config, data_utils, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models import CentinelaMultimodal, count_parameters
from train_utils import train_multimodal

print("="*60)
print("PRUEBA ULTRA-RAPIDA MULTIMODAL")
print("="*60)

# 1. Cargar 1 TIFF
print("\n1. Cargando TIFF...")
tiff = r"C:\Users\USUARIO\Desktop\Mis Documentos\Estudios\Santoto\Segundo_Semestre\DL_DeepLearning\Seccion_1\Medicine\a-multi-modal-satellite-imagery-dataset-for-public-health-analysis-in-colombia-1.0.0\81_municipalities_v2.0\81_municipalities_v2.0\13244\13244_2016-01-17.tiff"
img = data_utils.load_tiff_image(tiff, 224)
print(f"  Shape: {img.shape} OK")

# 2. Crear modelo
print("\n2. Creando CentinelaMultimodal...")
model = CentinelaMultimodal(n_bands=12, rnn_type="LSTM", rnn_hidden=64, fusion_hidden=(128,64), dropout=0.3, freeze_cnn=True)
print(f"  Parametros: {count_parameters(model):,} OK")

# 3. Dataset con 4 muestras sinteticas
print("\n3. Creando datos sinteticos...")
X_img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).repeat(4,1,1,1)
X_seq = torch.randn(4, 14, 1)
y = torch.tensor([[1.],[0.],[1.],[0.]])
ds = torch.utils.data.TensorDataset(X_img, X_seq, y)
ld = DataLoader(ds, batch_size=2, shuffle=True)

# 4. Entrenar 1 epoca
print("\n4. Entrenando 1 epoca...")
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([config.POS_WEIGHT]))
opt = torch.optim.Adam([
    {"params": model.cnn.backbone.fc.parameters(), "lr": config.LR},
    {"params": model.rnn.parameters(), "lr": config.LR},
    {"params": model.fusion.parameters(), "lr": config.LR},
])
model.train()
for x_img, x_seq, yb in ld:
    opt.zero_grad()
    loss = crit(model(x_img, x_seq), yb)
    loss.backward()
    opt.step()
    print(f"  Loss: {loss.item():.4f}")

# 5. Ablacion basica
print("\n5. Ablacion (evaluacion)...")
model.eval()
with torch.no_grad():
    zi = model.cnn.get_embedding(X_img)
    zs = model.rnn.get_embedding(X_seq)
    out_f = torch.sigmoid(model.fusion(zi, zs))
    out_i = torch.sigmoid(model.cnn(X_img))
    out_s = torch.sigmoid(model.rnn(X_seq))
    
print(f"  Fusion: {out_f.flatten().tolist()}")
print(f"  Solo-Img: {out_i.flatten().tolist()}")
print(f"  Solo-Seq: {out_s.flatten().tolist()}")

print("\n" + "="*60)
print("  TODO FUNCIONA - MULTIMODAL LISTO")
print("  Para ejecucion completa en tu PC:")
print("  python pipeline_completo.py")
print("="*60)
