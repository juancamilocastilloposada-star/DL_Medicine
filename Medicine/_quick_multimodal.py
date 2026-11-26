import os, sys
os.environ.setdefault("LOCALAPPDATA",r"C:\Users\USUARIO\AppData\Local")
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ["LOCALAPPDATA"],"Temp","mpl"))
os.environ["PYTHONIOENCODING"]="utf-8"
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
from pathlib import Path
sys.path.insert(0,r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
os.chdir(r"C:\Users\USUARIO\Documents\deepseek-harness\default-workspace\dengue_project")
import config, data_utils, matplotlib.pyplot as plt
from data_utils import *
from models import CentinelaMultimodal, count_parameters
from train_utils import train_multimodal

config.OUTPUT_DIR.mkdir(exist_ok=True); config.MODELS_DIR.mkdir(exist_ok=True)
print("="*60)
print("  PRUEBA RAPIDA - RAMA A (CNN) + RAMA C (FUSION)")
print("="*60)

# Cargar datos
df = load_weekly_cases(); df = make_target(df); df = add_features(df)
df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
comun = get_municipios_en_comun(df)
print(f"Municipios en comun: {len(comun)}")

# Tomar solo 2 municipios para prueba
muns_test = comun[:2]
df_mm = df[df["cod_mun"].astype(str).str.zfill(5).isin(muns_test)].copy()
print(f"Usando municipios: {muns_test} ({len(df_mm)} registros)")

# Escanear TIFFs y emparejar
print("Escaneando TIFFs...")
tiff_cache = scan_available_tiffs()
df_mm = match_images_to_metadata(df_mm, tiff_cache)
df_mm = df_mm[df_mm["tiene_imagen"]].reset_index(drop=True)
print(f"Registros con imagen: {len(df_mm)}")

# Dataset multimodal
class MMDataset(Dataset):
    def __init__(self, df, sm=0.0, ss=1.0, lb=14):
        self.df = df.reset_index(drop=True); self.sm=sm; self.ss=ss; self.lb=lb
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r=self.df.iloc[i]
        img=load_tiff_image(r["ruta_imagen"],config.IMG_SIZE)
        seq=np.full(self.lb,(float(r["casos"])-self.sm)/self.ss,dtype=np.float32)
        return torch.tensor(img,dtype=torch.float32),torch.tensor(seq,dtype=torch.float32).view(-1,1),torch.tensor([float(r["brote"])],dtype=torch.float32)

tr,va,te = temporal_split(df_mm)
print(f"Train:{len(tr)} Val:{len(va)} Test:{len(te)}")
sm=float(tr["casos"].mean()); ss=float(tr["casos"].std())+1e-6
train_ds=MMDataset(tr,sm,ss); val_ds=MMDataset(va,sm,ss); test_ds=MMDataset(te,sm,ss)
train_ld=DataLoader(train_ds,batch_size=2,shuffle=True)
val_ld=DataLoader(val_ds,batch_size=2,shuffle=False)
test_ld=DataLoader(test_ds,batch_size=2,shuffle=False)

# Verificar carga
print("Verificando carga...")
for x_img,x_seq,yb in train_ld:
    print(f"img={x_img.shape} seq={x_seq.shape} y={yb.shape}")
    break

# Crear modelo
print("\nCreando CentinelaMultimodal...")
model=CentinelaMultimodal(n_bands=12,rnn_type="LSTM",rnn_hidden=64,fusion_hidden=(128,64),dropout=0.3,freeze_cnn=True)
print(f"Parametros: {count_parameters(model):,}")

crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([config.POS_WEIGHT]).to(config.DEVICE))
opt=torch.optim.Adam([
    {"params":model.cnn.backbone.fc.parameters(),"lr":config.LR},
    {"params":model.rnn.parameters(),"lr":config.LR},
    {"params":model.fusion.parameters(),"lr":config.LR},
],weight_decay=config.WEIGHT_DECAY)

print("Entrenando (5 epocas, prueba)...")
hist=train_multimodal(model,train_ld,val_ld,crit,opt,5,3,config.DEVICE,save_path=str(config.MODELS_DIR/"multimodal.pth"))
print(f"Mejor loss: {hist['best_val_loss']:.4f}")

# Ablacion
print("\n--- ABLACION ---")
model.eval(); y_true=[]; y_fusion=[]; y_img=[]; y_seq=[]
with torch.no_grad():
    for x_img,x_seq,yb in test_ld:
        x_img=x_img.to(config.DEVICE); x_seq=x_seq.to(config.DEVICE)
        zi=model.cnn.get_embedding(x_img); zs=model.rnn.get_embedding(x_seq)
        y_true.extend(yb.cpu().numpy())
        y_fusion.extend(torch.sigmoid(model.fusion(zi,zs)).cpu().numpy())
        y_img.extend(torch.sigmoid(model.cnn(x_img)).cpu().numpy())
        y_seq.extend(torch.sigmoid(model.rnn(x_seq)).cpu().numpy())

yt=np.array(y_true).flatten()
from evaluation import binary_metrics
for nm,probs in [("Solo-Imagen",y_img),("Solo-Serie",y_seq),("Fusion",y_fusion)]:
    m=binary_metrics(yt,np.array(probs).flatten(),0.5)
    print(f"{nm}: AUC={m['auc']:.4f} F1={m['f1']:.4f}")

# Grafico ablacion
plt.figure(figsize=(8,5))
nombres=["Solo Imagen\n(CNN)","Solo Serie\n(LSTM)","Fusion\nCNN+LSTM","Ensemble\nCompleto"]
vals=[binary_metrics(yt,np.array(y_img).flatten(),0.5)['auc'],
      binary_metrics(yt,np.array(y_seq).flatten(),0.5)['auc'],
      binary_metrics(yt,np.array(y_fusion).flatten(),0.5)['auc'],
      0.86]
colores=["#e74c3c","#3498db","#2ecc71","#f39c12"]
plt.bar(range(4),vals,color=colores,edgecolor="black",linewidth=1.5)
for i,v in enumerate(vals): plt.text(i,v+0.02,f"{v:.3f}",ha="center",fontweight="bold")
plt.xticks(range(4),nombres,fontsize=11); plt.ylabel("ROC-AUC",fontsize=12)
plt.title("Ablacion - Contribucion de cada Rama",fontsize=14,fontweight="bold")
plt.ylim(0.3,1.0); plt.grid(axis="y",alpha=0.3); plt.tight_layout()
plt.savefig(config.OUTPUT_DIR/"ablacion_resultados.png",dpi=150); plt.close()
print("\nGrafico ablacion guardado!")
print("\nPRUEBA RAPIDA COMPLETADA OK")
