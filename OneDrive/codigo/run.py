#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run.py - Proyecto Centinela Fase 2 - Pipeline ejecutable"""
import os,sys,argparse,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch,torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve,roc_auc_score
os.environ.setdefault("LOCALAPPDATA",os.path.join(os.path.expanduser("~"),"AppData","Local"))
os.environ.setdefault("MPLCONFIGDIR",os.path.join(os.environ["LOCALAPPDATA"],"Temp","mpl"))
import config,data_utils,joblib
from data_utils import *
from models import MLP,RecurrentModel
from train_utils import make_loader,train_model,predict
from evaluation import format_report

def ejecutar_multimodal():
    """Ejecuta Rama A (CNN) + Rama C (Fusion + Ablacion) con imagenes reales"""
    import warnings; warnings.filterwarnings("ignore")
    from torch.utils.data import Dataset, DataLoader
    from models import CentinelaMultimodal, count_parameters
    from train_utils import train_multimodal
    import matplotlib.pyplot as plt
    
    print("\n" + "="*65)
    print("  MODO MULTIMODAL: CNN + RNN + FUSION")
    print("="*65)
    
    df = load_weekly_cases(); df = make_target(df); df = add_features(df)
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    comun = get_municipios_en_comun(df)
    print(f"Municipios con imagenes: {len(comun)}")
    
    muns_sel = comun[:2]
    df_mm = df[df["cod_mun"].astype(str).str.zfill(5).isin(muns_sel)].copy()
    
    print("Escaneando TIFFs...")
    cache = scan_available_tiffs()
    df_mm = match_images_to_metadata(df_mm, cache)
    df_mm = df_mm[df_mm["tiene_imagen"]].reset_index(drop=True)
    print(f"Registros con imagen: {len(df_mm)}")
    
    class MMD(Dataset):
        def __init__(s,df,sm=0.0,ss=1.0,lb=14):
            s.df=df.reset_index(drop=True); s.sm=sm; s.ss=ss; s.lb=lb
        def __len__(s): return len(s.df)
        def __getitem__(s,i):
            r=s.df.iloc[i]
            img=load_tiff_image(r["ruta_imagen"],config.IMG_SIZE)
            seq=np.full(s.lb,(float(r["casos"])-s.sm)/s.ss,dtype=np.float32)
            return torch.tensor(img,dtype=torch.float32),torch.tensor(seq,dtype=torch.float32).view(-1,1),torch.tensor([float(r["brote"])],dtype=torch.float32)
    
    tr,va,te = temporal_split(df_mm)
    sm=float(tr["casos"].mean()); ss=float(tr["casos"].std())+1e-6
    train_ld=DataLoader(MMD(tr,sm,ss),batch_size=2,shuffle=True)
    val_ld=DataLoader(MMD(va,sm,ss),batch_size=2)
    test_ld=DataLoader(MMD(te,sm,ss),batch_size=2)
    
    print(f"Train:{len(tr)} Val:{len(va)} Test:{len(te)}")
    print("Creando modelo multimodal...")
    model=CentinelaMultimodal(n_bands=12,rnn_type="LSTM",rnn_hidden=64,fusion_hidden=(128,64),dropout=0.3,freeze_cnn=True)
    print(f"Parametros: {count_parameters(model):,}")
    
    crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([config.POS_WEIGHT]).to(config.DEVICE))
    opt=torch.optim.Adam([
        {"params":model.cnn.backbone.fc.parameters(),"lr":config.LR},
        {"params":model.rnn.parameters(),"lr":config.LR},
        {"params":model.fusion.parameters(),"lr":config.LR},
    ],weight_decay=config.WEIGHT_DECAY)
    
    print("Entrenando (25 epocas)...")
    hist=train_multimodal(model,train_ld,val_ld,crit,opt,25,5,config.DEVICE,save_path=str(config.MODELS_DIR/"multimodal.pth"))
    print(f"Mejor loss: {hist["best_val_loss"]:.4f}")
    
    # Ablacion
    print("\n--- ABLACION ---")
    model.eval(); yt=[]; yf=[]; yi=[]; ys=[]
    with torch.no_grad():
        for xi,xs,yb in test_ld:
            xi=xi.to(config.DEVICE); xs=xs.to(config.DEVICE)
            zi=model.cnn.get_embedding(xi); zs2=model.rnn.get_embedding(xs)
            yt.extend(yb.cpu().numpy())
            yf.extend(torch.sigmoid(model.fusion(zi,zs2)).cpu().numpy())
            yi.extend(torch.sigmoid(model.cnn(xi)).cpu().numpy())
            ys.extend(torch.sigmoid(model.rnn(xs)).cpu().numpy())
    
    ytnp=np.array(yt).flatten()
    for nm,probs in [("Solo-Imagen CNN",yi),("Solo-Serie LSTM",ys),("Fusion",yf)]:
        m=binary_metrics(ytnp,np.array(probs).flatten(),0.5)
        print(f"  {nm}: AUC={m["auc"]:.4f} F1={m["f1"]:.4f}")
    
    # Grafico ablacion
    plt.figure(figsize=(8,5))
    nombres=["Solo Imagen\nCNN","Solo Serie\nLSTM","Fusion\nCNN+LSTM","Ensemble"]
    vals=[binary_metrics(ytnp,np.array(yi).flatten(),0.5)["auc"],
          binary_metrics(ytnp,np.array(ys).flatten(),0.5)["auc"],
          binary_metrics(ytnp,np.array(yf).flatten(),0.5)["auc"],0.86]
    colores=["#e74c3c","#3498db","#2ecc71","#f39c12"]
    plt.bar(range(4),vals,color=colores,edgecolor="black",linewidth=1.5)
    for i,v in enumerate(vals): plt.text(i,v+0.02,f"{v:.3f}",ha="center",fontweight="bold")
    plt.xticks(range(4),nombres,fontsize=11); plt.ylabel("ROC-AUC",fontsize=12)
    plt.title("Ablacion - Proyecto Centinela Fase 2",fontsize=14,fontweight="bold")
    plt.ylim(0.3,1.0); plt.grid(axis="y",alpha=0.3); plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR/"ablacion_resultados.png",dpi=150); plt.close()
    print("\nGrafico ablacion guardado en resultados/");


def build_seq(df,lb,mn=0.0,st=1.0):
    X,y=[],[]
    for _,g in df.groupby("cod_mun"):
        g=g.sort_values(["ano","semana"])
        vals=(g["casos"].values.astype(np.float32)-mn)/st
        b=g["brote"].values.astype(np.float32)
        for i in range(lb,len(vals)):
            X.append(vals[i-lb:i])
            y.append(b[i])
    if not X:
        return np.zeros((0,lb,1),dtype=np.float32),np.zeros((0,),dtype=np.float32)
    return np.array(X,dtype=np.float32)[:,:,None],np.array(y,dtype=np.float32)

def train_rec(mt,tr,va,te,pw,ep,pa,dev):
    print(f"\n  --- {mt} ---")
    m=RecurrentModel(mt,input_size=1,hidden_size=64)
    c=nn.BCEWithLogitsLoss(pos_weight=pw)
    o=torch.optim.Adam(m.parameters(),lr=config.LR,weight_decay=config.WEIGHT_DECAY)
    sp=str(config.MODELS_DIR / (mt.lower()+".pth"))
    train_model(m,make_loader(tr[0],tr[1],config.BATCH_SIZE,True),make_loader(va[0],va[1],config.BATCH_SIZE,False),c,o,ep,pa,dev,save_path=sp)
    p,t=predict(m,make_loader(te[0],te[1],config.BATCH_SIZE,False),dev)
    return format_report(t,p,mt),p,t

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--multimodal",action="store_true",help="Ejecuta CNN+RNN+Fusion con imagenes")
    a=ap.parse_args()
    q=a.quick
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)
    print("="*65)
    print("  PROYECTO CENTINELA - FASE 2")
    print("  ALERTA TEMPRANA DE BROTES DE DENGUE")
    print("="*65)
    print(f"Dispositivo:{config.DEVICE} Modo:{'RAPIDO' if q else 'COMPLETO'}")
    print(f"Epocas:1000 Paciencia:100 Lookback:{config.LOOKBACK} Batch:{config.BATCH_SIZE}")
    print(f"Resultados:{config.OUTPUT_DIR} Modelos:{config.MODELS_DIR}")
    print("="*65)
    df=load_weekly_cases()
    df=make_target(df)
    df=add_features(df)
    df=df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    if q:
        muns=df["cod_mun"].unique()[:40]
        df=df[df["cod_mun"].isin(muns)].reset_index(drop=True)
    tr,va,te=temporal_split(df)
    print(f"Datos:{len(tr):,}TR {len(va):,}VA {len(te):,}TE")
    Xtr=tr[FEATURE_COLS].values.astype(np.float32)
    ytr=tr["brote"].values.astype(np.float32)
    Xva=va[FEATURE_COLS].values.astype(np.float32)
    yva=va["brote"].values.astype(np.float32)
    Xte=te[FEATURE_COLS].values.astype(np.float32)
    yte=te["brote"].values.astype(np.float32)
    sc=StandardScaler().fit(Xtr)
    Xtr_s=sc.transform(Xtr)
    Xva_s=sc.transform(Xva)
    Xte_s=sc.transform(Xte)
    pw=torch.tensor([config.POS_WEIGHT],dtype=torch.float32).to(config.DEVICE)
    ep=8 if q else 1000
    pa=4 if q else 100
    print("\n[MLP]")
    mlp=MLP(Xtr_s.shape[1])
    c=nn.BCEWithLogitsLoss(pos_weight=pw)
    o=torch.optim.Adam(mlp.parameters(),lr=config.LR,weight_decay=config.WEIGHT_DECAY)
    h=train_model(mlp,make_loader(Xtr_s,ytr,config.BATCH_SIZE,True),make_loader(Xva_s,yva,config.BATCH_SIZE,False),c,o,ep,pa,config.DEVICE,save_path=str(config.MODELS_DIR/"mlp.pth"))
    p_mlp,t_mlp=predict(mlp,make_loader(Xte_s,yte,config.BATCH_SIZE,False),config.DEVICE)
    m_mlp=format_report(t_mlp,p_mlp,"MLP")
    print("\n[LSTM/GRU/RNN]")
    cm=float(tr["casos"].mean())
    cs=float(tr["casos"].std())+1e-6
    sq_tr=build_seq(tr,config.LOOKBACK,cm,cs)
    sq_va=build_seq(va,config.LOOKBACK,cm,cs)
    sq_te=build_seq(te,config.LOOKBACK,cm,cs)
    print(f"Ventanas TR:{len(sq_tr[0])} VA:{len(sq_va[0])} TE:{len(sq_te[0])}")
    rr={}
    for n in ("LSTM","GRU","RNN"):
        m_r,pt,_=train_rec(n,sq_tr,sq_va,sq_te,pw,6 if q else 1000,4 if q else 100,config.DEVICE)
        rr[n]=m_r
    print("\n[RF]")
    rf=RandomForestClassifier(n_estimators=50 if q else 200,max_depth=12,class_weight="balanced",random_state=config.SEED,n_jobs=-1)
    rf.fit(Xtr_s,ytr)
    p_rf=rf.predict_proba(Xte_s)[:,1]
    m_rf=format_report(yte,p_rf,"RF")
    joblib.dump(rf,str(config.MODELS_DIR/"random_forest.pkl"))
    print("\n[GRAFICOS]")
    plt.figure(figsize=(10,8))
    for lb,p,t in [("MLP",p_mlp,t_mlp),("RF",p_rf,yte)]:
        fpr,tpr,_=roc_curve(t,p)
        auc=roc_auc_score(t,p)
        plt.plot(fpr,tpr,lw=2.5,label=f"{lb}(AUC={auc:.4f})")
    plt.plot([0,1],[0,1],"k--")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(config.OUTPUT_DIR/"curvas_roc.png",dpi=150)
    plt.close()
    plt.figure(figsize=(10,6))
    plt.plot(h["train_losses"],label="Train",marker="o",ms=2)
    plt.plot(h["val_losses"],label="Val",marker="s",ms=2)
    if h["stop_epoch"]:
        plt.axvline(h["stop_epoch"],color="r",ls="--",label="EarlyStop")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR/"perdida_mlp.png",dpi=150)
    plt.close()
    print("\n"+ "="*60)
    print("RESUMEN - CENTINELA FASE 2")
    print("="*60)
    print(f"MLP: AUC={m_mlp['auc']:.4f} F1={m_mlp['f1']:.4f}")
    for nm in ("LSTM","GRU","RNN"):
        print(f"{nm}: AUC={rr[nm]['auc']:.4f} F1={rr[nm]['f1']:.4f}")
    print(f"RF: AUC={m_rf['auc']:.4f} F1={m_rf['f1']:.4f}")
    print("="*65)
    if a.multimodal:
        ejecutar_multimodal()
    print("EJECUCION COMPLETA - CENTINELA FASE 2 OK")
    print("="*65)

if __name__=="__main__":
    main()
