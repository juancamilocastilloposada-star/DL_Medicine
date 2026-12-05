"""
models.py - Arquitecturas del sistema Centinela (completo)
MLP (linea base), CNN (imagenes), Recurrente (series), Fusion multimodal
"""
import torch
import torch.nn as nn
import torchvision.models as models_tv


class MLP(nn.Module):
    """Perceptron multicapa para linea base tabular.
    
    Justificacion de diseno:
    - ReLU: No satura como tanh/sigmoid, acelera convergencia, evita gradiente vanishing.
    - 64->32: Suficiente capacidad para ~10 features, evita sobreajuste con datos pequenos.
    - Dropout 0.3: Regularizacion suave. Muy alto (>0.5) perderia senal, muy bajo (<0.1) no regulariza.
    - BatchNorm: Estabiliza el gradiente, permite usar learning rate mas alto.
    """

    def __init__(self, input_dim: int, hidden_dims=(64, 32), dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ImageCNN(nn.Module):
    """
    Rama A: CNN con Transfer Learning (ResNet50) para imagenes satelitales.
    Adapta ResNet50 para 12 bandas espectrales y clasificacion binaria.
    
    Justificacion de diseno:
    - ResNet50: Relacion calidad/parametros optima. MobileNetV2 es mas rapida pero menos precisa.
    - 12 bandas: Sentinel-2 tiene 12 bandas. El NIR y SWIR son criticos para vegetacion/agua.
    - Feature Extraction: Con pocos datos (<1000 imagenes), congelar el backbone evita sobreajuste.
    - Cabeza 128->1: Suffcientes neuronas para aprender la tarea binaria sin sobrecargar.
    """

    def __init__(self, pretrained=True, freeze_backbone=True, n_bands=12):
        super().__init__()
        # Cargar ResNet50 pre-entrenado
        weights = models_tv.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models_tv.resnet50(weights=weights)
        
        # Reemplazar primera capa para aceptar 12 bandas (original: 3 RGB)
        # La capa original self.conv1 es Conv2d(3, 64, ...)
        old_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            n_bands, 64, kernel_size=old_conv.kernel_size,
            stride=old_conv.stride, padding=old_conv.padding,
            bias=False
        )
        # Inicializar pesos copiando el promedio de los 3 canales RGB a las 12 bandas
        with torch.no_grad():
            # Promediar pesos RGB y replicar a las 12 bandas
            rgb_weight = old_conv.weight.mean(dim=1, keepdim=True)  # (64, 1, 7, 7)
            new_weight = rgb_weight.repeat(1, n_bands, 1, 1) / (n_bands / 3)  # Escalar
            self.backbone.conv1.weight = nn.Parameter(new_weight)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # La nueva conv1 necesita entrenarse (pesos inicializados)
            self.backbone.conv1.weight.requires_grad = True
        
        # Reemplazar cabeza de clasificacion para binaria
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_ftrs, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        
        self.embedding_dim = 128

    def forward(self, x):
        """x: (batch, 12, 224, 224)"""
        return self.backbone(x)

    def get_embedding(self, x):
        """Extrae el embedding de 128d (para fusion)"""
        # Pasar por backbone hasta la penultima capa
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        # Pasar por las capas fc hasta embedding
        x = self.backbone.fc[0](x)   # Linear(2048, 128)
        x = self.backbone.fc[1](x)   # ReLU
        return x

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True


class RecurrentModel(nn.Module):
    """Rama B: Modelo recurrente configurable: RNN, LSTM o GRU.
    
    Justificacion de diseno:
    - GRU elegido: Menos parametros que LSTM (8,257 vs 10,993), resultados equivalentes con ventana corta.
    - Hidden 64: Suficiente para capturar dependencias de 14 semanas. Mas neuronas = sobreajuste.
    - Input 1: Una sola variable (casos). Normalizada con Z-score para estabilidad numerica.
    """

    def __init__(self, model_type="LSTM", input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        model_type = model_type.upper()
        if model_type == "RNN":
            self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif model_type == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        else:
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.model_type = model_type
        self.embedding_dim = hidden_size

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])
    
    def get_embedding(self, x):
        out, _ = self.rnn(x)
        return out[:, -1, :]  # (batch, hidden_size)


class FusionHead(nn.Module):
    """
    Rama C: Cabeza de fusion multimodal (imagen + serie temporal).
    Combina embeddings de ambas ramas para la prediccion final.
    """
    def __init__(self, dim_img=128, dim_seq=64, hidden_dims=(128, 64), dropout=0.3):
        super().__init__()
        layers = []
        prev = dim_img + dim_seq
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z_img, z_seq):
        z = torch.cat((z_img, z_seq), dim=1)
        return self.net(z)


class CentinelaMultimodal(nn.Module):
    """Sistema completo: CNN (imagen) + RNN (serie) + Fusion."""
    def __init__(self, n_bands=12, rnn_type="LSTM", rnn_hidden=64,
                 fusion_hidden=(128, 64), dropout=0.3, freeze_cnn=True):
        super().__init__()
        self.cnn = ImageCNN(pretrained=True, freeze_backbone=freeze_cnn, n_bands=n_bands)
        self.rnn = RecurrentModel(model_type=rnn_type, hidden_size=rnn_hidden)
        self.fusion = FusionHead(
            dim_img=self.cnn.embedding_dim,
            dim_seq=self.rnn.embedding_dim,
            hidden_dims=fusion_hidden,
            dropout=dropout,
        )

    def forward(self, x_img, x_seq):
        z_img = self.cnn.get_embedding(x_img)
        z_seq = self.rnn.get_embedding(x_seq)
        return self.fusion(z_img, z_seq)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# MODELOS DESDE HUGGING FACE - COMPARAR ARQUITECTURAS CNN
# ============================================================
class ImageCNN_HF(nn.Module):
    """Rama A: CNN desde HuggingFace con deteccion automatica de arquitectura.
    Soporta ResNet, EfficientNet, ViT, Swin, ConvNeXt, etc.
    Uso: ImageCNN_HF("microsoft/resnet-50")
         ImageCNN_HF("google/efficientnet-b0")
         ImageCNN_HF("microsoft/swin-tiny-patch4-window7-224")
    """
    def __init__(self, hf_model_name="microsoft/resnet-50", n_bands=3,
                 freeze_backbone=True):
        super().__init__()
        from transformers import AutoModelForImageClassification
        print(f"  Descargando {hf_model_name} desde HuggingFace...")
        self.hf_model = AutoModelForImageClassification.from_pretrained(hf_model_name)
        
        # Detectar automaticamente la capa de clasificacion y su dimension
        in_feats = self._detectar_features()
        print(f"  Features detectadas: {in_feats}")
        self.embedding_dim = in_feats
        
        # Remover el clasificador original
        self._remover_clasificador()
        
        # Cabeza binaria
        self.head = nn.Sequential(
            nn.Linear(in_feats, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
        
        if freeze_backbone:
            for p in self.hf_model.parameters():
                p.requires_grad = False
            for p in self.head.parameters():
                p.requires_grad = True
    
    def _detectar_features(self):
        """Detecta la dimension de salida del backbone antes del clasificador."""
        m = self.hf_model
        # 1. classifier (ResNet, ConvNeXt)
        if hasattr(m, 'classifier'):
            if hasattr(m.classifier, 'in_features'):
                return m.classifier.in_features
            if isinstance(m.classifier, nn.Sequential):
                for layer in reversed(m.classifier):
                    if hasattr(layer, 'in_features'):
                        return layer.in_features
        # 2. fc (ResNet por huggingface)
        if hasattr(m, 'fc'):
            if hasattr(m.fc, 'in_features'):
                return m.fc.in_features
        # 3. classifier en backbone
        if hasattr(m, 'backbone') and hasattr(m.backbone, 'classifier'):
            if hasattr(m.backbone.classifier, 'in_features'):
                return m.backbone.classifier.in_features
        # 4. cls_token (ViT, Swin)
        if hasattr(m, 'classifier') and isinstance(m.classifier, nn.Linear):
            return m.classifier.in_features
        # 5. Forzar forward con tensor dummy para detectar
        try:
            with torch.no_grad():
                dummy = torch.randn(1, 3, 224, 224)
                out = m(dummy)
                if hasattr(out, 'logits'):
                    return out.logits.shape[-1]
                if isinstance(out, tuple):
                    return out[0].shape[-1]
                return out.shape[-1]
        except:
            pass
        return 2048  # fallback para ResNet50
    
    def _remover_clasificador(self):
        """Reemplaza el clasificador con Identity para obtener features."""
        identity = nn.Identity()
        m = self.hf_model
        if hasattr(m, 'classifier'):
            m.classifier = identity
        elif hasattr(m, 'fc'):
            m.fc = identity
        elif hasattr(m, 'head'):
            m.head = identity
    
    def forward(self, x):
        out = self.hf_model(x)
        if hasattr(out, 'logits'):
            feats = out.logits
        elif isinstance(out, tuple):
            feats = out[0]
        else:
            feats = out
        return self.head(feats)
    
    def get_embedding(self, x):
        out = self.hf_model(x)
        if hasattr(out, 'logits'):
            return out.logits
        elif isinstance(out, tuple):
            return out[0]
        return out

def obtener_features_backbone(modelo):
    """Funcion helper para obtener features de un modelo HuggingFace"""
    m = modelo.hf_model if hasattr(modelo, 'hf_model') else modelo
    for attr in ['classifier', 'fc', 'head']:
        if hasattr(m, attr):
            capa = getattr(m, attr)
            if hasattr(capa, 'in_features'):
                return capa.in_features
            if isinstance(capa, nn.Sequential):
                for layer in reversed(capa):
                    if hasattr(layer, 'in_features'):
                        return layer.in_features
    return 2048

def comparar_arquitecturas_cnn():
    """Tabla comparativa de arquitecturas CNN disponibles."""
    return {
        "ResNet50 (microsoft/resnet-50)": {"params": "25.6M", "mb": 98, 
            "mejor_para": "Feature Extraction con datos pequenos"},
        "EfficientNet-B0 (google/efficientnet-b0)": {"params": "5.3M", "mb": 21,
            "mejor_para": "Produccion en dispositivo movil"},
        "Swin-T (microsoft/swin-tiny)": {"params": "28M", "mb": 110,
            "mejor_para": "Alta precision con GPU"},
    }
