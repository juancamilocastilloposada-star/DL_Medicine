"""
models.py - Arquitecturas del sistema Centinela (completo)
MLP (linea base), CNN (imagenes), Recurrente (series), Fusion multimodal
"""
import torch
import torch.nn as nn
import torchvision.models as models_tv

class MLP(nn.Module):
    """Perceptron multicapa para linea base tabular."""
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
    """Rama B: Modelo recurrente configurable: RNN, LSTM o GRU."""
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
