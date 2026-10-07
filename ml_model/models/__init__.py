"""Model registry for WiFi CSI fall detection.

Every model: input (B, 150, 56) -> logits (B,) for BCEWithLogitsLoss.
"""
from config import MODEL_CONFIGS, resolve_model_name

from models.model_1dcnn_gru import CNN1D_GRU_FallDetector
from models.model_1dcnn_bigru import CNN1D_BiGRU_FallDetector
from models.model_1dcnn_lstm import CNN1D_LSTM_FallDetector
from models.model_1dcnn_bilstm import CNN1D_BiLSTM_FallDetector
from models.model_bilstm_attention import BiLSTM_Attention_FallDetector
from models.model_1dcnn_bigru_attention import CNN1D_BiGRU_Attention_FallDetector
from models.model_tcn import TCN_FallDetector
from models.model_resnet1d import ResNet1D_FallDetector
from models.model_transformer import Transformer_FallDetector
from models.model_cnn_only import CNN1D_Only_FallDetector


MODEL_REGISTRY = {
    "1dcnn_gru": CNN1D_GRU_FallDetector,
    "1dcnn_bigru": CNN1D_BiGRU_FallDetector,
    "1dcnn_lstm": CNN1D_LSTM_FallDetector,
    "1dcnn_bilstm": CNN1D_BiLSTM_FallDetector,
    "bilstm_attention": BiLSTM_Attention_FallDetector,
    "1dcnn_bigru_attention": CNN1D_BiGRU_Attention_FallDetector,
    "tcn": TCN_FallDetector,
    "resnet1d": ResNet1D_FallDetector,
    "transformer": Transformer_FallDetector,
    "cnn_only": CNN1D_Only_FallDetector,
}

MODEL_NAMES = list(MODEL_REGISTRY)


def list_models():
    return list(MODEL_NAMES)


def get_model(name=None, model_config=None):
    """Build a model by registry name.

    name None -> config.MODEL_NAME; model_config None -> MODEL_CONFIGS[name].
    """
    name = resolve_model_name(name)

    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models: {', '.join(MODEL_NAMES)}"
        )

    if model_config is None:
        model_config = MODEL_CONFIGS[name]

    return MODEL_REGISTRY[name](model_config)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "MODEL_REGISTRY",
    "MODEL_NAMES",
    "list_models",
    "get_model",
    "count_parameters",
    "CNN1D_GRU_FallDetector",
    "CNN1D_BiGRU_FallDetector",
    "CNN1D_LSTM_FallDetector",
    "CNN1D_BiLSTM_FallDetector",
    "BiLSTM_Attention_FallDetector",
    "CNN1D_BiGRU_Attention_FallDetector",
    "TCN_FallDetector",
    "ResNet1D_FallDetector",
    "Transformer_FallDetector",
    "CNN1D_Only_FallDetector",
]
