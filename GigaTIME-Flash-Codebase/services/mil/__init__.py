from services.mil.DTFD import DTFD
from services.mil.GNN import GNN

MODELS = {"dtfd": DTFD, "gnn": GNN}


def build_model(model_type, **kwargs):
    """config.MODEL_TYPE -> model."""
    return MODELS[model_type](**kwargs)
