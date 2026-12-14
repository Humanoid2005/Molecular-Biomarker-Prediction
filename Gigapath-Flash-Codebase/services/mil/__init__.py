from services.mil.DTFD import DTFD
from services.mil.ABMIL import ABMIL
from services.mil.CLAM import CLAM

MODELS = {"dtfd": DTFD, "abmil": ABMIL, "clam": CLAM}


def build_model(model_type, **kwargs):
    """config.MODEL_TYPE -> model."""
    return MODELS[model_type](**kwargs)
