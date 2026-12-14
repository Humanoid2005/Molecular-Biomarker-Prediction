from services.mil.PhenoGPR import PhenoGPR

MODELS = {"pheno_gpr": PhenoGPR}


def build_model(model_type, **kwargs):
    """config.MODEL_TYPE -> model."""
    return MODELS[model_type](**kwargs)
