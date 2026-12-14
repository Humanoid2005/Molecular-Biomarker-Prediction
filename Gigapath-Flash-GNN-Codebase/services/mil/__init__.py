from services.mil.GNN import GNN
from services.mil.PhenotypeGNN import PhenotypeGNN

MODELS = {"gnn": GNN, "phenotype_gnn": PhenotypeGNN}


def build_model(model_type, **kwargs):
    """config.MODEL_TYPE -> model."""
    return MODELS[model_type](**kwargs)
