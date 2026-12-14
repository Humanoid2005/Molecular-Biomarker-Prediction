import torch
import torch.nn as nn
import torch.nn.functional as F
from services.dataloader import OFFSETS
from services.mil.model import Encoder


def grid_graph(coordinates, patch_size):
    """0/1 adjacency of the tissue grid, sparse CSR [N, N], no self loops: a patch is linked to the patches in its
    8 neighbouring grid cells (OFFSETS), so tissue holes and separate fragments stay unlinked. A @ h = the sum of
    v's neighbours. Neighbours by direct lookup in a padded dense index of the grid; the CSR arrays are built
    directly (rows in order, columns sorted within each row)."""
    g = torch.round(coordinates / patch_size).long()
    g = g - g.min(0).values + 1  # one empty cell of padding on every side
    width = int(g[:, 1].max()) + 2
    cells = g[:, 0] * width + g[:, 1]
    n = len(g)
    index = torch.full(((int(g[:, 0].max()) + 2) * width,), -1, dtype=torch.long, device=g.device)
    index[cells] = torch.arange(n, device=g.device)
    shifts = torch.tensor([dx * width + dy for dx, dy in OFFSETS], device=g.device)
    neighbours = index[cells[:, None] + shifts]  # [N, 8]; -1 = empty cell
    present = neighbours >= 0
    columns = torch.where(present, neighbours, n).sort(1).values  # empty cells (n) sort last in each row
    degree = present.sum(1)
    columns = columns[torch.arange(len(OFFSETS), device=g.device) < degree[:, None]]
    crow = torch.cat([degree.new_zeros(1), degree.cumsum(0)])
    return torch.sparse_csr_tensor(crow, columns, torch.ones(len(columns), device=g.device), (n, n))


class GENLayer(nn.Module):
    """GENConv (Li et al., 2020, "DeeperGCN") as Patch-GCN uses it (PyG GENConv, aggr="softmax", learn_t=True,
    num_layers=2, norm="layer"): messages m_u = ReLU(h_u) + eps, softmax aggregation per channel with a learned
    temperature t, sum_u softmax_u(t m_u) m_u (t -> 0: mean, t -> inf: max), then MLP(aggregate + h_v) with
    MLP = Linear(d, 2d) LayerNorm ReLU Linear(2d, d).

    The softmax over each patch's neighbours is computed with two sparse products, A (w m) / A w with
    w = exp(t m - max): the shift is one constant per channel, so it cancels in the ratio."""

    def __init__(self, dim, eps=1e-7):
        super().__init__()
        self.eps = eps
        self.t = nn.Parameter(torch.ones(1))
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.LayerNorm(2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))

    def forward(self, h, adjacency):
        m = torch.relu(h) + self.eps
        tm = self.t * m
        w = torch.exp(tm - tm.max(0).values.detach())
        aggregate = (adjacency @ (w * m)) / (adjacency @ w).clamp_min(1e-30)  # isolated patches: 0
        return self.mlp(aggregate + h)


class GNN(nn.Module):
    """Patch-GCN (Chen et al., 2021, github.com/mahmoodlab/Patch-GCN, PatchGCN_Surv) on the GigaTIME-flash maps,
    on the 8-neighbour tissue grid of the patches it is given:

        x_n = Encoder(map_n)   [16, 16, 42] -> conv -> 42 tokens of 64 -> attention -> 64 (as in DTFD)
        h_0 = Dropout(ReLU(Linear(x)))
        h_1 = GEN(h_0),   h_l = h_{l-1} + Dropout(ReLU(LayerNorm(GEN(h_{l-1}))))  (DeepGCNLayer block "res")
        H   = [h_0 || h_1 || ... || h_layers]                                    (every depth kept)
        H'  = phi(H),  a = softmax(attention(H')),  logit = Linear(rho(sum_n a_n H'_n))

    Training, ClusterGCN-style (connected_training): each read gives train_patches connected patches of the slide
    (dataloader.cluster), and the graph is theirs; the NAS reads stay at train_patches rows per slide. Evaluation:
    the whole slide's graph. As in the authors' code: hidden 128, the first GEN layer without the residual block,
    layer dropout 0.1, phi / rho = Linear ReLU Dropout(0.25) at width (layers + 1) * dim. Their attention is the
    gated Ilse form; here the non-gated tanh form. Their graph is k = 8 nearest neighbours; here the 8-neighbour
    grid. One logit + BCE, as DTFD in this codebase. ROIs = attention.
    """

    connected_training = True  # train.py: training reads are connected clusters, not random patches

    def __init__(self, in_dim=42, dim=128, layers=3, dropout=0.25, layer_dropout=0.1, patch_size=256,
                 train_patches=8000):
        super().__init__()
        self.patch_size = patch_size
        self.train_patches = train_patches  # patches per training cluster (read by the dataloader, via train.py)
        self.encoder = Encoder(in_dim)
        self.input = nn.Sequential(nn.Linear(Encoder.token_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.layers = nn.ModuleList(GENLayer(dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim, elementwise_affine=False) for _ in range(layers - 1))
        self.layer_dropout = nn.Dropout(layer_dropout)
        width = dim * (layers + 1)
        self.phi = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.attention = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Dropout(dropout), nn.Linear(width, 1))
        self.rho = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(width, 1)

    def set_standardisation(self, mean, std):
        self.encoder.set_standardisation(mean, std)

    def encode(self, embeddings, coordinates):
        """embeddings [N, 16, 16, in_dim] (may stay on the CPU), coordinates [N, 2] -> (slide logit [1],
        attention weights a [N])."""
        adjacency = grid_graph(coordinates, self.patch_size)
        h = self.input(self.encoder(embeddings))
        depths = [h]
        h = self.layers[0](h, adjacency)
        depths.append(h)
        for layer, norm in zip(self.layers[1:], self.norms):
            h = h + self.layer_dropout(torch.relu(norm(layer(h, adjacency))))
            depths.append(h)
        features = self.phi(torch.cat(depths, 1))
        a = self.attention(features).squeeze(-1).softmax(0)
        return self.classifier(self.rho(a @ features)), a

    def forward(self, embeddings, coordinates, label=None):
        """-> slide logit [1], or (logit, loss) with a label."""
        logit, _ = self.encode(embeddings, coordinates)
        if label is None:
            return logit
        return logit, F.binary_cross_entropy_with_logits(logit, label.float().view(1))

    @torch.no_grad()
    def patch_scores(self, embeddings, coordinates):
        """Each patch's attention weight [N] (the QuPath ROIs)."""
        return self.encode(embeddings, coordinates)[1]
