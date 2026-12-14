import torch
import torch.nn as nn
from services.mil.model import Standardise, attention_diagnostics

# The 8 neighbouring grid cells of a patch (no self loop: GENConv adds the patch itself as its root term).
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def grid_neighbours(coordinates, patch_size):
    """-> (grid cell of each patch [N, 2], with one empty cell of padding on every side; neighbours [N, 8]: the
    patch in each of the 8 neighbouring cells, -1 = empty cell), by direct lookup in a padded dense grid index."""
    g = torch.round(coordinates / patch_size).long()
    g = g - g.min(0).values + 1
    width = int(g[:, 1].max()) + 2
    cells = g[:, 0] * width + g[:, 1]
    index = torch.full(((int(g[:, 0].max()) + 2) * width,), -1, dtype=torch.long, device=g.device)
    index[cells] = torch.arange(len(g), device=g.device)
    shifts = torch.tensor([dx * width + dy for dx, dy in OFFSETS], device=g.device)
    return g, index[cells[:, None] + shifts]


def grid_graph(coordinates, patch_size):
    """0/1 adjacency of the tissue grid, sparse CSR [N, N], no self loops: a patch is linked to the patches in its
    8 neighbouring grid cells, so tissue holes and separate fragments stay unlinked (a fixed-k kNN would bridge
    them). A @ h = the sum of v's neighbours.

    Coordinates are level-0 pixels on a patch_size grid (checked on IPD-Brain: exact 256 px steps, one patch
    per cell). Neighbours are found by direct lookup in a padded dense index of the grid, and the CSR arrays
    are built directly (rows in order, columns sorted within each row): O(N + grid cells), no coalesce."""
    g, neighbours = grid_neighbours(coordinates, patch_size)  # [N, 8]; -1 = empty cell
    n = len(g)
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
    """Patch-GCN (Chen et al., 2021, "Whole Slide Images are 2D Point Clouds", github.com/mahmoodlab/Patch-GCN,
    PatchGCN_Surv) for slide classification, on the 8-neighbour tissue grid:

        h_0 = Dropout(ReLU(Linear(std(X))))
        h_1 = GEN(h_0),   h_l = h_{l-1} + Dropout(ReLU(LayerNorm(GEN(h_{l-1}))))  (DeepGCNLayer block "res")
        H   = [h_0 || h_1 || ... || h_layers]                                    (every depth kept)
        H'  = phi(H),  a = softmax(attention(H')),  s = rho(sum_n a_n H'_n),  logits = Linear(s)

    As in the authors' code: hidden 128, the first GEN layer without the residual block, layer dropout 0.1,
    phi / rho = Linear ReLU Dropout(0.25) at width (layers + 1) * dim. Their attention is the gated Ilse form;
    here the non-gated tanh form (CLAM's Attn_Net: Linear Tanh Dropout Linear). Their graph is a k = 8
    nearest-neighbour graph of the patch centres; here the 8-neighbour grid (the same neighbours inside tissue,
    without bridging holes). Cross-entropy on 2 logits, every patch in training and evaluation, ROIs =
    attention.

    The graph depends only on the slide, so the cross-validation ensemble builds it once per slide for all fold
    models (propagate, then predict per model).
    """

    def __init__(self, in_dim=384, dim=128, layers=3, dropout=0.25, layer_dropout=0.1, patch_size=256):
        super().__init__()
        self.patch_size = patch_size
        self.standardise = Standardise(in_dim)
        self.input = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.layers = nn.ModuleList(GENLayer(dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim, elementwise_affine=False) for _ in range(layers - 1))
        self.layer_dropout = nn.Dropout(layer_dropout)
        width = dim * (layers + 1)
        self.phi = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.attention = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Dropout(dropout), nn.Linear(width, 1))
        self.rho = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(width, 2)
        self.loss = nn.CrossEntropyLoss()

    def set_standardisation(self, mean, std):
        self.standardise.set_standardisation(mean, std)

    @torch.no_grad()
    def propagate(self, embeddings, coordinates):
        """-> (embeddings [N, in_dim], tissue grid adjacency): the slide's graph."""
        return embeddings.float(), grid_graph(coordinates, self.patch_size)

    def encode(self, graph):
        """Graph -> (slide logits [2], patch features H' [N, width], attention weights a [N])."""
        x, adjacency = graph
        h = self.input(self.standardise(x))
        depths = [h]
        h = self.layers[0](h, adjacency)
        depths.append(h)
        for layer, norm in zip(self.layers[1:], self.norms):
            h = h + self.layer_dropout(torch.relu(norm(layer(h, adjacency))))
            depths.append(h)
        features = self.phi(torch.cat(depths, 1))
        a = self.attention(features).squeeze(-1).softmax(0)
        logits = self.classifier(self.rho(a @ features))
        return logits, features, a

    def predict(self, graph):
        """Slide logits [2] from the graph."""
        return self.encode(graph)[0]

    def forward(self, embeddings=None, coordinates=None, label=None, graph=None):
        """embeddings [N, in_dim], coordinates [N, 2] -> slide probability of class 1, or (probability, loss)
        with a label. graph: propagate's output, if already computed (read-once rotation: one graph per
        slide shared by every fold model)."""
        logits = self.predict(graph if graph is not None else self.propagate(embeddings, coordinates))
        prob = logits.softmax(-1)[1]
        if label is None:
            return prob
        return prob, self.loss(logits[None], label.long().view(1))

    @torch.no_grad()
    def patch_scores(self, embeddings=None, coordinates=None, graph=None):
        """Each patch's attention weight [N] (the QuPath ROIs)."""
        return self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))[2]

    @torch.no_grad()
    def diagnostics(self, embeddings=None, coordinates=None, graph=None):
        """attention_entropy / attention_max of the attention weights, feature_rank of H'."""
        _, features, a = self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))
        return attention_diagnostics(features, a)
