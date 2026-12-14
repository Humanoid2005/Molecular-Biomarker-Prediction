import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import label as connected_components
from services.mil.GNN import GENLayer, grid_neighbours
from services.mil.model import Standardise, attention_diagnostics

EIGHT_CONNECTED = np.ones((3, 3), dtype=int)


def scatter_softmax(scores, groups, n_groups):
    """Softmax of scores [R] within each group (groups [R] in 0..n_groups-1)."""
    top = scores.new_full((n_groups,), -torch.inf).scatter_reduce(0, groups, scores, "amax")
    e = torch.exp(scores - top[groups])
    return e / e.new_zeros(n_groups).index_add(0, groups, e)[groups]


def region_graph(phenotype, g, neighbours):
    """Patches -> region nodes: each connected group of same-phenotype patches on the 8-neighbour grid is one
    region. phenotype [N], g [N, 2] padded grid cells, neighbours [N, 8] (grid_neighbours).
    -> (region of each patch [N], phenotype of each region [R], edges [2, E] (source, target) between regions with
    touching patches, both directions, each once)."""
    p, cell = phenotype.cpu().numpy(), g.cpu().numpy()
    grid = np.full(cell.max(0) + 2, -1)
    grid[cell[:, 0], cell[:, 1]] = p
    region = np.empty(len(p), dtype=np.int64)
    region_phenotype, offset = [], 0
    for k in np.unique(p):
        components, count = connected_components(grid == k, structure=EIGHT_CONNECTED)
        mine = p == k
        region[mine] = components[cell[mine, 0], cell[mine, 1]] - 1 + offset
        region_phenotype.append(np.full(count, k))
        offset += count
    region = torch.from_numpy(region).to(phenotype.device)
    region_phenotype = torch.from_numpy(np.concatenate(region_phenotype)).to(phenotype.device)
    present = neighbours >= 0
    source, target = region[:, None].expand_as(neighbours)[present], region[neighbours[present]]
    between = source != target
    pairs = torch.unique(source[between] * offset + target[between])
    return region, region_phenotype, torch.stack([pairs // offset, pairs % offset])


class RegionGENLayer(GENLayer):
    """GENLayer on an edge list with edge features, as PyG GENConv with edge_attr: m_uv = ReLU(h_u + e_uv) + eps,
    per-channel softmax (learned temperature t) over the edges into v, then MLP(aggregate + h_v). The region graph
    is small, so the softmax is computed per edge, shifted by each target's own maximum."""

    def forward(self, h, edges, edge_features):
        source, target = edges
        m = torch.relu(h[source] + edge_features) + self.eps
        tm = self.t * m
        index = target[:, None].expand_as(tm)
        top = tm.new_full(h.shape, -torch.inf).scatter_reduce(0, index, tm, "amax").detach()
        w = torch.exp(tm - top[target])
        aggregate = h.new_zeros(h.shape).index_add(0, target, w * m) / \
            h.new_zeros(h.shape).index_add(0, target, w).clamp_min(1e-30)  # regions without neighbours: 0
        return self.mlp(aggregate + h)


class PhenotypeGNN(nn.Module):
    """Phenotype-aware region graph:

        phenotype_n = nearest k-means centre of std(x_n)               (fitted on the fold's training slides)
        regions     = connected groups of same-phenotype patches on the 8-neighbour tissue grid
        h_r         = mean over the region's patches of Dropout(ReLU(Linear(std(x_n))))
        edges       = regions with touching patches, typed by the (source, target) phenotype pair:
                      e_uv = Embedding(clusters^2)[p_u * clusters + p_v]
        h_1 = GEN(h_0, e),  h_l = h_{l-1} + Dropout(ReLU(LayerNorm(GEN(h_{l-1}, e))))   (as Patch-GCN)
        H'  = phi([h_0 || ... || h_layers])
        a_r = softmax over the regions of phenotype k of attention(H'_r),   z_k = sum_r a_r H'_r
        b_k = softmax over the slide's phenotypes of attention(z_k),        logits = Linear(rho(sum_k b_k z_k))

    Both attentions are the non-gated tanh form. Why: the p53 signal concentrated in some k-means tissue types
    (fable5.2-attempts: one cluster's patch mean 0.65-0.66 AUC vs 0.50-0.55), and merging same-phenotype
    neighbours gives far fewer nodes than patches. ROIs: a patch's score is its region's weight b_k a_r.
    The grid depends only on the slide (propagate); phenotypes and regions depend on the model's centres
    and standardisation, so they are built in encode, every forward pass, never stored."""

    def __init__(self, in_dim=384, dim=128, layers=3, clusters=16, dropout=0.25, layer_dropout=0.1, patch_size=256):
        super().__init__()
        self.patch_size = patch_size
        self.clusters = clusters
        self.standardise = Standardise(in_dim)
        self.register_buffer("centres", torch.zeros(clusters, in_dim))
        self.input = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.edge_types = nn.Embedding(clusters * clusters, dim)
        self.layers = nn.ModuleList(RegionGENLayer(dim) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim, elementwise_affine=False) for _ in range(layers - 1))
        self.layer_dropout = nn.Dropout(layer_dropout)
        width = dim * (layers + 1)
        self.phi = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.region_attention = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Dropout(dropout),
                                              nn.Linear(width, 1))
        self.phenotype_attention = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Dropout(dropout),
                                                 nn.Linear(width, 1))
        self.rho = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(width, 2)
        self.loss = nn.CrossEntropyLoss()

    def set_standardisation(self, mean, std):
        self.standardise.set_standardisation(mean, std)

    def set_phenotypes(self, centres):
        """k-means centres [clusters, in_dim] in the standardised space (dataloader.fit_phenotypes)."""
        self.centres.copy_(torch.as_tensor(centres, dtype=self.centres.dtype))

    @torch.no_grad()
    def propagate(self, embeddings, coordinates):
        """-> (embeddings [N, in_dim], grid cells [N, 2], grid neighbours [N, 8]): the slide's tissue grid."""
        return (embeddings.float(), *grid_neighbours(coordinates, self.patch_size))

    def encode(self, graph):
        """-> (slide logits [2], region features H' [R, width], region weights b_k a_r [R], region of each patch [N])."""
        x, g, neighbours = graph
        x = self.standardise(x)
        with torch.no_grad():
            region, region_phenotype, edges = region_graph(torch.cdist(x, self.centres).argmin(1), g, neighbours)
        n_regions = len(region_phenotype)
        h = self.input(x)
        size = h.new_zeros(n_regions).index_add(0, region, h.new_ones(len(region)))
        h = h.new_zeros(n_regions, h.shape[1]).index_add(0, region, h) / size[:, None]
        e = self.edge_types(region_phenotype[edges[0]] * self.clusters + region_phenotype[edges[1]])
        depths = [h]
        h = self.layers[0](h, edges, e)
        depths.append(h)
        for layer, norm in zip(self.layers[1:], self.norms):
            h = h + self.layer_dropout(torch.relu(norm(layer(h, edges, e))))
            depths.append(h)
        features = self.phi(torch.cat(depths, 1))
        a = scatter_softmax(self.region_attention(features).squeeze(-1), region_phenotype, self.clusters)
        z = features.new_zeros(self.clusters, features.shape[1]).index_add(0, region_phenotype, a[:, None] * features)
        absent = torch.bincount(region_phenotype, minlength=self.clusters) == 0
        b = self.phenotype_attention(z).squeeze(-1).masked_fill(absent, -torch.inf).softmax(0)
        logits = self.classifier(self.rho(b @ z))
        return logits, features, b[region_phenotype] * a, region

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
        """Each patch's region weight b_k a_r [N] (the QuPath ROIs)."""
        _, _, w, region = self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))
        return w[region]

    @torch.no_grad()
    def diagnostics(self, embeddings=None, coordinates=None, graph=None):
        """attention_entropy / attention_max of the region weights, feature_rank of H', regions per slide."""
        _, features, w, _ = self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))
        return dict(attention_diagnostics(features, w), regions=float(len(w)))
