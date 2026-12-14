import math
import torch
import torch.nn as nn
from services.mil.grid import grid_graph
from services.mil.model import Standardise, attention_diagnostics


class PhenoGPR(nn.Module):
    """GPR-GNN filter on the GigaPath-flash patch graph + a readout pooled within fixed GigaTIME protein groups.

    Input per patch: [GigaPath-flash embedding (in_dim) || GigaTIME protein values (proteins)], standardised with
    the fold's training statistics (one Standardise over both).

    1. Graph: 8-neighbour tissue grid A, A~ = A + I, A^ = D~^-1/2 A~ D~^-1/2 (eigenvalues in (-1, 1]).
    2. Propagation (fixed, no gradient): P_s = A^^s X~ for s in scales (64 sparse products, the scales kept).
       Done on the raw embeddings plus a column of ones, so each fold's standardisation is applied afterwards:
       A^^s ((X - mu) / sd) = (A^^s X - mu * A^^s 1) / sd (A^ 1 != 1 with the symmetric normalisation).
    3. GPR filter (Chien et al., ICLR 2021): Z = Dropout(ReLU((sum_s gamma_s P_s) W + b)), gamma_s learned and
       signed (g(lambda) = sum_s gamma_s lambda^s: low-, high- or band-pass), initialised at APPNP's
       alpha (1 - alpha)^s, normalised over the scales. The filter is applied before the first Linear, which is
       exact for that layer (GPR-GNN filters an MLP's output), so no gradient flows through the 64 steps.
    4. Groups (fixed, nothing learned): S_vk = sigmoid((z_vk - b_k) / tau) per protein k, independently (a patch
       can be in no group or in several), b_k = the 90th percentile of the standardised protein k over the
       fold's training patches, tau = 0.5 / ln 9 (S 0.1 -> 0.9 across one std); none_v = prod_k (1 - S_vk).
       -> M [N, proteins + 1].
    5. Readout: non-gated tanh attention scores e_v; within group k a_vk = M_vk exp(e_v) / sum_u M_uk exp(e_u);
       mu_k = sum_v a_vk Z_v, sd_k = sqrt(sum_v a_vk Z_v^2 - mu_k^2); r_k = [mu_k || sd_k]; across groups
       b = softmax(non-gated tanh attention of r_k) (groups with total membership < 1 patch masked),
       r = sum_k b_k r_k.
    6. Mixing (fixed): M^T A M [K, K], soft edge counts between groups, row-normalised -> q = ReLU(Linear).
    7. logits = Linear(rho([r || q])), rho = Linear ReLU Dropout; cross-entropy on 2 logits.
    ROI score of patch v: sum_k b_k a_vk (sums to 1 over the slide)."""

    def __init__(self, in_dim=384, proteins=21, dim=128, scales=(0, 1, 2, 4, 8, 16, 32, 64), alpha=0.1,
                 quantile=0.9, tau=0.5 / math.log(9), dropout=0.25, patch_size=256):
        super().__init__()
        self.in_dim, self.proteins, self.patch_size, self.tau = in_dim, proteins, patch_size, tau
        self.scales = tuple(scales)
        self.quantile = quantile
        self.standardise = Standardise(in_dim + proteins)
        self.register_buffer("thresholds", torch.zeros(proteins))  # b_k, set_thresholds
        gamma = torch.tensor([alpha * (1 - alpha) ** s for s in self.scales])
        self.gamma = nn.Parameter(gamma / gamma.sum())
        self.input = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Dropout(dropout), nn.Linear(dim, 1))
        groups = proteins + 1
        self.group_attention = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.Tanh(), nn.Dropout(dropout),
                                             nn.Linear(2 * dim, 1))
        self.mixing = nn.Sequential(nn.Linear(groups * groups, dim), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(3 * dim, 3 * dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(3 * dim, 2)
        self.loss = nn.CrossEntropyLoss()

    def set_standardisation(self, mean, std):
        self.standardise.set_standardisation(mean, std)

    def set_thresholds(self, thresholds):
        """b_k [proteins]: per-protein quantile of the standardised values on the fold's training patches."""
        self.thresholds.copy_(torch.as_tensor(thresholds, dtype=self.thresholds.dtype))

    @torch.no_grad()
    def propagate(self, embeddings, coordinates):
        """-> (scales [S, N, in_dim + 1]: A^^s [X || 1], raw protein values [N, proteins], adjacency A): the
        slide's graph, independent of the fold (standardisation is applied in encode)."""
        x = embeddings.float()
        adjacency = grid_graph(coordinates, self.patch_size)
        scale = (adjacency.crow_indices().diff() + 1).float().rsqrt()[:, None]  # D~^-1/2 (degree with the self loop)
        h = torch.cat([x[:, :self.in_dim], x.new_ones(len(x), 1)], 1)
        # Each kept scale is written into one preallocated stack (torch.stack of a list would hold it twice).
        kept = h.new_empty(len(self.scales), *h.shape)
        for step in range(max(self.scales) + 1):
            if step in self.scales:
                kept[self.scales.index(step)] = h
            if step < max(self.scales):
                h = scale * (adjacency @ (scale * h) + scale * h)
        return kept, x[:, self.in_dim:], adjacency

    def memberships(self, proteins):
        """[N, proteins + 1]: S_vk per protein, then none_v."""
        z = (proteins - self.standardise.input_mean[self.in_dim:]) / self.standardise.input_std[self.in_dim:]
        s = torch.sigmoid((z - self.thresholds) / self.tau)
        return torch.cat([s, torch.prod(1 - s, 1, keepdim=True)], 1)

    def encode(self, graph):
        """-> (slide logits [2], patch features Z [N, dim], patch ROI scores [N], memberships M [N, K])."""
        scales, proteins, adjacency = graph
        mean, std = self.standardise.input_mean[:self.in_dim], self.standardise.input_std[:self.in_dim]
        summed = torch.einsum("s,snd->nd", self.gamma, scales)  # sum_s gamma_s A^^s [X || 1], [N, in_dim + 1]
        filtered = (summed[:, :-1] - mean * summed[:, -1:]) / std  # = sum_s gamma_s A^^s X~ (standardising is linear)
        z = self.input(filtered)
        with torch.no_grad():
            m = self.memberships(proteins)
            mix = m.T @ (adjacency @ m)
            mix = mix / mix.sum(1, keepdim=True).clamp_min(1e-12)
        e = self.attention(z)  # [N, 1]
        a = (e + torch.log(m + 1e-30)).softmax(0)  # [N, K]: attention within each group
        mu = a.T @ z
        sd = (a.T @ (z * z) - mu * mu).clamp_min(1e-8).sqrt()
        r = torch.cat([mu, sd], 1)  # [K, 2 dim]
        absent = m.sum(0) < 1
        b = self.group_attention(r).squeeze(-1).masked_fill(absent, -torch.inf).softmax(0)
        q = self.mixing(mix.flatten())
        logits = self.classifier(self.rho(torch.cat([b @ r, q])))
        return logits, z, a @ b, m

    def predict(self, graph):
        """Slide logits [2] from the graph."""
        return self.encode(graph)[0]

    def forward(self, embeddings=None, coordinates=None, label=None, graph=None):
        """embeddings [N, in_dim + proteins], coordinates [N, 2] -> slide probability of class 1, or
        (probability, loss) with a label. graph: propagate's output, if already computed (read-once rotation:
        one propagation per slide shared by every fold model)."""
        logits = self.predict(graph if graph is not None else self.propagate(embeddings, coordinates))
        prob = logits.softmax(-1)[1]
        if label is None:
            return prob
        return prob, self.loss(logits[None], label.long().view(1))

    @torch.no_grad()
    def patch_scores(self, embeddings=None, coordinates=None, graph=None):
        """Each patch's sum_k b_k a_vk [N] (the QuPath ROIs)."""
        return self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))[2]

    @torch.no_grad()
    def diagnostics(self, embeddings=None, coordinates=None, graph=None):
        """attention_entropy / attention_max of the ROI scores, feature_rank of Z, groups per patch, none share,
        and the filter's gamma per scale."""
        _, z, w, m = self.encode(graph if graph is not None else self.propagate(embeddings, coordinates))
        return dict(attention_diagnostics(z, w), groups_per_patch=float(m[:, :-1].sum(1).mean()),
                    none_share=float(m[:, -1].mean()),
                    **{f"gamma_{s}": float(g) for s, g in zip(self.scales, self.gamma)})
