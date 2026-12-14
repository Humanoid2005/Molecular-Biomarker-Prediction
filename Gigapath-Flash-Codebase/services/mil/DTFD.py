import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from services.mil.model import Encoder, AttentionPool


class DTFD(nn.Module):
    """DTFD-MIL with attention-feature distillation (AFS) and random pseudo-bags.

    Tier 1:  each pseudo-bag (a random subset of the slide's patches) -> AttentionPool -> pooled feature
             F_m -> Linear -> 2 class logits, trained with the slide label.
    Tier 2:  the F_m of all pseudo-bags -> AttentionPool -> Linear -> 2 slide class logits.
    Loss:    nn.CrossEntropyLoss with label_smoothing (target [1, 0] -> [1 - s/2, s/2]): mean over
             pseudo-bags + slide. The F_m are detached, so the first term trains the encoder and tier 1,
             the second only tier 2 (as in the official code).

    Training only, two additions against small, imbalanced data:
    - Manifold mixup (mixup_alpha > 0): given a second slide, lambda ~ Beta(alpha, alpha), the encoded
      patches of both slides are interpolated, H = lerp(H_a, H_b, lambda) (equal-sized random subsets),
      and so are their one-hot targets.
    - Asymmetric tier-1 loss (asl_threshold > 0): a positive slide may have pseudo-bags without positive
      patches, so a pseudo-bag of a positive slide whose p(class 1) is below asl_threshold gets no loss.
      The slide's highest-scoring pseudo-bag is always kept (a positive slide has at least one positive bag).
    """

    def __init__(self, in_dim=384, dim=128, num_bags=4, train_patches=8000, dropout=0.5, label_smoothing=0.1,
                 mixup_alpha=0.4, asl_threshold=0.2, attention_dropout=0.5):
        super().__init__()
        self.num_bags = num_bags
        self.train_patches = train_patches
        self.asl_threshold = asl_threshold
        self.beta = torch.distributions.Beta(mixup_alpha, mixup_alpha) if mixup_alpha > 0 else None
        # Dropout (rate `dropout`, training only): AlphaDropout on the encoder's SELU output, nn.Dropout on tier
        # 2's input and before both classifiers.
        self.encoder = Encoder(in_dim, dim, dropout)
        # Tier-1 attention dropout (attention_dropout, training only): on the fold-0 checkpoint attention gave
        # val AUC 0.643 vs 0.578 with uniform weights, but test 0.514 vs 0.538 (weight-space-trials/
        # failure_analysis.py): what the attention singles out (~10% of a bag's patches) is patient-specific.
        self.tier1_attention = AttentionPool(dim, attention_dropout)
        self.tier1_classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))
        self.tier2_dropout = nn.Dropout(dropout)
        self.tier2_attention = AttentionPool(dim)
        self.tier2_classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))
        self.loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.tier1_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")

    def set_standardisation(self, mean, std):
        self.encoder.set_standardisation(mean, std)

    def patch_order(self, n, device):
        """Training: a fresh random train_patches of the patches (0 = all) every step, so a slide is never
        shown with the same patches twice. Evaluation: all patches in a fixed random order."""
        if self.training:
            order = torch.randperm(n, device=device)
            return order[:self.train_patches] if self.train_patches else order
        return torch.randperm(n, generator=torch.Generator().manual_seed(42)).to(device)

    def encode(self, embeddings):
        """Patches -> (encoded patches in patch_order [n, dim], patch order)."""
        order = self.patch_order(len(embeddings), embeddings.device)
        return self.encoder(embeddings[order]), order

    def tiers(self, h):
        """Encoded patches -> (pseudo-bag logits [M, 2], slide logits [2], tier-1 attention, tier-2
        attention, (tier-1 null weights [M], tier-2 null weight)). The pseudo-bags are consecutive views
        (tensor_split) of the shuffled patches."""
        bags = h.tensor_split(min(self.num_bags, len(h)))
        features, attention, null = zip(*(self.tier1_attention(bag) for bag in bags))
        features = torch.stack(features)
        slide_feature, b, b_null = self.tier2_attention(self.tier2_dropout(features.detach()))
        return (self.tier1_classifier(features), self.tier2_classifier(slide_feature), attention, b,
                (torch.stack(null), b_null))

    def forward(self, embeddings, coordinates, label=None, mix=None):
        """embeddings [N, in_dim], coordinates [N, 2] -> slide probability of class 1, or (probability,
        loss) with a label. mix: (embeddings, label) of a second slide for manifold mixup (training only)."""
        h, _ = self.encode(embeddings)
        if label is not None:
            target = F.one_hot(label.long().view(()), 2).float()
            if mix is not None and self.training and self.beta is not None:
                h_b, _ = self.encode(mix[0])
                n = min(len(h), len(h_b))  # both already in random order
                lam = self.beta.sample().to(h.device)
                h = torch.lerp(h[:n], h_b[:n], lam)
                target = torch.lerp(target, F.one_hot(mix[1].long().view(()), 2).float(), lam)
        tier1_logits, logits, *_ = self.tiers(h)
        prob = logits.softmax(-1)[1]
        if label is None:
            return prob
        tier1_loss = self.tier1_loss(tier1_logits, target.expand_as(tier1_logits))
        if self.training and self.asl_threshold > 0 and target[1] > 0.5:
            p1 = tier1_logits.detach().softmax(-1)[:, 1]
            tier1_loss = torch.where((p1 < self.asl_threshold) & (p1 < p1.max()), 0.0, tier1_loss)
        loss = tier1_loss.mean() + self.loss(logits[None], target[None])
        return prob, loss

    @torch.no_grad()
    def patch_scores(self, embeddings, coordinates):
        """Each patch's weight in the slide feature [N]: its tier-1 attention in its pseudo-bag times the
        tier-2 attention on that bag."""
        h, order = self.encode(embeddings)
        _, _, attention, b, _ = self.tiers(h)
        scores = torch.empty(len(embeddings), device=embeddings.device)
        scores[order] = torch.cat([a * w for a, w in zip(attention, b)])
        return scores

    @torch.no_grad()
    def diagnostics(self, embeddings):
        """Where a slide's representation may be collapsing (logged per epoch on the val slides):
        - tier1/tier2_entropy: attention entropy over patches + null slot (torch.special.entr), divided by
          its maximum log(n + 1): 1 = uniform, near 0 = all weight on one patch (memorising).
        - tier1/tier2_null: weight on the null slot (tier 1: mean over pseudo-bags).
        - feature_rank: effective rank of the centred encoded patches, exp(entropy of the normalised
          singular values from torch.linalg.svdvals); at most dim, falling = the encoder discards directions."""
        h, _ = self.encode(embeddings)
        _, _, attention, b, (null, b_null) = self.tiers(h)
        entropy = lambda w, z: float((torch.special.entr(w).sum() + torch.special.entr(z)) / math.log(len(w) + 1))
        s = torch.linalg.svdvals(h - h.mean(0))
        p = s / s.sum().clamp_min(1e-12)
        return dict(tier1_entropy=sum(entropy(a, z) for a, z in zip(attention, null)) / len(attention),
                    tier2_entropy=entropy(b, b_null), tier1_null=float(null.mean()), tier2_null=float(b_null),
                    feature_rank=float(torch.exp(torch.special.entr(p).sum())))
