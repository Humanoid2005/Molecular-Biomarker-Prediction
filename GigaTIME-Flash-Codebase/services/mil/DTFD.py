import torch
import torch.nn as nn
import torch.nn.functional as F
from services.mil.model import Encoder, Attention, Classifier


class DTFD(nn.Module):
    """DTFD-MIL with attention-feature distillation (AFS) and random pseudo-bags.

    Tier 1:  each pseudo-bag (a random subset of the slide's patches) -> Attention -> pooled feature F_m
             -> Classifier -> pseudo-bag logit, trained with the slide label.
    Tier 2:  the F_m of all pseudo-bags -> Attention -> Classifier -> slide logit.
    Loss:    mean BCE over pseudo-bags + BCE of the slide. The F_m are detached, so the first term
             trains the encoder and tier 1, the second only tier 2 (as in the official code).
    """

    def __init__(self, in_dim=42, dim=64, attn_dim=128, num_bags=4, train_patches=8000, attention_dropout=0.0):
        super().__init__()
        self.num_bags = num_bags
        self.train_patches = train_patches
        self.encoder = Encoder(in_dim)  # outputs 64 = dim
        # Tier-1 attention dropout (training only): on a GigaPath-flash DTFD checkpoint (same patients) attention
        # gave val AUC 0.643 vs 0.578 with uniform weights, but test 0.514 vs 0.538: what the attention singles
        # out (~10% of a bag's patches) was patient-specific.
        self.tier1_attention = Attention(dim, attn_dim, attention_dropout)
        self.tier1_classifier = Classifier(dim)
        # Tier 2 learns from one example per slide (~300), on bag features from an encoder
        # that is fitting those same slides, so they are cleaner in training than on unseen slides.
        # The encoder and tier 1 get num_bags examples per slide, regularised by the random pseudo-bags
        # and the random training patches.
        self.tier2_dropout = nn.Dropout(0.5)
        self.tier2_attention = Attention(dim, attn_dim)
        self.tier2_classifier = Classifier(dim)

    def set_standardisation(self, mean, std):
        self.encoder.set_standardisation(mean, std)

    def pseudo_bags(self, n, device):
        """Equal-sized random subsets of the patches: new ones every training step (augmentation), fixed
        ones in evaluation."""
        generator = None if self.training else torch.Generator().manual_seed(42)
        order = torch.randperm(n, generator=generator).to(device)
        return list(torch.chunk(order, min(self.num_bags, n)))

    def tiers(self, embeddings):
        """Encoded patches -> (pseudo-bag logits, slide logit, bags, tier-1 attention, tier-2 attention)."""
        bags = self.pseudo_bags(len(embeddings), embeddings.device)
        features, attention = [], []
        for bag in bags:
            feature, a = self.tier1_attention(embeddings[bag])
            features.append(feature)
            attention.append(a)
        features = torch.stack(features)
        slide_feature, b = self.tier2_attention(self.tier2_dropout(features.detach()))
        return self.tier1_classifier(features).view(-1), self.tier2_classifier(slide_feature), bags, attention, b

    def forward(self, embeddings, coordinates, label=None):
        """embeddings [N, 16, 16, in_dim], coordinates [N, 2] -> slide logit [1], or (logit, loss) with a label.

        Training only: a fresh random train_patches of the slide's patches every step (0 = all), so a slide
        is never shown with the same patches twice and cannot be memorised by them."""
        if self.training and self.train_patches and len(embeddings) > self.train_patches:
            embeddings = embeddings[torch.randperm(len(embeddings), device=embeddings.device)[:self.train_patches]]
        tier1_logits, logit, *_ = self.tiers(self.encoder(embeddings))
        if label is None:
            return logit
        label = label.float().view(1)
        loss1 = F.binary_cross_entropy_with_logits(tier1_logits, label.expand_as(tier1_logits))
        loss2 = F.binary_cross_entropy_with_logits(logit, label)
        return logit, loss1 + loss2

    @torch.no_grad()
    def patch_scores(self, embeddings, coordinates):
        """Each patch's weight in the slide feature [N]: its tier-1 attention in its pseudo-bag times the
        tier-2 attention on that bag."""
        features = self.encoder(embeddings)
        _, _, bags, attention, b = self.tiers(features)
        scores = torch.zeros(len(features), device=features.device)
        for bag, a, weight in zip(bags, attention, b):
            scores[bag] = a * weight
        return scores
