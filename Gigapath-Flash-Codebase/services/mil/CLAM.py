import torch
import torch.nn as nn
from services.mil.model import Standardise, AdditiveAttention, attention_diagnostics


class CLAM(nn.Module):
    """CLAM-SB (Lu et al., Nature Biomedical Engineering 2021; github.com/mahmoodlab/CLAM, models/model_clam.py
    CLAM_SB) with the non-gated attention net (Attn_Net, gate=False):

        h_n = fc(x_n)                                   (Linear(in_dim, dim) -> ReLU -> Dropout)
        a_n = softmax_n(Attn_Net(h_n))                  (Linear(dim, attention_dim) -> Tanh -> Dropout -> Linear(., 1))
        z   = sum_n a_n h_n,  bag logits = Linear(dim, 2)(z)

    Instance-level clustering (training only, CLAM's inst_eval): one instance classifier Linear(dim, 2) per
    class. For the slide's class, the k_sample patches with the highest attention get pseudo-label 1 and the
    k_sample with the lowest get 0, and that class's instance classifier is trained on them. Binary task, so
    subtyping=False as in CLAM: the other class's classifier gets no out-of-class loss.

        loss = bag_weight * CE(bag logits, label) + (1 - bag_weight) * CE(instance logits, pseudo-labels)

    Official defaults: size "small" = [L, 512, 256] (dim, attention_dim), dropout 0.25, k_sample 8,
    bag_weight 0.7. Instance loss: CE, CLAM's `--inst_loss ce` (its default is a smooth top-1 SVM from the
    external topk package). Every patch is used, as in CLAM. Inputs are standardised (set_standardisation).
    """

    def __init__(self, in_dim=384, dim=512, attention_dim=256, dropout=0.25, k_sample=8, bag_weight=0.7):
        super().__init__()
        self.k_sample = k_sample
        self.bag_weight = bag_weight
        self.standardise = Standardise(in_dim)
        self.fc = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AdditiveAttention(dim, attention_dim, dropout)
        self.classifier = nn.Linear(dim, 2)
        self.instance_classifiers = nn.ModuleList(nn.Linear(dim, 2) for _ in range(2))
        self.loss = nn.CrossEntropyLoss()

    def set_standardisation(self, mean, std):
        self.standardise.set_standardisation(mean, std)

    def attend(self, embeddings):
        """-> (features h [N, dim], attention weights a [N], summing to 1)."""
        h = self.fc(self.standardise(embeddings))
        return h, self.attention(h).softmax(0)

    def instance_loss(self, h, a, label):
        """CLAM's inst_eval for the slide's class: top-k attended patches -> 1, bottom-k -> 0."""
        k = min(self.k_sample, len(a) // 2)
        top, bottom = a.topk(k).indices, (-a).topk(k).indices
        targets = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
        logits = self.instance_classifiers[label](h[torch.cat([top, bottom])])
        return self.loss(logits, targets)

    def forward(self, embeddings, coordinates=None, label=None, mix=None):
        """embeddings [N, in_dim] -> slide probability of class 1, or (probability, loss) with a label.
        coordinates and mix (DTFD's manifold-mixup partner) are accepted for the shared pipeline, unused."""
        h, a = self.attend(embeddings)
        logits = self.classifier(a @ h)
        prob = logits.softmax(-1)[1]
        if label is None:
            return prob
        label = label.long().view(1)
        loss = self.loss(logits[None], label)
        if self.training:
            loss = self.bag_weight * loss + (1 - self.bag_weight) * self.instance_loss(h, a, int(label))
        return prob, loss

    @torch.no_grad()
    def patch_scores(self, embeddings, coordinates=None):
        """Each patch's attention weight [N] (the QuPath ROIs)."""
        return self.attend(embeddings)[1]

    @torch.no_grad()
    def diagnostics(self, embeddings):
        return attention_diagnostics(*self.attend(embeddings))
