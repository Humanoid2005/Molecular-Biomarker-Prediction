import torch
import torch.nn as nn
from services.mil.model import Standardise, AdditiveAttention, attention_diagnostics


class ABMIL(nn.Module):
    """Attention-based deep MIL (Ilse, Tomczak & Welling, ICML 2018), its "attention" variant (not gated):

        h_n = ReLU(W x_n)                              (fc: Linear(in_dim, dim) -> ReLU -> Dropout)
        a_n = softmax_n(w^T tanh(V h_n))               (AdditiveAttention, attention_dim hidden units)
        z   = sum_n a_n h_n,  logits = Linear(dim, 2)(z)

    The paper's L = 500, D = 128 are the defaults. Loss: cross-entropy on the slide label; 2 logits and
    slide probability softmax[1], as for DTFD. Every patch is used in training and evaluation, as in the
    paper. Inputs are standardised with the training patches' statistics (set_standardisation).
    """

    def __init__(self, in_dim=384, dim=500, attention_dim=128, dropout=0.25):
        super().__init__()
        self.standardise = Standardise(in_dim)
        self.fc = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AdditiveAttention(dim, attention_dim)
        self.classifier = nn.Linear(dim, 2)
        self.loss = nn.CrossEntropyLoss()

    def set_standardisation(self, mean, std):
        self.standardise.set_standardisation(mean, std)

    def attend(self, embeddings):
        """-> (features h [N, dim], attention weights a [N], summing to 1)."""
        h = self.fc(self.standardise(embeddings))
        return h, self.attention(h).softmax(0)

    def forward(self, embeddings, coordinates=None, label=None, mix=None):
        """embeddings [N, in_dim] -> slide probability of class 1, or (probability, loss) with a label.
        coordinates and mix (DTFD's manifold-mixup partner) are accepted for the shared pipeline, unused."""
        h, a = self.attend(embeddings)
        logits = self.classifier(a @ h)
        prob = logits.softmax(-1)[1]
        if label is None:
            return prob
        return prob, self.loss(logits[None], label.long().view(1))

    @torch.no_grad()
    def patch_scores(self, embeddings, coordinates=None):
        """Each patch's attention weight [N] (the QuPath ROIs)."""
        return self.attend(embeddings)[1]

    @torch.no_grad()
    def diagnostics(self, embeddings):
        return attention_diagnostics(*self.attend(embeddings))
