"""PyTorch logistic regression for the two headline tasks.

Scikit-learn supplies TF-IDF features only. PyTorch computes logits, loss and
gradients. SciPy's L-BFGS solver updates the coefficients of each independent fit.
"""
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F


def sparse_tensor(matrix):
    coo = matrix.tocoo()
    indices = torch.as_tensor(np.stack([coo.row, coo.col]), dtype=torch.long)
    values = torch.as_tensor(coo.data, dtype=torch.float64)
    return torch.sparse_coo_tensor(indices, values, coo.shape, check_invariants=True).coalesce()


class LinearModel(nn.Module):
    """A multinomial sector model and independent binary risk models."""

    def __init__(self, n_features, n_sectors, n_risks):
        super().__init__()
        self.sector = nn.Linear(n_features, n_sectors, dtype=torch.float64)
        self.risk = nn.Linear(n_features, n_risks, dtype=torch.float64)

    def forward(self, x):
        return self.sector(x), self.risk(x)

    @torch.no_grad()
    def probabilities(self, matrix):
        s, r = self(sparse_tensor(matrix))
        return s.softmax(1).numpy(), r.sigmoid().numpy()

    def fit(self, x, targets, c):
        # Each binary fit has its own class weights and convergence criterion.
        sector, risks = targets
        sw, sb = fit_head(x, sector, c, self.sector.out_features)
        pieces = [fit_head(x, y, c, 1) for y in risks.T]
        with torch.no_grad():
            self.sector.weight.copy_(sw)
            self.sector.bias.copy_(sb)
            self.risk.weight.copy_(torch.cat([w for w, _ in pieces]))
            self.risk.bias.copy_(torch.cat([b for _, b in pieces]))
        return self


def fit_head(x, labels, c, width):
    """Fit with balanced example weights, L2 penalty and an unpenalized bias."""
    y = torch.as_tensor(labels, dtype=torch.long)
    n = len(y)
    counts = y.bincount(minlength=max(2, width))
    if counts.min().item() == 0:
        raise ValueError("Training data must contain every class.")
    weights = n / (len(counts) * counts[y].double())

    def objective(flat):
        params = torch.from_numpy(flat).requires_grad_()
        packed = params.view(-1, width)
        logits = torch.sparse.mm(x, packed[:-1]) + packed[-1]
        if width == 1:
            loss = F.binary_cross_entropy_with_logits(logits[:, 0], y.double(), reduction="none")
        else:
            loss = F.cross_entropy(logits, y, reduction="none")
        value = (weights @ loss + packed[:-1].square().sum() / (2 * c)) / n
        gradient, = torch.autograd.grad(value, params)
        return value.item(), gradient.numpy()

    result = minimize(
        objective, np.zeros((x.shape[1] + 1) * width), jac=True, method="L-BFGS-B",
        options={"maxiter": 500, "gtol": 1e-4, "ftol": 64 * np.finfo(float).eps},
    )
    if not result.success:
        raise RuntimeError(f"Logistic regression failed to converge: {result.message}")
    packed = torch.from_numpy(result.x).view(-1, width)
    return packed[:-1].T, packed[-1]
