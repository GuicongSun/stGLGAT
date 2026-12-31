import torch
import torch.nn
from utils import cosine_similarity
import numpy as np


class NB(object):
    def __init__(self, theta=None, scale_factor=1.0):
        super(NB, self).__init__()
        self.eps = 1e-10
        self.scale_factor = scale_factor
        self.theta = theta

    def loss(self, y_true, y_pred, mean=True):
        y_pred = y_pred * self.scale_factor
        theta = torch.minimum(self.theta, torch.tensor(1e6)) # type: ignore
        t1 = torch.lgamma(theta + self.eps) + torch.lgamma(y_true + 1.0) - torch.lgamma(y_true + theta + self.eps)
        t2 = (theta + y_true) * torch.log(1.0 + (y_pred / (theta + self.eps))) + (
                y_true * (torch.log(theta + self.eps) - torch.log(y_pred + self.eps)))
        final = t1 + t2
        final = torch.where(torch.isnan(final), torch.zeros_like(final) + np.inf, final)
        if mean:
            final = torch.mean(final)
        return final



def pair_smooth_loss(emb, adjacency):
    """stHGNN pair smoothing: sum A_ij ||z_i-z_j||^2 / sum A_ij.

    Use weighted symmetric H_spatial @ H_spatial.T, including self loops,
    per paper equations (10)-(11). A @ Z avoids a dense N x N Gram.
    """
    adjacency = adjacency.to(device=emb.device, dtype=emb.dtype)
    squared_norm = emb.square().sum(dim=1)
    if adjacency.layout == torch.sparse_coo:
        degree = torch.sparse.sum(adjacency, dim=1).to_dense()
        aggregated = torch.sparse.mm(adjacency, emb)
    else:
        degree = adjacency.sum(dim=1)
        aggregated = adjacency @ emb
    numerator = 2 * (degree * squared_norm).sum() - 2 * (emb * aggregated).sum()
    return numerator / degree.sum().clamp_min(1)


def smoothing_coefficient(epoch, weight=0.1, warmup_epochs=30):
    """Match stHGNN's linear warmup; zero warmup enables full weight at once."""
    return weight * min(epoch / warmup_epochs, 1.0) if warmup_epochs else weight


def regularization_loss(emb, graph_nei_sadj, graph_neg_sadj,graph_nei_madj, graph_neg_madj):
    mat = torch.sigmoid(cosine_similarity(emb))  # .cpu()
    sadj_neigh_loss = torch.mul(graph_nei_sadj, torch.log(mat)).mean() 
    sadj_neg_loss = torch.mul(graph_neg_sadj, torch.log(1 - mat)).mean() 
    sadj_pair_loss = -(sadj_neigh_loss + sadj_neg_loss) / 2 
    madj_neigh_loss = torch.mul(graph_nei_madj, torch.log(mat)).mean() 
    madj_neg_loss = torch.mul(graph_neg_madj, torch.log(1 - mat)).mean() 
    madj_pair_loss = -(madj_neigh_loss + madj_neg_loss) / 2 
    regularization_loss= sadj_pair_loss + madj_pair_loss
    return regularization_loss

