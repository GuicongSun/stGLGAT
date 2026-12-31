"""Direct ordinary KNN graphs: A[receiver, sender], without hyperedge expansion."""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors


def knn_graph(features, k=7, metric='euclidean'):
    features = np.asarray(features, dtype=np.float32)
    n = len(features)
    if features.ndim != 2 or not np.isfinite(features).all() or not 1 <= k < n:
        raise ValueError('Require finite 2D features and 1 <= k < n_nodes')
    if metric == 'pearson':
        features = features-features.mean(axis=1, keepdims=True)
        metric = 'cosine'
    candidates = NearestNeighbors(n_neighbors=k+1, metric=metric, n_jobs=1).fit(features)
    ids = candidates.kneighbors(features, return_distance=False)
    neighbors = np.stack([row[row != center][:k] for center, row in enumerate(ids)])
    adjacency = sp.csr_matrix((np.ones(n*k, dtype=np.float32),
        (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n,n))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.setdiag(1.)
    adjacency.sort_indices()
    return adjacency


def build_graphs(expression, spatial, image_features, k=7, spatial_k=7):
    if not len(expression) == len(spatial) == len(image_features):
        raise ValueError('All graph views must have the same node order and count')
    return dict(spatial=knn_graph(spatial, spatial_k, 'euclidean'),
                expression=knn_graph(expression, k, 'cosine'),
                image=knn_graph(image_features, k, 'pearson'))


def pair_masks(adjacency):
    positive = (adjacency.toarray() > 0).astype(np.float32)
    return positive, 1.-positive


def _tensor(matrix):
    matrix = matrix.tocoo()
    return torch.sparse_coo_tensor(torch.from_numpy(np.vstack((matrix.row,matrix.col)).astype(np.int64)),
        torch.from_numpy(matrix.data.astype(np.float32)), matrix.shape).coalesce()


class OrdinaryGraph:
    def __init__(self, adjacency):
        adjacency = sp.csr_matrix(adjacency, dtype=np.float32).copy()
        adjacency.sum_duplicates(); adjacency.eliminate_zeros()
        if adjacency.shape[0] != adjacency.shape[1] or not np.isfinite(adjacency.data).all() or (adjacency.data < 0).any():
            raise ValueError('Ordinary adjacency must be square, finite and nonnegative')
        self.shape = adjacency.shape
        self.adjacency = _tensor(adjacency)
        degree = np.asarray(adjacency.sum(1)).ravel()
        inv = np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)
        self.normalized = _tensor(sp.diags(inv) @ adjacency)

    @property
    def edge_index(self):
        return self.adjacency.indices().flip(0).contiguous()  # source, target

    def propagate(self, x):
        return torch.sparse.mm(self.normalized, x)

    def mask_edges(self, ratio=0.4):
        """Drop floor(ratio * nonself undirected pairs), preserving self loops.

        Both directions of each pair share a gate; retained edge weights and
        the original graph are unchanged. This is graph masking, not X masking.
        """
        if not 0 <= ratio <= 1:
            raise ValueError('Edge mask ratio must be in [0, 1]')
        row, col = self.adjacency.indices()
        nonself = row != col
        slots = torch.nonzero(nonself, as_tuple=False).flatten()
        pairs = torch.stack((torch.minimum(row[slots], col[slots]),
                             torch.maximum(row[slots], col[slots])), dim=1)
        unique, inverse = torch.unique(pairs, dim=0, return_inverse=True)
        pair_gate = torch.ones(len(unique), dtype=torch.bool, device=row.device)
        selected = torch.randperm(len(unique), device=row.device)[:int(ratio*len(unique))]
        pair_gate[selected] = False
        keep = torch.ones_like(row, dtype=torch.bool)
        keep[slots] = pair_gate[inverse]
        graph = object.__new__(type(self))
        graph.shape = self.shape
        graph.adjacency = torch.sparse_coo_tensor(self.adjacency.indices()[:, keep],
            self.adjacency.values()[keep], self.shape).coalesce()
        degree = torch.sparse.mm(graph.adjacency,
            graph.adjacency.values().new_ones((self.shape[0], 1))).flatten()
        graph.normalized = torch.sparse_coo_tensor(graph.adjacency.indices(),
            graph.adjacency.values()/degree[graph.adjacency.indices()[0]].clamp_min(1e-12),
            self.shape).coalesce()
        return graph

    def to(self, device):
        graph = object.__new__(type(self))
        graph.shape = self.shape
        graph.adjacency = self.adjacency.to(device)
        graph.normalized = self.normalized.to(device)
        return graph

    def cuda(self, device=None):
        return self.to(torch.device('cuda' if device is None else device))
