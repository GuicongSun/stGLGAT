"""Approximate MURA global tensor self-representation, between GAT layers.

Three-operator splitting: robust smooth self-expression + rotated tensor
nuclear norm + row-simplex constraint. Finite iterations approximate the
paper's global objective, not its ADMM implementation. Top-k is applied only
when exporting sparse graphs. No local manifold refinement is included.
"""
import numpy as np
import scipy.sparse as sp


def learn_local_graphs(features, k=7):
    """Adaptive-neighbor manifold graph (MURA Eq.27), not binary KNN.

    Search all nodes by squared embedding distance. Normalize the positive
    distance gaps to neighbor k+1; equal-distance ties use uniform weights.
    """
    graphs = []
    for embedding in features:
        h = np.asarray(embedding, dtype=np.float32)
        n = len(h)
        if not 1 <= k < n or not np.isfinite(h).all():
            raise ValueError('Require finite features and 1 <= local k < N')
        norm = (h*h).sum(1)
        all_ids, all_weights = [], []
        for start in range(0, n, 256):
            stop = min(start+256, n)
            distance = np.maximum(norm[start:stop, None] + norm[None, :] - 2*h[start:stop] @ h.T, 0)
            distance[np.arange(stop-start), np.arange(start, stop)] = np.inf
            # Stable order makes tied neighbors deterministic.
            ids = np.argsort(distance, axis=1, kind='stable')[:, :min(k+1, n-1)]
            d = np.take_along_axis(distance, ids, axis=1)
            if k == n-1:
                boundary = d[:, -1:] + np.maximum(d[:, -1:], 1.)*1e-6
            else:
                boundary = d[:, k:k+1]
            gap = np.maximum(boundary-d[:, :k], 0)
            total = gap.sum(1, keepdims=True)
            weight = np.divide(gap, total, out=np.full_like(gap, 1./k), where=total > 1e-12)
            all_ids.append(ids[:, :k])
            all_weights.append(weight)
        a = sp.csr_matrix((np.concatenate(all_weights).ravel(),
                          (np.repeat(np.arange(n), k), np.concatenate(all_ids).ravel())), shape=(n, n))
        a = ((a+a.T)*.5).tocsr()
        a.setdiag(1.)
        a.eliminate_zeros()
        graphs.append(a)
    return graphs


def combine_global_local(global_graphs, local_graphs, alpha=0.5):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('Global/local alpha must be in [0, 1]')
    if len(global_graphs) != len(local_graphs):
        raise ValueError('Global and local view counts must match')
    graphs = []
    for global_graph, local_graph in zip(global_graphs, local_graphs):
        a = (alpha*global_graph + (1-alpha)*local_graph).tocsr()
        a.eliminate_zeros()
        a.setdiag(1.)
        graphs.append(a)
    return graphs


def simplex_rows(matrix):
    """Project rows onto the probability simplex with a forbidden diagonal."""
    n = len(matrix)
    if n < 2:
        raise ValueError('Tensor graph learning requires at least two nodes')
    result = np.empty_like(matrix)
    # Limit temporary sorting memory.
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        block = matrix[start:stop].copy()
        block[np.arange(stop-start), np.arange(start, stop)] = -np.inf
        ordered = np.sort(block, axis=1)[:, ::-1][:, :n-1]
        cumulative = np.cumsum(ordered, axis=1) - 1
        ranks = np.arange(1, n, dtype=matrix.dtype)
        active = ordered - cumulative / ranks > 0
        rho = active.sum(1) - 1
        threshold = cumulative[np.arange(stop-start), rho] / (rho+1)
        result[start:stop] = np.maximum(block - threshold[:, None], 0)
    return result


def tensor_shrink(graphs, threshold):
    """Stack V x N x N -> N x V x N, FFT along final N axis.

    Batched frontal slices are N x V (not independent per-view N x N SVD).
    """
    rotated = graphs.transpose(1, 0, 2)
    frequency = np.fft.rfft(rotated, axis=2)
    for start in range(0, frequency.shape[2], 64):
        stop = min(start+64, frequency.shape[2])
        batch = frequency[:, :, start:stop].transpose(2, 0, 1)
        u, singular, vh = np.linalg.svd(batch, full_matrices=False)
        batch = (u * np.maximum(singular-threshold, 0)[:, None, :]) @ vh
        frequency[:, :, start:stop] = batch.transpose(1, 2, 0)
    return np.fft.irfft(frequency, n=graphs.shape[1], axis=2).transpose(1, 0, 2).astype(np.float32)


def learn_global_graphs(features, original_graphs, k=7, iterations=5, rank_weight=0.1):
    """Return three sparse weighted graphs from detached first-layer features.

    Minimize sum_i sqrt(||H_i-(S H)_i||^2+eps^2) + rank_weight*TNN(S),
    under row-simplex and zero-diagonal constraints. Row convention matches
    this project's A[receiver,sender]. A common normalization of all H values
    stabilizes the numerical solver; neural features are left unchanged.
    """
    n = len(features[0])
    if len(features) != 3 or not 1 <= k < n or iterations < 1 or rank_weight < 0:
        raise ValueError('Require three views, 1 <= k < N, iterations >= 1 and nonnegative rank_weight')
    h = [np.asarray(v, dtype=np.float32) for v in features]
    if any(v.ndim != 2 or len(v) != n or not np.isfinite(v).all() for v in h):
        raise ValueError('First-layer features must be finite aligned matrices')
    h = [v / max(float(np.linalg.norm(v, axis=1).mean()), 1e-6) for v in h]
    initial = []
    for graph in original_graphs:
        a = sp.csr_matrix(graph).toarray().astype(np.float32)
        np.fill_diagonal(a, 0)
        a /= np.maximum(a.sum(1, keepdims=True), 1e-8)
        initial.append(simplex_rows(a))
    z = np.stack(initial)
    eps = 0.1
    # Gradient Lipschitz bound for the smoothed robust self-expression term.
    lipschitz = max(float(np.linalg.norm(v.T @ v, ord=2)) for v in h) / eps
    step = 1 / max(lipschitz, 1e-6)
    for _ in range(iterations):
        x = np.stack([simplex_rows(v) for v in z])
        gradient = []
        for s, v in zip(x, h):
            residual = s @ v - v
            gradient.append((residual / np.sqrt((residual**2).sum(1, keepdims=True)+eps**2)) @ v.T)
        # FFT is unnormalized: N multiplier corresponds to the sum-of-frequency
        # nuclear norm convention used in the paper (rather than its average).
        y = tensor_shrink(2*x-z-step*np.stack(gradient), step*rank_weight*n)
        z += y-x
    graphs = []
    for s in z:
        s = simplex_rows(s)
        ids = np.argpartition(-s, k-1, axis=1)[:, :k]
        weights = np.take_along_axis(s, ids, axis=1)
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-8)
        a = sp.csr_matrix((weights.ravel(), (np.repeat(np.arange(n), k), ids.ravel())), shape=(n,n))
        a.eliminate_zeros()
        # Symmetric union averaging; add self loops only for message passing.
        a = ((a+a.T)*0.5).tocsr()
        a.setdiag(1.)
        graphs.append(a)
    return graphs
