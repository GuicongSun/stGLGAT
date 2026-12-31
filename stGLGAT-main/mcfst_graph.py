"""Spatial enhancement and sparse-support SRL adapted from MCFST dataProcess.py."""
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _zscore(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return np.divide(x-mean, std, out=np.zeros_like(x), where=std > 0)


def enhanced_expression(counts, coordinates, neighbors=5, contribution=0.2):
    """Return [sqrt(.8)*z(X), sqrt(.2)*z(WX)] and reciprocal-distance W."""
    x = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    x = np.asarray(x, dtype=np.float64).copy()
    coordinates = np.asarray(coordinates, dtype=np.float64)
    n = len(x)
    if x.ndim != 2 or coordinates.shape != (n, 2) or n < 2:
        raise ValueError('Enhanced expression needs aligned N-by-G counts and N-by-2 coordinates')
    if not np.isfinite(x).all() or (x < 0).any() or not np.isfinite(coordinates).all():
        raise ValueError('Enhanced expression requires finite nonnegative counts and finite coordinates')
    if not 0 <= contribution <= 1 or not 1 <= neighbors < n:
        raise ValueError('Require contribution in [0,1] and 1 <= neighbors < n')
    # Scanpy normalize_total default target: median positive library size.
    library = x.sum(axis=1)
    target = float(np.median(library[library > 0])) if (library > 0).any() else 1.
    x *= np.divide(target, library, out=np.zeros_like(library), where=library > 0)[:, None]
    distances, indices = NearestNeighbors(n_neighbors=neighbors+1, algorithm='ball_tree').fit(
        coordinates).kneighbors(coordinates)
    rows, cols, values = [], [], []
    for center in range(n):
        keep = indices[center] != center
        members, distance = indices[center][keep][:neighbors], distances[center][keep][:neighbors]
        # Duplicate coordinates: distribute mass across the zero-distance ties.
        if (distance == 0).any():
            weights = (distance == 0).astype(np.float64)
        else:
            weights = 1. / distance
        weights /= weights.sum()
        rows.extend([center]*len(members)); cols.extend(members.tolist()); values.extend(weights.tolist())
    spatial_weights = sp.csr_matrix((values, (rows, cols)), shape=(n, n))
    neighborhood = spatial_weights @ x
    enhanced = np.concatenate((np.sqrt(1-contribution)*_zscore(x),
                               np.sqrt(contribution)*_zscore(neighborhood)), axis=1)
    return enhanced, spatial_weights


def cosine_initialization(features, neighbors=5, block_size=256):
    """MCFST cosine top-(neighbors+1), including self, without a dense NxN copy."""
    x = np.asarray(features, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
    n = len(x)
    rows, cols, values = [], [], []
    for start in range(0, n, block_size):
        similarity = x[start:start+block_size] @ x.T
        indices = np.argsort(-similarity, axis=1, kind='stable')[:, :min(neighbors+1, n)]
        for offset, members in enumerate(indices):
            rows.extend([start+offset]*len(members)); cols.extend(members.tolist())
            values.extend(similarity[offset, members].tolist())
    result = sp.csr_matrix((values, (rows, cols)), shape=(n, n))
    result.eliminate_zeros()
    return result


def sparse_self_representation(features, initial, alpha=1., beta=1., epochs=100, tolerance=1e-2):
    """MCFST multiplicative update, evaluated only on its fixed nonzero support.

    Multiplication by C in the original update never creates a new nonzero slot.
    Using (X.T X) C = X.T (X C) avoids an N-cubed dense matrix product.
    features is N-by-d (the transpose of reference input x).
    """
    y = np.asarray(features, dtype=np.float64)
    w = sp.csr_matrix(initial, dtype=np.float64).copy()
    w.sum_duplicates(); w.sort_indices(); w.eliminate_zeros()
    if w.shape != (len(y), len(y)) or not np.isfinite(y).all() or not np.isfinite(w.data).all():
        raise ValueError('SRL requires finite aligned features/initial coefficients')
    if epochs < 1 or alpha < 0 or beta < 0:
        raise ValueError('SRL requires positive epochs and nonnegative alpha/beta')
    support = w.copy(); support.setdiag(0); support.eliminate_zeros(); support.sort_indices()
    row, col = support.nonzero()
    values = np.asarray(support[row, col]).ravel()
    # Reference starts C=init_w, including its diagonal in the FIRST products,
    # and removes the diagonal only after that first multiplicative update.
    c = w.copy()
    if len(row) == 0:
        residual = float(np.linalg.norm(y))
        return sp.csr_matrix(w.shape), dict(iterations=1 if residual < tolerance else epochs,
            residual=residual, zero_denominator_updates=0)
    j, dual = values.copy(), np.zeros_like(values)
    degree = np.asarray(w.sum(axis=0)).ravel()  # exact reference column degree
    gram = np.einsum('ij,ij->i', y[row], y[col])
    residual = float(np.linalg.norm(y))
    completed, zero_denominators = 0, 0
    for epoch in range(epochs):
        projected = c.T @ y
        gram_c = np.einsum('ij,ij->i', y[row], projected[col])
        wc = w @ c
        numerator = gram + 50.*j - dual + beta*np.asarray(wc[row, col]).ravel()
        denominator = gram_c + 50.*values + beta*degree[row]*values
        zero_denominators += int((denominator == 0).sum())
        ratio = np.divide(numerator, denominator, out=np.zeros_like(values), where=denominator != 0)
        values = values*ratio
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite SRL coefficients; inspect input scale')
        shifted = values + dual/50.
        j = np.sign(shifted)*np.maximum(np.abs(shifted)-alpha/50., 0.)
        dual += 50.*(values-j)
        c = sp.csr_matrix((values, (row, col)), shape=w.shape)
        residual = float(np.linalg.norm(y - c.T@y))
        completed = epoch+1
        if residual < tolerance:
            break
    c = (abs(c)+abs(c.T))*.5
    c.eliminate_zeros()
    return c.tocsr(), dict(iterations=completed, residual=residual, zero_denominator_updates=zero_denominators)


def build_enhanced_graph(counts, coordinates, neighbors=5, contribution=.2,
                              pca_components=100, srl_alpha=1., srl_beta=1., srl_epochs=100):
    enhanced, spatial_weights = enhanced_expression(counts, coordinates, neighbors, contribution)
    components = min(pca_components, enhanced.shape[0]-1, enhanced.shape[1]-1)
    if components < 1:
        raise ValueError('Enhanced expression PCA needs at least two spots and one gene')
    features = PCA(n_components=components, svd_solver='arpack', random_state=0).fit_transform(enhanced)
    initial = cosine_initialization(features, neighbors=neighbors)
    coefficients, diagnostics = sparse_self_representation(features, initial, srl_alpha, srl_beta, srl_epochs)
    # SRL coefficients already encode ordinary pairwise node relations.
    adjacency = coefficients.copy().tocsr()
    adjacency.setdiag(1.)
    adjacency.eliminate_zeros()
    report = dict(neighbors=int(neighbors), neighborhood_contribution=float(contribution),
                  pca_components=int(components), srl_alpha=float(srl_alpha), srl_beta=float(srl_beta),
                  srl_epochs=int(srl_epochs), genes=int(counts.shape[1]),
                  enhanced_dimensions=int(enhanced.shape[1]),
                  construction='inverse-distance spatial weighted concatenation -> PCA -> cosine initialization -> sparse self-representation -> ordinary weighted adjacency',
                  gene_input='raw counts of existing selected HVGs; separate library normalization; original model features unchanged',
                  edge_weights='symmetrized SRL coefficients plus unit self loops; no extra top-k',
                  **diagnostics)
    return adjacency, features.astype(np.float32), coefficients.astype(np.float32), spatial_weights.astype(np.float32), report
