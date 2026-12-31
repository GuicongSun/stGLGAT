"""Local graph propagation and global similarity propagation after attention."""
import math
import torch
from torch import nn


class LocalGlobalPropagation(nn.Module):
    def __init__(self, mode='full', r1=1.0, r2=0.0, alpha_init=0.5, r3=1.0):
        super().__init__()
        if mode not in ('off', 'local', 'full'):
            raise ValueError('propagation mode must be off, local or full')
        if not all(math.isfinite(v) and v >= 0 for v in (r1, r2, r3)):
            raise ValueError('propagation r1/r2/r3 must be finite and nonnegative')
        if mode != 'off' and r1 + r2 + r3 <= 0:
            raise ValueError('At least one propagation graph weight must be positive')
        if not math.isfinite(alpha_init):
            raise ValueError('propagation alpha_init must be finite')
        self.mode, self.r1, self.r2 = mode, r1, r2
        self.r3 = r3
        self.register_parameter('alpha', nn.Parameter(torch.tensor(float(alpha_init)))
                                if mode == 'full' else None)

    @staticmethod
    def apply_graph(graph, x):
        if hasattr(graph, 'propagate'):
            return graph.propagate(x)
        return graph @ x if graph.layout == torch.strided else torch.sparse.mm(graph, x)

    def forward(self, fused, spatial, image, expression=None):
        if self.mode == 'off':
            return fused
        if self.r3 and expression is None:
            raise ValueError('Expression propagation requires fadj when r3 > 0')
        # Apply A_C to both embeddings and ones: exact row scaling without
        # materializing the hypergraph's dense node-to-node operator.
        values = torch.cat((fused, fused.new_ones((fused.shape[0], 1))), dim=1)
        mixed = torch.zeros_like(values)
        for weight, graph in ((self.r1, spatial), (self.r2, image), (self.r3, expression)):
            if weight:
                mixed = mixed + weight * self.apply_graph(graph, values)
        local = mixed[:, :-1] / mixed[:, -1:].clamp_min(1.0)
        if self.mode == 'local':
            return local
        similarity = torch.softmax(local @ local.T, dim=1)
        global_embedding = similarity @ local
        return local + self.alpha * global_embedding
