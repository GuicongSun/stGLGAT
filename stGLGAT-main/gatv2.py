"""PyG GATv2 with equivalent sparse aggregation for the existing torch setup."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv


class SparseGATv2Conv(GATv2Conv):
    """Standard GATv2 formula, avoiding problematic Windows CPU scatter kernels.

    Pre-added self loops and optional scalar edge-weight attention prior.
    """
    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=None, edge_weight=None):
        if self.add_self_loops or self.edge_dim is not None or edge_attr is not None:
            raise ValueError('SparseGATv2Conv expects pre-added self loops')
        n, count = len(x), edge_index.shape[1]
        source, target = edge_index
        order = torch.arange(count, device=x.device)
        ones = x.new_ones(count)
        sender = torch.sparse_coo_tensor(torch.stack((order,source)),ones,(count,n)).coalesce()
        receiver = torch.sparse_coo_tensor(torch.stack((order,target)),ones,(count,n)).coalesce()
        source_features = torch.sparse.mm(sender,self.lin_l(x)).reshape(count,self.heads,self.out_channels)
        target_features = torch.sparse.mm(receiver,self.lin_r(x)).reshape(count,self.heads,self.out_channels)
        pair = F.leaky_relu(source_features+target_features, self.negative_slope)
        logits = (pair*self.att).sum(-1)
        if edge_weight is not None:
            logits = logits + edge_weight.to(x).clamp_min(1e-12).log().unsqueeze(-1)
        scores = torch.sparse_coo_tensor(torch.stack((target,order)),logits,(n,count,self.heads)).coalesce()
        probabilities = torch.sparse.softmax(scores,dim=1).coalesce()
        alpha = torch.zeros_like(logits).index_copy(0,probabilities.indices()[1],probabilities.values())
        alpha = F.dropout(alpha,p=self.dropout,training=self.training)
        messages = (source_features*alpha.unsqueeze(-1)).reshape(count,self.heads*self.out_channels)
        output = torch.sparse.mm(receiver.transpose(0,1),messages).reshape(n,self.heads,self.out_channels)
        output = output.reshape(n,self.heads*self.out_channels) if self.concat else output.mean(1)
        if self.bias is not None:
            output = output+self.bias
        if return_attention_weights is not None:
            return output,(edge_index,alpha)
        return output
