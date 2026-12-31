import torch
import torch.nn as nn
import torch.nn.functional as F
from gatv2 import SparseGATv2Conv
from decoder import decoder
from attention import Attention
from propagation import LocalGlobalPropagation
from tensor_graph import learn_global_graphs, learn_local_graphs, combine_global_local
from ordinary_graph import OrdinaryGraph


class GCN(nn.Module):
    def __init__(self, nfeat, nhid, out, dropout, heads=4):
        super(GCN, self).__init__()
        if nhid % heads or out % heads:
            raise ValueError('GATv2 hidden/output widths must be divisible by heads')
        self.gcn1 = SparseGATv2Conv(nfeat, nhid//heads, heads=heads, concat=True,
                                  add_self_loops=False, dropout=dropout)
        self.gcn2 = SparseGATv2Conv(nhid, out//heads, heads=heads, concat=True,
                                  add_self_loops=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, adj):
        edge_index = adj.edge_index
        x = F.relu(self.gcn1(x, edge_index))
        x = F.dropout(x, self.dropout, training=self.training)  
        x = self.gcn2(x, edge_index)
        return x
    


class stGLGAT(nn.Module): 
    def __init__(self, nfeat, nhid1, nhid2, dropout, use_total_hypergraph=False,
                 propagation_mode='full', propagation_r1=1.0, propagation_r2=0.0,
                 propagation_alpha_init=0.5, propagation_r3=1.0, gat_heads=4,
                 tensor_graph_interval=10, tensor_graph_iterations=10,
                 tensor_graph_k=3, tensor_graph_rank_weight=0.01,
                 tensor_graph_alpha=0.5, tensor_local_k=7):
        super(stGLGAT, self).__init__()
        if min(tensor_graph_interval, tensor_graph_iterations, tensor_graph_k) < 1:
            raise ValueError('Tensor graph interval, iterations and k must be positive')
        if not 0 <= tensor_graph_alpha <= 1 or tensor_local_k < 1:
            raise ValueError('Require alpha in [0, 1] and positive local k')
        encoder_nfeat = nfeat
        self.SGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads)
        self.FGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads)
        self.MGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads)
        self.CGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads)
        self.NB = decoder(nfeat, nhid1, nhid2)
        self.dropout = dropout
        self.att = Attention(nhid2)
        self.MLP = nn.Sequential(
            nn.Linear(nhid2, nhid2)
        )
        # Initialize last so existing modules keep their original RNG order.
        self.TGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads) if use_total_hypergraph else None
        self.propagation = LocalGlobalPropagation(propagation_mode, propagation_r1,
                                                  propagation_r2, propagation_alpha_init,
                                                  r3=propagation_r3)   
        self.EGCN = GCN(encoder_nfeat, nhid1, nhid2, dropout, gat_heads)
        self.tensor_graph_interval = tensor_graph_interval
        self.tensor_graph_iterations = tensor_graph_iterations
        self.tensor_graph_k = tensor_graph_k
        self.tensor_graph_rank_weight = tensor_graph_rank_weight
        self.tensor_graph_start_epoch = 10
        self._tensor_graphs = None
        self._global_tensor_arrays = None
        self.tensor_graph_alpha = tensor_graph_alpha
        self.tensor_local_k = tensor_local_k
        self._tensor_step = 0

        # print(propagation_r1,propagation_r2, propagation_r3)        
        # print('='*10)

    def forward(self, x, sadj, fadj, madj, eadj, total_hypergraph=None, return_cluster_views=False, node_features=None):
        # Fuse modalities only for encoding; the decoder still reconstructs genes.
        if node_features is not None:
            if node_features.shape != x.shape:
                raise ValueError('Fused node features must match the expression matrix shape')
            x = node_features.to(device=x.device, dtype=x.dtype)
        encoders = (self.SGCN, self.FGCN, self.MGCN)
        original_graphs = (sadj, fadj, madj)
        # Only layer 2 uses the refined graphs. Layer 1 and all downstream
        # propagation/loss interfaces retain the original input graphs.
        hidden = [F.relu(encoder.gcn1(x, graph.edge_index))
                  for encoder, graph in zip(encoders, original_graphs)]
        current_epoch = self._tensor_step + 1
        refresh = (self.training and current_epoch >= self.tensor_graph_start_epoch
                   and (current_epoch-self.tensor_graph_start_epoch) % self.tensor_graph_interval == 0)
        if refresh:
            features = [h.detach().cpu().numpy() for h in hidden]
            import scipy.sparse as sp
            arrays = []
            for graph in original_graphs:
                a = graph.adjacency.coalesce().cpu()
                arrays.append(sp.csr_matrix((a.values().numpy(), a.indices().numpy()), shape=a.shape))
            self._global_tensor_arrays = learn_global_graphs(features, arrays,
                k=min(self.tensor_graph_k, len(x)-1), iterations=self.tensor_graph_iterations,
                rank_weight=self.tensor_graph_rank_weight)
            local = learn_local_graphs(features, k=min(self.tensor_local_k, len(x)-1))
            refined = combine_global_local(self._global_tensor_arrays, local, self.tensor_graph_alpha)
            self._tensor_graphs = [OrdinaryGraph(a).to(x.device) for a in refined]
        if self.training:
            self._tensor_step += 1
        # Evaluation before the first training forward falls back to original graphs.
        second_graphs = original_graphs if self._tensor_graphs is None else self._tensor_graphs
        emb1, emb2, emb3 = [encoder.gcn2(
            F.dropout(h, encoder.dropout, training=self.training), graph.edge_index,
            edge_weight=None if self._tensor_graphs is None else graph.adjacency.values())
            for encoder, h, graph in zip(encoders, hidden, second_graphs)]
        # emb2: refined expression graph, computed above.
        # emb3: refined image graph, computed above.
        # emb4 = self.EGCN(x, eadj)

        views = [emb1, emb2, emb3]


        emb = torch.stack(views, dim=1)
        emb, att = self.att(emb) 
        emb = self.MLP(emb) 
        emb = self.propagation(emb, sadj, madj, expression=fadj)
        [disp, mean] = self.NB(emb) 
        output = (emb, disp, mean)
        if return_cluster_views:
            return output + (emb1, emb2, emb3)
        return output


        
