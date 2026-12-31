import random
import torch
import torch.optim as optim
import os
import numpy as np
import pandas as pd
from utils import mclust_R
from stGLGAT_model import *
from sklearn import metrics
from loss import NB,regularization_loss,pair_smooth_loss,smoothing_coefficient
from tqdm import tqdm
from clustering_errors import MclustNoClassificationError
from image_gene_fusion import fuse_image_expression

def train(dataset,adata,n_clusters,labels,features, sadj, fadj, madj ,graph_nei_sadj, graph_neg_sadj,graph_nei_madj , graph_neg_madj,
    seed = 123456,
    cuda = torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
    epochs = 300,
    alpha = 1,
    gamma = 0.1,
    nhid1 = 128,
    nhid2 = 64,
    dropout = 0,
    total_hypergraph = None,
    smoothing_weight = 1.0,
    smoothing_warmup_epochs = 20,
    propagation_mode = 'full',
    propagation_r1 = 1.0,
    propagation_r2 = 0.0,
    propagation_alpha_init = 0.5,
    propagation_r3 = 0.0,
    gat_heads = 4,
    enhanced_graph = None,
    tensor_graph_interval = 10,
    tensor_graph_iterations = 10,
    tensor_graph_k = 3,
    tensor_graph_rank_weight = 0.01,
    tensor_graph_alpha = 0.5,
    tensor_local_k = 7,
    image_features = None,
    image_fusion_weight = 0.05,
    image_fusion_epochs = 100,
    image_fusion_lr = 0.005,
    image_fusion_kl_weight = 0.1):
    if not np.isfinite(tensor_graph_rank_weight) or tensor_graph_rank_weight < 0:
        raise ValueError('tensor_graph_rank_weight must be finite and nonnegative')
    if enhanced_graph is None:
        raise ValueError('The fourth GATv2 branch requires enhanced_graph; run via run.py')
    if not np.isfinite(smoothing_weight) or smoothing_weight < 0:
        raise ValueError('smoothing_weight must be finite and nonnegative')
    if smoothing_warmup_epochs < 0:
        raise ValueError('smoothing_warmup_epochs must be nonnegative')
    smooth_adjacency = None
    if smoothing_weight:
        if 'A_spatial' not in adata.obsp:
            raise ValueError('Spatial smoothing requires adata.obsp["A_spatial"]; run via run.py or set smoothing_weight=0')
        import scipy.sparse as sp
        adjacency = sp.coo_matrix(adata.obsp['A_spatial'], dtype=np.float32)
        smooth_adjacency = torch.sparse_coo_tensor(
            torch.from_numpy(np.vstack((adjacency.row, adjacency.col)).astype(np.int64)),
            torch.from_numpy(adjacency.data), adjacency.shape).coalesce().to(features.device)
    
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if not False and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True # type: ignore
        torch.backends.cudnn.benchmark = True  # type: ignore
    if image_features is None:
        raise ValueError('Image feature fusion requires image_features; run via run.py')
    image_features = torch.as_tensor(image_features, dtype=features.dtype, device=features.device)
    if image_features.ndim != 2 or len(image_features) != len(features) or not torch.isfinite(image_features).all():
        raise ValueError('Image features must be finite and aligned with expression rows')
    fused, _, fusion_history, fusion_report = fuse_image_expression(
        features.detach().cpu().numpy(), image_features.detach().cpu().numpy(),
        weight=image_fusion_weight, epochs=image_fusion_epochs, lr=image_fusion_lr,
        seed=seed, device='cuda' if cuda else str(features.device), kl_weight=image_fusion_kl_weight)
    node_features = torch.as_tensor(fused, dtype=features.dtype, device=features.device)
    adata.uns['node_feature_fusion'] = fusion_report
    adata.uns['image_fusion_history'] = (
        {key: np.asarray([row[key] for row in fusion_history]) for key in fusion_history[0]}
        if fusion_history else {})
    model = stGLGAT(nfeat=features.shape[1],nhid1=nhid1,nhid2=nhid2,dropout=dropout,
                  use_total_hypergraph=total_hypergraph is not None,
                  propagation_mode=propagation_mode, propagation_r1=propagation_r1,
                  propagation_r2=propagation_r2, propagation_alpha_init=propagation_alpha_init,
                  propagation_r3=propagation_r3, gat_heads=gat_heads,
                  tensor_graph_interval=tensor_graph_interval, tensor_graph_iterations=tensor_graph_iterations,
                  tensor_graph_k=tensor_graph_k, tensor_graph_rank_weight=tensor_graph_rank_weight,
                  tensor_graph_alpha=tensor_graph_alpha, tensor_local_k=tensor_local_k)
    
    if cuda:
        features = features.cuda()
        node_features = node_features.cuda()
        if smooth_adjacency is not None:
            smooth_adjacency = smooth_adjacency.cuda()
        fadj = fadj.cuda()
        sadj = sadj.cuda()
        graph_nei_sadj = graph_nei_sadj.cuda()
        graph_neg_sadj = graph_neg_sadj.cuda()
        madj = madj.cuda()
        enhanced_graph = enhanced_graph.cuda()
        graph_nei_madj = graph_nei_madj.cuda()
        graph_neg_madj = graph_neg_madj.cuda()
        model.cuda()
        if total_hypergraph is not None:
            total_hypergraph = total_hypergraph.cuda()
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    print("start train model!")
    ARI = float('-inf')
    NMI = 0
    FMI = 0
    idx_max = []
    mean_max = []
    emb_max = []
    for epoch in tqdm(range(1, epochs+1)):
        learning_rate = optimizer.param_groups[0]['lr']
        next_learning_rate = learning_rate
        lr_reduced = False
        model.train()
        optimizer.zero_grad()
        emb, disp, mean = model(features, sadj, fadj, madj, enhanced_graph,
                                total_hypergraph, node_features=node_features)
        nb_loss = NB(theta=disp).loss(features, mean, mean=True)
        reg_loss = regularization_loss(emb, graph_nei_sadj, graph_neg_sadj , graph_nei_madj , graph_neg_madj)
        smooth_loss = pair_smooth_loss(emb, smooth_adjacency) if smoothing_weight else emb.new_zeros(())
        smooth_coefficient = smoothing_coefficient(epoch, smoothing_weight, smoothing_warmup_epochs)
    
        total_loss = alpha * nb_loss + gamma * reg_loss + smooth_coefficient * smooth_loss
        emb = pd.DataFrame(emb.cpu().detach().numpy()).fillna(0).values
        mean = pd.DataFrame(mean.cpu().detach().numpy()).fillna(0).values
        total_loss.backward()
        optimizer.step()
    
        torch.cuda.empty_cache()
        adata.obsm['emb'] = emb
        evaluation_success = True
        evaluation_error = ''
        try:
            adata=mclust_R(adata, n_clusters, use_rep='emb', key_added='stGLGAT')
        except MclustNoClassificationError as exc:
            evaluation_success = False
            evaluation_error = str(exc)
            ari_res = nmi_res = fmi_res = float('nan')
            print(f'Epoch {epoch}: mclust returned no classification; '
                  'ARI/NMI/FMI unavailable, best result and patience unchanged. '
                  f'Details: {evaluation_error}', flush=True)
            continue
        idx = adata.obs['stGLGAT']
    
        ari_res = metrics.adjusted_rand_score(labels, idx) 
        nmi_res = metrics.normalized_mutual_info_score(labels, idx)
        fmi_res = metrics.fowlkes_mallows_score(labels, idx)
    
        if ari_res > ARI:
            ARI = ari_res
            NMI=nmi_res
            FMI=fmi_res
            idx_max = idx
            mean_max = mean
            emb_max = emb
        
    if not np.isfinite(ARI):
        raise RuntimeError(f'Training: mclust produced no valid evaluation in any epoch; '
                           'cannot export a best clustering. Inspect training_history.csv.')
    adata.uns['tensor_graph'] = dict(interval=tensor_graph_interval, start_epoch=10, periodic_start_epoch=10,
        schedule='both global and local graphs relearned at epochs 10, 10+interval, ...; evaluation never refreshes',
        global_alpha=tensor_graph_alpha, local_k=tensor_local_k,
        post_filter='disabled; weighted global/local combination used directly',
        combination='alpha * refreshed global graph + (1-alpha) * refreshed local graph',
        local_solver='squared embedding distances; adaptive neighbor weights (Eq.27); symmetric export',
        iterations=tensor_graph_iterations, k=tensor_graph_k, rank_weight=tensor_graph_rank_weight,
        position='between first and second GATv2 layers', solver='approximate three-operator splitting',
        objective='smoothed robust self-expression plus rotated tensor nuclear norm',
        edge_weight_use='log prior added to second-layer attention logits',
        neural_gradient='through node features; graph solver uses detached first-layer features',
        other_graph_uses='original graphs retained for propagation and existing losses')
    adata.uns['input_feature_mask'] = dict(enabled=False, ratio=0.0,
        rescale=False, reconstruction_target='original unmasked features')
    print(dataset, ' ','ARI=', ARI)
    print(dataset, ' ','NMI=',NMI)
    print(dataset, ' ','FMI=',FMI)
    
    adata.obs['idx'] = idx_max.astype(str) # type: ignore
    adata.obsm['emb'] = emb_max
    adata.obsm['mean'] = mean_max
    return adata, ARI,NMI,FMI, emb_max,idx_max,mean_max
