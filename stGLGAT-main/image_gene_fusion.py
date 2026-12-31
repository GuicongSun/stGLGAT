"""STMVGAE-inspired image variational autoencoder and input-level weighted fusion.

Train separately on cached CNN features; freeze before the graph model starts.
The expression reconstruction target is never replaced by image features.
"""
import numpy as np
import torch
from torch import nn


class ImageVAE(nn.Module):
    def __init__(self, image_dim, gene_dim, hidden_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(image_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, gene_dim)
        self.logvar = nn.Linear(hidden_dim, gene_dim)
        self.decoder = nn.Sequential(
            nn.Linear(gene_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, image_dim))

    def encode(self, images):
        hidden = self.encoder(images)
        return self.mu(hidden), self.logvar(hidden).clamp(-10.0, 10.0)

    def forward(self, images):
        mu, logvar = self.encode(images)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return mu, logvar, self.decoder(z)


def vae_loss(reconstructed, target, mu, logvar, kl_weight=0.1):
    mse = nn.functional.mse_loss(reconstructed, target)
    # Average over both nodes and latent channels, matching the MSE reduction.
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
    return mse + kl_weight * kl, mse, kl


def fuse_image_expression(expression, images, weight=0.05, epochs=100,
                          lr=0.005, seed=100, device='cpu', kl_weight=0.1):
    expression = np.asarray(expression, dtype=np.float32)
    images = np.asarray(images, dtype=np.float32)
    if expression.ndim != 2 or images.ndim != 2 or len(expression) != len(images):
        raise ValueError('Image and expression rows must be aligned spot by spot')
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('image_fusion_weight must be between 0 and 1')
    if not np.isfinite(expression).all() or not np.isfinite(images).all():
        raise ValueError('Fusion inputs contain non-finite values')
    report = dict(enabled=weight > 0, image_weight=float(weight), gene_weight=float(1-weight),
                  image_dim=images.shape[1], gene_dim=expression.shape[1],
                  reconstruction_target='original preprocessed expression; unchanged NB',
                  method='separately pretrained image variational autoencoder; frozen input weighted sum')
    if not np.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError('image_fusion_kl_weight must be finite and nonnegative')
    report['kl_weight'] = float(kl_weight)
    if weight == 0:
        return expression.copy(), None, [], report
    if epochs < 1 or not np.isfinite(lr) or lr <= 0 or len(images) < 2:
        raise ValueError('Image VAE needs positive epochs/lr and at least two spots')
    # Standardization is local to this adapter; cached CNN features stay intact.
    image_mean = images.mean(axis=0)
    image_std = images.std(axis=0)
    image_std = np.maximum(image_std, 1e-6)
    standardized = (images-image_mean)/image_std
    history = []
    cuda_devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = ImageVAE(images.shape[1], expression.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        target = torch.from_numpy(standardized).to(device)
        for epoch in range(1, epochs+1):
            model.train()
            optimizer.zero_grad()
            mu, logvar, reconstructed = model(target)
            loss, mse, kl = vae_loss(reconstructed, target, mu, logvar, kl_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Image VAE non-finite loss at epoch {epoch}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            history.append(dict(epoch=epoch, image_reconstruction_MSE=float(mse.detach().cpu()),
                                image_KL=float(kl.detach().cpu()), weighted_KL=float((kl_weight*kl).detach().cpu()),
                                image_total_loss=float(loss.detach().cpu())))
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f'Image fusion VAE {epoch}/{epochs}: MSE={history[-1]["image_reconstruction_MSE"]:.6f}, '
                      f'KL={history[-1]["image_KL"]:.6f}, total={history[-1]["image_total_loss"]:.6f}', flush=True)
        model.eval()
        with torch.no_grad():
            mapped = model.encode(target)[0].cpu().numpy()
    # A single scalar aligns overall feature magnitudes without asserting that
    # individual image channels correspond biologically to individual genes.
    gene_rms = float(np.sqrt(np.mean(expression.astype(np.float64)**2)))
    image_rms = float(np.sqrt(np.mean(mapped.astype(np.float64)**2)))
    if image_rms < 1e-8:
        raise RuntimeError('Image adapter collapsed to zero; cannot fuse informative image features')
    scale = gene_rms / image_rms
    mapped = np.asarray(mapped*scale, dtype=np.float32)
    fused = np.asarray((1-weight)*expression+weight*mapped, dtype=np.float32)
    if not np.isfinite(fused).all():
        raise RuntimeError('Image-expression fusion produced non-finite features')
    report.update(epochs=epochs, learning_rate=lr, seed=seed, hidden_dim=512,
                  architecture=f'{images.shape[1]} -> 512 -> (mu, logvar each {expression.shape[1]}) -> sampled z -> 512 -> {images.shape[1]}',
                  fusion_representation='posterior mean mu in eval mode; no random sampling',
                  KL_reduction='mean over nodes AND latent channels; standard normal prior',
                  logvar_clamp=[-10.0, 10.0],
                  normalization='per-channel image z-score before VAE; global RMS match of posterior mean to expression',
                  mapped_scale=scale, initial_MSE=history[0]['image_reconstruction_MSE'], final_MSE=history[-1]['image_reconstruction_MSE'],
                  final_KL=history[-1]['image_KL'], final_total_loss=history[-1]['image_total_loss'],
                  graph_construction='existing graphs built before input fusion',
                  supervision='image reconstruction MSE + kl_weight * KL(q(z|image)||N(0,I)); no labels',
                  origin='adaptation of paper idea; dimensions/weights/scaling are explicit local choices')
    return fused, mapped, history, report
