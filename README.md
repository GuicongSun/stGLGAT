# stGLGAT

[中文说明](README.zh-CN.md)

stGLGAT identifies spatial domains from gene expression, spatial coordinates and tissue images. It refines each graph between two GATv2 layers by combining global multi-view information with local neighborhoods.

## Installation

```bash
conda env create -f environment.yml
conda activate stglgat
```

The [Conda environment](environment.yml) includes R, mclust and the [Python dependencies](requirements.txt). Set `R_HOME` in [`utils.py`](stGLGAT-main/utils.py) to your R installation before clustering.

## Run the three datasets

Run these commands from the root of the full `stGLGAT-GitHub` project, which contains the training scripts. Place the datasets under `data/` or specify a custom path with `--data-dir`.

```bash
# DLPFC (slice 151672)
python run.py --sample 151672 --device auto

# BRCA
python run_brca.py --device auto

# Stereo-seq (mouse olfactory bulb)
python run_stereo.py --n-clusters 7 --epochs 100 --device auto
```

## Model files

| File | Purpose |
|---|---|
| [`stGLGAT_model.py`](stGLGAT-main/stGLGAT_model.py) | Connects the three GATv2 encoders, graph updates, view fusion and decoder. |
| [`stGLGAT_train.py`](stGLGAT-main/stGLGAT_train.py) | Trains the model and reports ARI, NMI and FMI at the highest-ARI epoch. |
| [`ordinary_graph.py`](stGLGAT-main/ordinary_graph.py) | Builds spatial, expression and image k-nearest-neighbor graphs. |
| [`tensor_graph.py`](stGLGAT-main/tensor_graph.py) | Combines global tensor refinement with local adaptive neighborhoods. |
| [`gatv2.py`](stGLGAT-main/gatv2.py) | Implements sparse GATv2 attention with optional edge weights. |
| [`attention.py`](stGLGAT-main/attention.py) | Learns view weights for each node. |
| [`propagation.py`](stGLGAT-main/propagation.py) | Propagates embeddings locally and globally after fusion. |
| [`decoder.py`](stGLGAT-main/decoder.py) | Predicts the negative binomial mean and dispersion. |
| [`loss.py`](stGLGAT-main/loss.py) | Computes NB reconstruction, graph regularization and spatial smoothing losses. |
| [`img_deal.py`](stGLGAT-main/img_deal.py) | Crops tissue images and extracts CNN features. |
| [`image_cache.py`](stGLGAT-main/image_cache.py) | Checks, saves and reuses image features. |
| [`image_gene_fusion.py`](stGLGAT-main/image_gene_fusion.py) | Trains an image VAE and fuses its output with gene expression. |
| [`mcfst_graph.py`](stGLGAT-main/mcfst_graph.py) | Constructs the auxiliary expression graph required by the training interface. |
| [`utils.py`](stGLGAT-main/utils.py) | Preprocesses expression data, converts sparse matrices and calls R/mclust. |
| [`clustering_errors.py`](stGLGAT-main/clustering_errors.py) | Defines the error for missing mclust assignments. |
| [`DLPFC_tutorial.py`](stGLGAT-main/DLPFC_tutorial.py) | Shows the original DLPFC workflow for reference. |

The original model files are in [`stGLGAT-main/`](stGLGAT-main/). The legacy DLPFC tutorial imports `calculate_adj` and uses an earlier training interface. The current experiment launcher is outside this folder.

[Third-party acknowledgments](THIRD_PARTY_NOTICES.md)
