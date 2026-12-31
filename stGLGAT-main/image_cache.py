"""Cache only raw 1000-D features, using the unchanged original extractor."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd


def _identity(adata):
    import img_deal
    library = next(iter(adata.uns['spatial']))
    spatial = adata.uns['spatial'][library]
    image = np.asarray(spatial['images']['hires'])
    coordinates = np.asarray(adata.obsm['spatial']) * spatial['scalefactors']['tissue_hires_scalef']
    names = adata.obs_names.astype(str).to_numpy()
    if not adata.obs_names.is_unique:
        raise ValueError('Image caching requires unique spot barcodes')
    order = np.argsort(names)
    config = dict(cache_version=2, model='ResNet50', feature_dimensions=1000,
                  extractor='original_single_spot_extractor', image_quality='hires',
                  crop_size=50, target_size=224,
                  extractor_sha256=hashlib.sha256(Path(img_deal.__file__).read_bytes()).hexdigest())
    digest = hashlib.sha256()
    for value in (config, dict(shape=image.shape, dtype=str(image.dtype)), names[order].tolist()):
        digest.update(json.dumps(value, sort_keys=True).encode('utf-8'))
    digest.update(memoryview(np.ascontiguousarray(image)).cast('B'))
    digest.update(np.asarray(coordinates[order], dtype='<f8').tobytes())
    return spatial, coordinates, config, digest.hexdigest()


def _read(path, fingerprint, barcodes):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata'].item()))
        if metadata.get('fingerprint') != fingerprint:
            raise ValueError('image, coordinates, barcodes or extraction code changed')
        features = saved['features']
        names = pd.Index(saved['barcodes'].astype(str))
    if not names.is_unique or features.shape != (len(names), 1000):
        raise ValueError('invalid cached feature dimensions or duplicate barcodes')
    positions = names.get_indexer(barcodes.astype(str))
    if len(names) != len(barcodes) or np.any(positions < 0) or not np.isfinite(features).all():
        raise ValueError('invalid cached features or mismatched barcodes')
    return np.asarray(features[positions], dtype=np.float32)


def load_or_extract_image_features(adata, cache_root, sample):
    from img_deal import image_crop, extract_image_feat
    spatial, coordinates, config, fingerprint = _identity(adata)
    adata.obs['imagecol'], adata.obs['imagerow'] = coordinates[:, 0], coordinates[:, 1]
    spatial['use_quality'] = 'hires'
    path = Path(cache_root) / str(sample) / 'resnet50_features.npz'
    status = 'generated'
    features = None
    if path.is_file():
        try:
            features = _read(path, fingerprint, adata.obs_names)
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile) as error:
            print(f'Image cache invalid ({error}); regenerating.', flush=True)
        else:
            status = 'loaded'
            print(f'Loaded cached ResNet50 features: {features.shape}; {path}', flush=True)
    if features is None:
        crops = path.parent / 'image_crops'
        crops.mkdir(parents=True, exist_ok=True)
        image_crop(adata, save_path=crops)
        # Keep the original extractor, transforms, single-spot inference and
        # parameters exactly as supplied. Its in-memory PCA result is discarded;
        # no PCA or expression data are serialized in this raw-feature cache.
        extract_image_feat(adata)
        features = np.asarray(adata.obsm['image_feat'], dtype=np.float32)
        if features.shape != (adata.n_obs, 1000) or not np.isfinite(features).all():
            raise ValueError('ResNet must return finite (number_of_spots, 1000) features')
        metadata = dict(config, fingerprint=fingerprint, source_spots=adata.n_obs)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.resnet50-', suffix='.npz', delete=False) as handle:
            temporary = Path(handle.name)
        try:
            np.savez_compressed(temporary, features=features,
                barcodes=adata.obs_names.to_numpy(dtype=str),
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'Saved ResNet50 features: {features.shape}; {path}', flush=True)
    adata.obsm['image_feat'] = features
    adata.obsm.pop('image_feat_pca', None)
    adata.uns['image_feature_cache'] = dict(path=str(path.resolve()), status=status,
        fingerprint=fingerprint, dimensions=1000, source_spots=adata.n_obs)
    return adata
