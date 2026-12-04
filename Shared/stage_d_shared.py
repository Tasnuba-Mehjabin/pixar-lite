"""Shared Stage D tools: classifier, classifier-feature FID, hand-off drop table. Images are [N,28,28] on a 0..255 scale."""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

DRIVE_ROOT = Path(__file__).resolve().parents[1]
SHARED = DRIVE_ROOT / 'shared'
CLF_PATH, STATS_PATH = SHARED / 'classifier.pt', SHARED / 'real_test_stats.npz'
FRACTIONS = [0, 0.25, 0.5, 0.75, 1.0]
N_SAMPLES = 1000
_DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_CLF = None


class FashionCNN(nn.Module):
    """Small CNN; features() is the 128-d penultimate layer (ReLU) used for the FID."""
    def __init__(self, feat_dim=128, n_classes=10):
        super().__init__()
        blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.ReLU()]
        self.conv = nn.Sequential(*blk(1, 32), *blk(32, 32), nn.MaxPool2d(2), *blk(32, 64), *blk(64, 64), nn.MaxPool2d(2))
        self.fc1, self.drop, self.fc2 = nn.Linear(64 * 7 * 7, feat_dim), nn.Dropout(0.3), nn.Linear(feat_dim, n_classes)
    def features(self, x): return F.relu(self.fc1(self.conv(x).flatten(1)))
    def forward(self, x): return self.fc2(self.drop(self.features(x)))


def prep_images(images):
    """uint8 / long / float images on a 0..255 scale -> float [N,1,28,28] in [-1,1] (same scaling as Stages A-C)."""
    x = torch.as_tensor(images).float()
    assert x.ndim == 3 and tuple(x.shape[1:]) == (28, 28), f'expected [N,28,28], got {tuple(x.shape)}'
    return (x / 255 * 2 - 1).unsqueeze(1)


def load_classifier(path=CLF_PATH, device=_DEV):
    global _CLF
    ck = torch.load(path, map_location=device, weights_only=False)
    _CLF = FashionCNN().to(device); _CLF.load_state_dict(ck['model']); _CLF.eval()
    return _CLF


def _get(clf): return clf if clf is not None else (_CLF if _CLF is not None else load_classifier())


@torch.no_grad()
def extract_features(images, clf=None, bs=500):
    """-> numpy float32 [N,128] penultimate-layer features (eval mode, fp32)."""
    clf = _get(clf).eval(); dev = next(clf.parameters()).device
    return np.concatenate([clf.features(prep_images(images[i:i + bs]).to(dev)).cpu().numpy() for i in range(0, len(images), bs)])


@torch.no_grad()
def predict(images, clf=None, bs=500):
    """-> (predicted class, confidence = max softmax probability), both numpy."""
    clf = _get(clf).eval(); dev = next(clf.parameters()).device; pred, conf = [], []
    for i in range(0, len(images), bs):
        p = torch.softmax(clf(prep_images(images[i:i + bs]).to(dev)), 1); c, k = p.max(1)
        pred.append(k.cpu().numpy()); conf.append(c.cpu().numpy())
    return np.concatenate(pred), np.concatenate(conf)


def _stats(f):
    f = np.asarray(f, np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def fid_from_features(a, b):
    """Frechet distance between Gaussians fitted to feature sets a and b (b may also be the dict from load_real_test_stats()).
    tr sqrt(S1 S2) = sum sqrt(eigenvalues of S1 S2) (real and >= 0 for PSD matrices). Biased for small n: compare only at equal n."""
    mu1, s1 = _stats(a)
    mu2, s2 = (b['mu'], b['sigma']) if isinstance(b, dict) else _stats(b)
    tr_sqrt = torch.linalg.eigvals(torch.from_numpy(s1 @ s2)).real.clamp(min=0).sqrt().sum().item()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_sqrt)


def load_real_test_stats(path=STATS_PATH):
    z = np.load(path); return dict(mu=z['mu'], sigma=z['sigma'], feats=z['feats'], n=int(z['n']))


def drop_vs_ceiling(df):
    """df columns: model, f, fid, accuracy, confidence -> adds fid_drop = fid(f)-fid(1), accuracy_drop = acc(1)-acc(f),
    confidence_drop = conf(1)-conf(f), each relative to the SAME model's own f = 1 row."""
    out = df.copy()
    ceil = out[np.isclose(out['f'], 1.0)].set_index('model')[['fid', 'accuracy', 'confidence']]
    assert ceil.index.is_unique, 'more than one f = 1 row for some model'
    missing = set(out['model']) - set(ceil.index)
    if missing: raise ValueError(f'no f = 1 row for: {sorted(missing)}')
    c = ceil.loc[out['model']]
    out['fid_drop'] = out['fid'].values - c['fid'].values
    out['accuracy_drop'] = c['accuracy'].values - out['accuracy'].values
    out['confidence_drop'] = c['confidence'].values - out['confidence'].values
    return out
