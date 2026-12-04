"""Helpers shared by all stages of PixAR-Lite (data, exact NLL, ancestral sampling, plotting)."""
import math, random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from .gated_pixelcnn import GatedPixelCNN

LN2 = math.log(2.0)


# ---------------------------------------------------------------- seeds / RNG state
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """All RNG states, so a resumed run continues exactly where it stopped."""
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s['cuda']])


# ---------------------------------------------------------------- data
class Data:
    """Plain container: x_* are uint8 [N, 28, 28] (values 0..n_levels-1), y_* are int64 [N]."""


def load_data(dataset, root, device, seed=0, n_val=5000, smoke=False):
    """Fashion-MNIST (256 levels) or MNIST binarised at 127 (2 levels).
    Pixels stay INTEGERS, because the 256 values are the classes of the softmax.
    Split: 60,000 official train images -> 55,000 train + 5,000 val (fixed permutation); 10,000 official test."""
    import torchvision
    if dataset == 'fashion':
        cls, n_levels = torchvision.datasets.FashionMNIST, 256
        names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    elif dataset == 'binary_mnist':
        cls, n_levels = torchvision.datasets.MNIST, 2
        names = [str(i) for i in range(10)]
    else:
        raise ValueError(dataset)
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    x_all, y_all, x_te, y_te = tr.data.clone(), tr.targets.clone(), te.data.clone(), te.targets.clone()
    if dataset == 'binary_mnist':                       # deterministic binarisation
        x_all, x_te = (x_all > 127).to(torch.uint8), (x_te > 127).to(torch.uint8)
    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(seed))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if smoke:
        tr_idx, val_idx, x_te, y_te = tr_idx[:3072], val_idx[:512], x_te[:512], y_te[:512]
    d = Data()
    d.x_train, d.y_train = x_all[tr_idx].to(device), y_all[tr_idx].to(device)
    d.x_val, d.y_val = x_all[val_idx].to(device), y_all[val_idx].to(device)
    d.x_test, d.y_test = x_te.to(device), y_te.to(device)
    d.n_levels, d.class_names, d.n_classes = n_levels, names, 10
    return d


class GPUBatcher:
    """Minimal replacement for a DataLoader: whole dataset lives on the GPU.
    batches(epoch, start) is deterministic given (seed, epoch), so a run can resume in the MIDDLE of an epoch."""
    def __init__(self, x, y, batch_size, shuffle=False, drop_last=False, seed=0):
        self.x, self.y, self.bs, self.shuffle, self.drop_last, self.seed = x, y, batch_size, shuffle, drop_last, seed

    def __len__(self):
        n = self.x.shape[0]
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def batches(self, epoch=0, start=0):
        n = self.x.shape[0]
        if self.shuffle:
            idx = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed + epoch)).to(self.x.device)
        else:
            idx = torch.arange(n, device=self.x.device)
        for b in range(start, len(self)):
            sl = idx[b * self.bs:(b + 1) * self.bs]
            yield self.x[sl], self.y[sl]

    def __iter__(self):
        return self.batches(0, 0)


# ---------------------------------------------------------------- loading a trained model
def load_model(checkpoint_path, device='cuda'):
    """Rebuild a GatedPixelCNN from a checkpoint written by the Stage A notebook (best.pt or latest.pt)."""
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)   # our own trusted file
    model = GatedPixelCNN(**ck['model_cfg']).to(device)
    model.load_state_dict(ck['model'])
    return model.eval()


# ---------------------------------------------------------------- exact likelihood
@torch.no_grad()
def nll_bpd(model, loader, use_labels=True, amp=False):
    """EXACT negative log-likelihood in bits per dimension (pixel).
    One teacher-forced pass gives log p(x_i | x_<i) for every pixel, and their sum is log p(x) exactly.
    The cross-entropy is always computed in float32 (amp only affects the network body).
    use_labels=False evaluates the model unconditionally (label = 'no label')."""
    model.eval()
    dev = next(model.parameters()).device
    total_nats, n_dims = 0.0, 0
    for xb, yb in loader:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and dev.type == 'cuda'):
            logits = model(xb, yb if use_labels else None)
        total_nats += F.cross_entropy(logits.float(), xb.long(), reduction='sum').item()
        n_dims += xb.numel()
    return total_nats / n_dims / LN2


# ---------------------------------------------------------------- ancestral sampling
def _draw(logits, temperature):
    """Draw one pixel value per row of logits [B, n_levels]; temperature <= 0 means argmax."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(1)


@torch.no_grad()
def sample_clamped(model, x_known, known_mask, labels=None, temperature=1.0, amp=True):
    """Ancestral sampling in raster order where KNOWN pixels are copied and the rest are sampled.

    x_known    : LongTensor [B, H, W]
    known_mask : bool [H, W] or [B, H, W]; True = keep the pixel from x_known, False = sample it
    Positions that are known for the whole batch are skipped (no network call needed). Because the model is
    causal, the values of not-yet-sampled pixels (we put 0) never influence the current position."""
    model.eval()
    dev = next(model.parameters()).device
    x = x_known.to(dev).long()
    B, H, W = x.shape
    km = known_mask.to(dev).bool()
    if km.dim() == 2:
        km = km[None].expand(B, H, W)
    x = torch.where(km, x, torch.zeros_like(x))
    if labels is not None:
        labels = labels.to(dev)
    need = (~km).any(dim=0).tolist()                            # [H][W] python bools
    use_amp = amp and dev.type == 'cuda'
    for r in range(H):
        for c in range(W):
            if not need[r][c]:
                continue
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                logits = model(x, labels)[:, :, r, c]            # logits of the current pixel only
            new = _draw(logits.float(), temperature)
            x[:, r, c] = torch.where(~km[:, r, c], new, x[:, r, c])
    return x


def sample(model, n, labels=None, temperature=1.0, amp=True):
    """Unconditional (labels=None) or class-conditional samples, all 784 pixels drawn sequentially."""
    H = model.image_size
    dev = next(model.parameters()).device
    return sample_clamped(model, torch.zeros(n, H, H, dtype=torch.long, device=dev),
                          torch.zeros(H, H, dtype=torch.bool), labels, temperature, amp)


def sample_from_prefix(model, real_images, t, labels=None, temperature=1.0, amp=True):
    """Keep the first t pixels (raster order) of each real image and sample the remaining 784 - t.
    Used by the exposure-bias hand-off study in Stage D (t = how long the 'teacher' prefix is)."""
    B, H, W = real_images.shape
    known = (torch.arange(H * W) < t).view(H, W)
    return sample_clamped(model, real_images, known, labels, temperature, amp)


# ---------------------------------------------------------------- plotting
def make_grid_np(imgs, ncols, n_levels, pad=1):
    imgs = imgs.detach().cpu().float().numpy() / (n_levels - 1)
    N, H, W = imgs.shape
    rows = math.ceil(N / ncols)
    canvas = np.ones((rows * (H + pad) + pad, ncols * (W + pad) + pad))
    for i in range(N):
        r, c = divmod(i, ncols)
        canvas[pad + r * (H + pad): pad + r * (H + pad) + H, pad + c * (W + pad): pad + c * (W + pad) + W] = imgs[i]
    return canvas


def show_grid(imgs, ncols, n_levels, title='', row_labels=None, save_path=None, scale=0.9):
    canvas = make_grid_np(imgs, ncols, n_levels)
    fig, ax = plt.subplots(figsize=(canvas.shape[1] / 28 * scale, canvas.shape[0] / 28 * scale))
    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xticks([])
    if row_labels is None:
        ax.set_yticks([])
    else:
        H = imgs.shape[1]
        ax.set_yticks([1 + r * (H + 1) + H / 2 for r in range(len(row_labels))])
        ax.set_yticklabels(row_labels, fontsize=8)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
