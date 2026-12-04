"""Stage C helpers: VQ-VAE, two code writers (gated PixelCNN, causal Transformer), and Stage D helper functions.
Written from scratch for CSE 755 PixAR-Lite. Ideas: VQ-VAE (van den Oord et al., NeurIPS 2017), Gated PixelCNN (2016),
Transformer (Vaswani et al., 2017)."""
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from .gated_pixelcnn import GatedLayer

LN2 = math.log(2.0)
RUNS_ROOT = None                                     # set with set_runs_root(); used by load_vqvae / load_prior


def set_runs_root(path):
    global RUNS_ROOT
    RUNS_ROOT = Path(path)


# =====================================================================================  VQ-VAE
class VectorQuantizer(nn.Module):
    """Nearest-codebook-vector quantiser with EMA codebook updates and dead-code restarts.
    Everything inside is float32. The codebook is a BUFFER (no gradient): it is moved by EMA only."""
    def __init__(self, K, D, decay=0.99, eps=1e-5, dead_steps=100, dead_check_every=20):
        super().__init__()
        self.K, self.D, self.decay, self.eps = K, D, decay, eps
        self.dead_steps, self.dead_check_every = dead_steps, dead_check_every
        self.register_buffer('embed', torch.randn(K, D))               # codebook e_k
        self.register_buffer('cluster_size', torch.zeros(K))           # EMA of how many vectors each code received
        self.register_buffer('embed_sum', torch.zeros(K, D))           # EMA of the sum of those vectors
        self.register_buffer('last_used', torch.zeros(K, dtype=torch.long))
        self.register_buffer('step', torch.zeros((), dtype=torch.long))
        self.register_buffer('initted', torch.zeros((), dtype=torch.bool))
        self.register_buffer('n_restarts', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def _init_from(self, flat):
        """Initialise the codebook from encoder outputs of the first batch."""
        n = flat.shape[0]
        idx = torch.randperm(n, device=flat.device)[:self.K] if n >= self.K else torch.randint(0, n, (self.K,), device=flat.device)
        self.embed.copy_(flat[idx]); self.embed_sum.copy_(self.embed); self.cluster_size.fill_(1.0)
        self.initted.fill_(True)

    @torch.no_grad()
    def _ema_update(self, flat, idx, counts):
        sums = torch.zeros(self.K, self.D, device=flat.device).index_add_(0, idx, flat)   # sum of vectors assigned to each code
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        smoothed = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n        # Laplace smoothing: no division by 0
        self.embed.copy_(self.embed_sum / smoothed.unsqueeze(1))                       # e_k = EMA(sum) / EMA(count)
        self.step += 1
        self.last_used[counts > 0] = self.step
        if int(self.step) % self.dead_check_every == 0:                                # dead-code restart
            dead = (self.step - self.last_used) > self.dead_steps
            nd = int(dead.sum())
            if nd > 0:
                new = flat[torch.randint(0, flat.shape[0], (nd,), device=flat.device)]   # random CURRENT encoder outputs
                self.embed[dead] = new; self.embed_sum[dead] = new
                self.cluster_size[dead] = 1.0; self.last_used[dead] = self.step
                self.n_restarts += nd

    def forward(self, z_e):
        """z_e [B, D, H, W] -> (z_q straight-through [B,D,H,W], indices [B,H,W], commitment loss, counts [K])."""
        B, D, H, W = z_e.shape
        with torch.autocast(device_type='cuda', enabled=False):
            flat = z_e.permute(0, 2, 3, 1).reshape(-1, D).float()
            if self.training and not bool(self.initted):
                self._init_from(flat.detach())
            dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)[None]   # squared L2
            idx = dist.argmin(1)
            z_q = self.embed[idx]
            counts = torch.bincount(idx, minlength=self.K).float()
            if self.training:
                self._ema_update(flat.detach(), idx, counts)
            commit = F.mse_loss(flat, z_q.detach())              # ||z_e - sg[z_q]||^2 (mean): gradient reaches the ENCODER only
            z_q = z_q.view(B, H, W, D).permute(0, 3, 1, 2)
        z_q_st = z_e + (z_q.to(z_e.dtype) - z_e).detach()        # straight-through: forward = z_q, backward = identity to z_e
        return z_q_st, idx.view(B, H, W), commit, counts


class VQVAE(nn.Module):
    def __init__(self, grid=7, K=128, D=64, ch=64, decay=0.99, dead_steps=100):
        super().__init__()
        assert grid in (4, 7, 14)
        self.grid, self.K, self.D = grid, K, D
        self.config = dict(grid=grid, K=K, D=D, ch=ch, decay=decay, dead_steps=dead_steps)
        enc = [nn.Conv2d(1, ch, 4, 2, 1), nn.ReLU()]                                   # 28 -> 14
        if grid <= 7: enc += [nn.Conv2d(ch, ch, 4, 2, 1), nn.ReLU()]                   # 14 -> 7
        if grid == 4: enc += [nn.Conv2d(ch, ch, 3, 2, 1), nn.ReLU()]                   # 7 -> 4  (k3, s2, p1)
        enc += [nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(), nn.Conv2d(ch, D, 1)]
        self.encoder = nn.Sequential(*enc)
        self.quant = VectorQuantizer(K, D, decay, dead_steps=dead_steps)
        dec = [nn.Conv2d(D, ch, 3, 1, 1), nn.ReLU(), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU()]
        if grid == 4: dec += [nn.ConvTranspose2d(ch, ch, 3, 2, 1), nn.ReLU()]          # 4 -> 7
        if grid <= 7: dec += [nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.ReLU()]          # 7 -> 14
        dec += [nn.ConvTranspose2d(ch, ch, 4, 2, 1), nn.ReLU(), nn.Conv2d(ch, 256, 1)] # 14 -> 28, 256 logits per pixel
        self.decoder = nn.Sequential(*dec)

    def encode_z(self, x):
        if not x.is_floating_point():
            x = x.to(self.quant.embed.dtype) / 255.0 * 2 - 1
        return self.encoder(x.unsqueeze(1))                                             # z_e [B, D, H, H]

    def forward(self, x):
        z_q, idx, commit, counts = self.quant(self.encode_z(x))
        return self.decoder(z_q), idx, commit, counts                                   # logits [B, 256, 28, 28]

    @torch.no_grad()
    def encode(self, x):
        """integer images [B,28,28] -> LongTensor code grid [B,H,H]."""
        return self.quant(self.encode_z(x))[1]

    def decode_from_codes(self, codes):
        """LongTensor [B,H,H] in [0,K) -> logits [B,256,28,28]."""
        z_q = self.quant.embed[codes.long()].permute(0, 3, 1, 2)
        return self.decoder(z_q)


def expected_image(logits):
    """Expected-value image sum_k k * p_k per pixel (0..255, float): the default picture (blurry but safe)."""
    p = torch.softmax(logits.float(), dim=1)
    return (p * torch.arange(256, device=logits.device).float().view(1, 256, 1, 1)).sum(1)


# =====================================================================================  code writers
class ConvPrior(nn.Module):
    """Gated masked-convolution PixelCNN over the code grid (Stage A's GatedLayer, Mask A then Mask B)."""
    def __init__(self, K, grid, channels=96, n_layers=6, kernel=3, first_kernel=3, embed_dim=32):
        super().__init__()
        self.K, self.grid = K, grid
        self.config = dict(kind='conv', K=K, grid=grid, channels=channels, n_layers=n_layers,
                           kernel=kernel, first_kernel=first_kernel, embed_dim=embed_dim)
        self.embed = nn.Embedding(K, embed_dim)
        layers = [GatedLayer(embed_dim, channels, first_kernel, 'A', 1, residual=False)]               # Mask A
        layers += [GatedLayer(channels, channels, kernel, 'B', 1, residual=True) for _ in range(n_layers - 1)]   # Mask B
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(channels, channels, 1), nn.ReLU(), nn.Conv2d(channels, K, 1))

    def forward(self, codes):
        """codes LongTensor [B,H,H] -> logits [B,K,H,H]; logits at cell i depend on codes before i only."""
        e = self.embed(codes.long()).permute(0, 3, 1, 2)
        c = e.new_zeros(e.shape[0], 1)                      # GatedLayer wants a conditioning vector; here it is constant zero
        v = h = e
        for layer in self.layers:
            v, h = layer(v, h, c)
        return self.head(h)


class CausalBlock(nn.Module):
    """Pre-LayerNorm Transformer block with causal self-attention."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.p = heads, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True)   # causal mask
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, N, d)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TransformerPrior(nn.Module):
    """Small causal Transformer over the H*H codes in raster order.
    Input = [START, c_0, ..., c_{N-2}] (shifted right), output position i predicts c_i from codes < i only."""
    def __init__(self, K, grid, d_model=128, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.K, self.grid, self.N = K, grid, grid * grid
        self.config = dict(kind='trf', K=K, grid=grid, d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout)
        self.tok = nn.Embedding(K + 1, d_model)                       # index K = START token
        self.pos = nn.Parameter(torch.randn(1, self.N, d_model) * 0.02)   # learned positional embedding
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, K)
        self.drop = nn.Dropout(dropout)

    def forward(self, codes):
        B = codes.shape[0]
        t = codes.long().flatten(1)                                           # [B, N] raster order
        inp = torch.cat([torch.full((B, 1), self.K, dtype=torch.long, device=t.device), t[:, :-1]], 1)   # shift right
        x = self.drop(self.tok(inp) + self.pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                                      # [B, N, K]
        return logits.permute(0, 2, 1).reshape(B, self.K, self.grid, self.grid)


def make_prior(config):
    c = dict(config); kind = c.pop('kind')
    return ConvPrior(**c) if kind == 'conv' else TransformerPrior(**c)


# =====================================================================================  Stage D helpers
def _root(root):
    r = Path(root) if root is not None else RUNS_ROOT
    assert r is not None, 'call set_runs_root(<drive_dir>/stageC/runs) first'
    return r


def load_vqvae(name, device='cuda', root=None):
    ck = torch.load(_root(root) / name / 'best.pt', map_location=device, weights_only=False)
    m = VQVAE(**ck['model_cfg']).to(device); m.load_state_dict(ck['model'])
    return m.eval()


def load_prior(name, device='cuda', root=None):
    ck = torch.load(_root(root) / name / 'best.pt', map_location=device, weights_only=False)
    m = make_prior(ck['model_cfg']).to(device); m.load_state_dict(ck['model'])
    return m.eval()


@torch.no_grad()
def encode_to_codes(vqvae, x, bs=500, amp=False):
    """integer images [N,28,28] -> LongTensor codes [N,H,H] (fp32 by default so that codes are exactly reproducible)."""
    vqvae.eval(); dev = next(vqvae.parameters()).device
    out = []
    for i in range(0, x.shape[0], bs):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and dev.type == 'cuda'):
            out.append(vqvae.encode(x[i:i + bs].to(dev)))
    return torch.cat(out)


@torch.no_grad()
def decode_codes(vqvae, codes, sample_pixels=False, temperature=1.0):
    """code grids [B,H,H] -> images [B,28,28]. Default: EXPECTED-VALUE image (float 0..255). sample_pixels=True: sampled ints."""
    vqvae.eval()
    logits = vqvae.decode_from_codes(codes.to(next(vqvae.parameters()).device)).float()
    if not sample_pixels:
        return expected_image(logits)
    probs = torch.softmax(logits / temperature, dim=1)
    B, _, H, W = probs.shape
    return torch.multinomial(probs.permute(0, 2, 3, 1).reshape(-1, 256), 1).view(B, H, W)


def _draw(logits, temperature):
    if temperature <= 0:
        return logits.argmax(-1)
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1).squeeze(1)


@torch.no_grad()
def _sample_clamped(prior, codes, known, temperature, amp):
    """Raster-order ancestral sampling of the code grid; positions with known=True keep their value.
    NAIVE loop: the whole network is re-run at every position (fine for 16-196 positions)."""
    prior.eval(); dev = next(prior.parameters()).device
    g = prior.grid
    codes = codes.to(dev).long().clone()
    for p in range(g * g):
        r, c = divmod(p, g)
        if known[p]:
            continue
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and dev.type == 'cuda'):
            logits = prior(codes)[:, :, r, c]
        codes[:, r, c] = _draw(logits.float(), temperature)
    return codes


def sample_codes(prior, n, temperature=1.0, amp=True):
    """n NEW code grids from the code writer (ancestral sampling, codes written one at a time)."""
    dev = next(prior.parameters()).device
    codes = torch.zeros(n, prior.grid, prior.grid, dtype=torch.long, device=dev)
    return _sample_clamped(prior, codes, [False] * (prior.grid ** 2), temperature, amp)


def sample_codes_from_prefix(prior, real_codes, t, temperature=1.0, amp=True):
    """Keep the first t codes (raster order) of each real grid and sample the remaining H*H - t.
    Used for the exposure-bias study in Stage D."""
    known = [p < t for p in range(prior.grid ** 2)]
    return _sample_clamped(prior, real_codes, known, temperature, amp)
