"""
Class-conditional Gated PixelCNN for small single-channel images.

Design follows
  * A. van den Oord et al., "Conditional Image Generation with PixelCNN Decoders", NeurIPS 2016
    (vertical/horizontal stacks, gated activations, class conditioning inside the gates),
  * A. van den Oord et al., "Pixel Recurrent Neural Networks", ICML 2016 (Mask A / Mask B).
Written from scratch for the CSE 755 PixAR-Lite project.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VerticalConv(nn.Conv2d):
    """Vertical-stack convolution, kernel (k//2+1) x k.

    We pad k//2 on the left/right/top and 0 on the bottom, so the output at row r is computed from
    input rows r-k//2 ... r  (INCLUDING row r itself, full width). That is "legal" only because the
    result is shifted down one row before it reaches the horizontal stack (see GatedLayer)."""
    def __init__(self, in_ch, out_ch, k):
        super().__init__(in_ch, out_ch, kernel_size=(k // 2 + 1, k), padding=0)
        self.pad = (k // 2, k // 2, k // 2, 0)          # (left, right, top, bottom)

    def forward(self, x):
        return super().forward(F.pad(x, self.pad))


class HorizontalMaskedConv(nn.Conv2d):
    """Horizontal-stack convolution, kernel 1 x (k//2+1), looks at the current row only.

    The last tap is the CURRENT pixel's position.
      mask_type 'A' (first layer): that tap is zeroed -> the pixel cannot see itself.
      mask_type 'B' (later layers): all taps allowed.
    The mask is a registered buffer and is multiplied into the weight on EVERY forward pass."""
    def __init__(self, in_ch, out_ch, k, mask_type):
        assert mask_type in ('A', 'B')
        kw = k // 2 + 1
        super().__init__(in_ch, out_ch, kernel_size=(1, kw), padding=0)
        mask = torch.ones(1, 1, 1, kw)
        if mask_type == 'A':
            mask[..., -1] = 0.0
        self.register_buffer('mask', mask)
        self.left_pad = kw - 1

    def forward(self, x):
        x = F.pad(x, (self.left_pad, 0, 0, 0))           # pad on the left only
        return F.conv2d(x, self.weight * self.mask, self.bias)


def gate(x):
    """Gated activation: split channels in two halves, tanh(a) * sigmoid(b)."""
    a, b = x.chunk(2, dim=1)
    return torch.tanh(a) * torch.sigmoid(b)


class GatedLayer(nn.Module):
    """One gated layer with a vertical and a horizontal stack.

        v_in --VerticalConv--(+class)--> v_feat --gate--> v_out            (vertical stack)
                                           |
                                   shift down 1 row
                                           |
        h_in --HMaskedConv-----(+ 1x1(shifted v_feat) + class)--gate--1x1--(+h_in)--> h_out
    """
    def __init__(self, in_ch, ch, k, mask_type, cond_dim, residual):
        super().__init__()
        self.v_conv = VerticalConv(in_ch, 2 * ch, k)
        self.h_conv = HorizontalMaskedConv(in_ch, 2 * ch, k, mask_type)
        self.v_to_h = nn.Conv2d(2 * ch, 2 * ch, 1)       # vertical -> horizontal link
        self.h_out = nn.Conv2d(ch, ch, 1)
        self.cond_v = nn.Linear(cond_dim, 2 * ch, bias=False)   # class embedding -> gate (vertical)
        self.cond_h = nn.Linear(cond_dim, 2 * ch, bias=False)   # class embedding -> gate (horizontal)
        self.residual = residual

    def forward(self, v, h, c):
        v_feat = self.v_conv(v) + self.cond_v(c)[:, :, None, None]
        # shift down by one row: row r now holds the vertical features of row r-1 (rows < r only)
        v_shift = F.pad(v_feat, (0, 0, 1, 0))[:, :, :-1, :]
        h_feat = self.h_conv(h) + self.v_to_h(v_shift) + self.cond_h(c)[:, :, None, None]
        h_new = self.h_out(gate(h_feat))
        if self.residual:
            h_new = h + h_new
        return gate(v_feat), h_new


class GatedPixelCNN(nn.Module):
    """forward(x, labels) -> logits [B, n_levels, H, W]  (n_levels = 256 for 8-bit pixels).

    x       : integer image [B, H, W] with values 0..n_levels-1 (or an already scaled float image in [-1, 1])
    labels  : LongTensor [B] with values 0..n_classes-1, or None (= unconditional)
    """
    def __init__(self, n_levels=256, n_classes=10, channels=96, n_layers=10, kernel=3,
                 first_kernel=7, embed_dim=32, label_drop=0.1, image_size=28):
        super().__init__()
        assert kernel % 2 == 1 and first_kernel % 2 == 1 and first_kernel >= 3 and n_layers >= 2
        # saved in checkpoints so load_model() can rebuild the network
        self.config = dict(n_levels=n_levels, n_classes=n_classes, channels=channels, n_layers=n_layers,
                           kernel=kernel, first_kernel=first_kernel, embed_dim=embed_dim,
                           label_drop=label_drop, image_size=image_size)
        self.n_levels, self.n_classes, self.label_drop, self.image_size = n_levels, n_classes, label_drop, image_size

        # index n_classes is the extra "no label" embedding used for unconditional modelling
        self.embed = nn.Embedding(n_classes + 1, embed_dim)

        layers = [GatedLayer(1, channels, first_kernel, 'A', embed_dim, residual=False)]   # Mask A
        layers += [GatedLayer(channels, channels, kernel, 'B', embed_dim, residual=True)   # Mask B
                   for _ in range(n_layers - 1)]
        self.layers = nn.ModuleList(layers)
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(channels, channels, 1),
                                  nn.ReLU(), nn.Conv2d(channels, n_levels, 1))

    def _class_vector(self, labels, batch, device):
        if labels is None:
            labels = torch.full((batch,), self.n_classes, dtype=torch.long, device=device)
        else:
            labels = labels.to(device)
            if self.training and self.label_drop > 0:          # label dropout (training only)
                drop = torch.rand(batch, device=device) < self.label_drop
                labels = torch.where(drop, torch.full_like(labels, self.n_classes), labels)
        return self.embed(labels)

    def forward(self, x, labels=None):
        if not x.is_floating_point():                            # ints 0..L-1 -> floats in [-1, 1]
            x = x.to(self.embed.weight.dtype) / (self.n_levels - 1) * 2.0 - 1.0
        c = self._class_vector(labels, x.shape[0], x.device)
        v = h = x.unsqueeze(1)                                   # [B, 1, H, W]
        for layer in self.layers:
            v, h = layer(v, h, c)
        return self.head(h)                                      # logits [B, n_levels, H, W]

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
