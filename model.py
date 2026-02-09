"""DiT-Small: shared generator architecture for both drifting and flow matching."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- building blocks ---


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * (x.shape[-1] ** 0.5) * self.g


def rope_2d(h, w, dim, theta=10000.0):
    """Precompute 2D rotary position embeddings. Returns (h*w, dim) complex."""
    half = dim // 4  # half for each spatial dim
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    ys = torch.arange(h, dtype=torch.float32)
    xs = torch.arange(w, dtype=torch.float32)
    fy = torch.outer(ys, freqs)  # (h, half)
    fx = torch.outer(xs, freqs)  # (w, half)
    # broadcast to (h, w, half) then flatten
    fy = fy.unsqueeze(1).expand(h, w, half).reshape(h * w, half)
    fx = fx.unsqueeze(0).expand(h, w, half).reshape(h * w, half)
    freqs = torch.cat([fy, fx], dim=-1)  # (h*w, dim//2)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x, freqs):
    """Apply rotary embeddings. x: (B, heads, N, head_dim), freqs: (N, head_dim//2)."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs = freqs.to(x.device)
    out = torch.view_as_real(xc * freqs.unsqueeze(0).unsqueeze(0)).flatten(-2)
    return out.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        # attention
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        # feedforward
        self.mlp = SwiGLU(
            dim, int(dim * mlp_ratio * 2 / 3)
        )  # SwiGLU has 3 weight matrices

        # adaLN-Zero: 6 modulation params (shift1, scale1, gate1, shift2, scale2, gate2)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )

    def forward(self, x, c, freqs):
        # adaLN modulation
        mods = self.adaLN(c).unsqueeze(1).chunk(6, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2 = mods

        # attention
        h = self.norm1(x) * (1 + scale1) + shift1
        B, N, D = h.shape
        qkv = (
            self.qkv(h)
            .reshape(B, N, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, freqs), apply_rope(k, freqs)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(B, N, D)
        h = self.proj(h)
        x = x + gate1 * h

        # feedforward
        h = self.norm2(x) * (1 + scale2) + shift2
        h = self.mlp(h)
        x = x + gate2 * h
        return x


class DiT(nn.Module):
    """Diffusion / Drifting Transformer -- Small config for CIFAR-10.

    Input:  noise (B, C_in, H, W) + class label (B,) + optional timestep (B,)
    Output: image (B, 3, 32, 32)
    """

    def __init__(
        self,
        image_size=32,
        patch_size=4,
        in_channels=3,
        dim=384,
        depth=12,
        heads=6,
        num_classes=10,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_tokens = self.grid_size**2
        patch_dim = in_channels * patch_size * patch_size

        # patchify
        self.proj_in = nn.Linear(patch_dim, dim)

        # conditioning embeddings
        self.class_emb = nn.Embedding(num_classes + 1, dim)  # +1 for unconditional
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # sinusoidal timestep embedding
        self.register_buffer("time_freqs", self._sinusoidal_freqs(dim))

        # transformer
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)]
        )

        # final layer: adaLN + linear
        self.final_norm = RMSNorm(dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.proj_out = nn.Linear(dim, patch_dim)

        # precompute RoPE
        self.register_buffer(
            "freqs", rope_2d(self.grid_size, self.grid_size, dim // heads)
        )

        self._init_weights()

    def _sinusoidal_freqs(self, dim):
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / half)
        )
        return freqs

    def _timestep_emb(self, t):
        """t: (B,) float in [0,1] -> (B, dim) embedding."""
        args = t.unsqueeze(-1).float() * self.time_freqs.unsqueeze(0) * 1000.0
        return torch.cat([args.cos(), args.sin()], dim=-1)

    def _init_weights(self):
        # zero-init adaLN output layers and final proj
        for block in self.blocks:
            nn.init.zeros_(block.adaLN[-1].weight)
            nn.init.zeros_(block.adaLN[-1].bias)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def patchify(self, x):
        """(B, C, H, W) -> (B, N, patch_dim)"""
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, self.num_tokens, -1)
        return x

    def unpatchify(self, x, channels=3):
        """(B, N, patch_dim) -> (B, C, H, W)"""
        B = x.shape[0]
        p = self.patch_size
        g = self.grid_size
        x = x.reshape(B, g, g, channels, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(B, channels, g * p, g * p)
        return x

    def forward(self, noise, class_labels, t=None):
        """
        noise: (B, 3, 32, 32) gaussian noise
        class_labels: (B,) int class indices
        t: (B,) float timestep in [0,1], None for drifting model
        """
        # patchify + project
        x = self.proj_in(self.patchify(noise))

        # conditioning
        c = self.class_emb(class_labels)
        if t is not None:
            c = c + self.time_mlp(self._timestep_emb(t))

        # transformer blocks
        for block in self.blocks:
            x = block(x, c, self.freqs)

        # final layer
        mods = self.final_adaLN(c).unsqueeze(1).chunk(2, dim=-1)
        shift, scale = mods
        x = self.final_norm(x) * (1 + scale) + shift
        x = self.proj_out(x)

        return self.unpatchify(x)


def ema_update(ema_model, model, decay=0.9995):
    """In-place EMA update of parameters."""
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1 - decay)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DiT().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"DiT-Small params: {n_params:,} ({n_params / 1e6:.1f}M)")
    print(f"grid: {model.grid_size}x{model.grid_size} = {model.num_tokens} tokens")

    # test forward (drifting mode, no timestep)
    noise = torch.randn(4, 3, 32, 32, device=device)
    labels = torch.randint(0, 10, (4,), device=device)
    out = model(noise, labels)
    print(f"drifting forward: noise {noise.shape} -> out {out.shape}")

    # test forward (flow mode, with timestep)
    t = torch.rand(4, device=device)
    out_flow = model(noise, labels, t=t)
    print(
        f"flow forward:     noise {noise.shape} + t {t.shape} -> out {out_flow.shape}"
    )

    # gradient check
    loss = out.sum()
    loss.backward()
    grad_norm = (
        sum(p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    )
    print(f"grad norm: {grad_norm:.4f}")
