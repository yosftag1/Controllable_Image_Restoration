"""Text-Free DINOv2 -> Frozen SD-Turbo Visual-to-CrossAttn Projector & Fidelity Steering.

Maps dense DINOv2 spatial + global visual tokens directly into SD-Turbo's 77-token
OpenCLIP cross-attention manifold (`[B, 77, 1024]`) so frozen SD-Turbo understands
scene geometry, objects, faces, and materials without any text prompt.

Also maintains an empirically calibrated `fidelity_delta` direction
(`E[proj(clean) - proj(degraded)]`) for continuous, text-free fidelity steering:
    e_steered = proj(restored) + alpha * fidelity_delta
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CrossAttnResamplerBlock(nn.Module):
    """Lightweight Perceiver/Q-Former block: learned queries cross-attend to DINOv2 visual tokens."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

        hidden = int(dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, queries: torch.Tensor, vis_kv: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(queries)
        kv = self.norm_kv(vis_kv)
        ca_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        queries = queries + ca_out

        sa_in = self.norm_sa(queries)
        sa_out, _ = self.self_attn(sa_in, sa_in, sa_in, need_weights=False)
        queries = queries + sa_out

        queries = queries + self.mlp(self.norm_mlp(queries))
        return queries


class DINOv2VisualProjector(nn.Module):
    """Maps dense DINOv2 visual tokens -> SD-Turbo `[B, seq_len, cross_attn_dim]` cross-attention space."""

    def __init__(
        self,
        sem_spatial_dim: int,
        sem_global_dim: int,
        cross_attn_dim: int = 1024,
        prompt_seq_len: int = 77,
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        base_prompt_embeds: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.sem_spatial_dim = int(sem_spatial_dim)
        self.sem_global_dim = int(sem_global_dim)
        self.cross_attn_dim = int(cross_attn_dim)
        self.prompt_seq_len = int(prompt_seq_len)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)

        if base_prompt_embeds is not None:
            base_buf = base_prompt_embeds.detach().clone().float()
            self.prompt_seq_len = int(base_buf.shape[1])
            self.cross_attn_dim = int(base_buf.shape[2])
        else:
            base_buf = torch.zeros(1, self.prompt_seq_len, self.cross_attn_dim, dtype=torch.float32)

        self.register_buffer("base_prompt_embeds", base_buf)
        # Empirically calibrated steering vector: E[proj(clean) - proj(degraded)]
        self.register_buffer(
            "fidelity_delta",
            torch.zeros(1, self.prompt_seq_len, self.cross_attn_dim, dtype=torch.float32),
        )
        self.register_buffer("has_fidelity_delta", torch.tensor(False, dtype=torch.bool))

        self.spatial_in = nn.Sequential(
            nn.LayerNorm(self.sem_spatial_dim),
            nn.Linear(self.sem_spatial_dim, self.hidden_dim),
        )
        self.global_in = nn.Sequential(
            nn.LayerNorm(self.sem_global_dim),
            nn.Linear(self.sem_global_dim, self.hidden_dim),
        )
        self.queries = nn.Parameter(torch.randn(1, self.prompt_seq_len, self.hidden_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _CrossAttnResamplerBlock(dim=self.hidden_dim, num_heads=self.num_heads)
                for _ in range(self.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.cross_attn_dim)
        # Zero-init residual projection so step 0 starts cleanly on SD-Turbo's valid prompt manifold
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.residual_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def get_config_dict(self) -> dict:
        return {
            "sem_spatial_dim": self.sem_spatial_dim,
            "sem_global_dim": self.sem_global_dim,
            "cross_attn_dim": self.cross_attn_dim,
            "prompt_seq_len": self.prompt_seq_len,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
        }

    def forward(
        self,
        sem_tokens: torch.Tensor,
        sem_global: torch.Tensor,
        steer_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Project DINOv2 tokens into `[B, prompt_seq_len, cross_attn_dim]` with optional fidelity steering."""
        bsz = sem_tokens.shape[0]
        vis_sp = self.spatial_in(sem_tokens.float())
        vis_gl = self.global_in(sem_global.float()).unsqueeze(1)
        vis_kv = torch.cat([vis_gl, vis_sp], dim=1)

        q = self.queries.expand(bsz, -1, -1)
        for blk in self.blocks:
            q = blk(q, vis_kv)

        delta = self.out_proj(self.out_norm(q)) * self.residual_scale
        base = self.base_prompt_embeds.to(device=delta.device, dtype=delta.dtype).expand(bsz, -1, -1)
        emb = base + delta

        if abs(float(steer_alpha)) > 1e-5 and bool(self.has_fidelity_delta.item()):
            f_dir = self.fidelity_delta.to(device=emb.device, dtype=emb.dtype)
            emb = emb + float(steer_alpha) * f_dir
        return emb

    @torch.no_grad()
    def set_fidelity_delta(self, delta: torch.Tensor) -> None:
        """Store calibrated `E[proj(clean) - proj(degraded)]` steering direction."""
        d = delta.detach().float().to(self.fidelity_delta.device)
        if d.ndim == 2:
            d = d.unsqueeze(0)
        if d.shape != self.fidelity_delta.shape:
            raise ValueError(f"Expected fidelity_delta shape {tuple(self.fidelity_delta.shape)}, got {tuple(d.shape)}")
        self.fidelity_delta.copy_(d)
        self.has_fidelity_delta.fill_(True)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        device: Optional[torch.device] = None,
        base_prompt_embeds: Optional[torch.Tensor] = None,
    ) -> "DINOv2VisualProjector":
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg = ckpt.get("projector_config")
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid visual projector checkpoint (missing 'projector_config'): {ckpt_path}")
        proj = cls(
            sem_spatial_dim=int(cfg["sem_spatial_dim"]),
            sem_global_dim=int(cfg["sem_global_dim"]),
            cross_attn_dim=int(cfg["cross_attn_dim"]),
            prompt_seq_len=int(cfg["prompt_seq_len"]),
            hidden_dim=int(cfg.get("hidden_dim", 512)),
            num_layers=int(cfg.get("num_layers", 2)),
            num_heads=int(cfg.get("num_heads", 8)),
            base_prompt_embeds=base_prompt_embeds,
        )
        state = ckpt.get("state_dict") or ckpt
        proj.load_state_dict(state, strict=False)
        if device is not None:
            proj = proj.to(device)
        proj.eval()
        return proj
