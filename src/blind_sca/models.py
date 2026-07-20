from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MlpAE(nn.Module):
    def __init__(self, input_len: int, latent_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_len, 256),
            nn.GELU(),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, input_len),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.squeeze(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decoder(z).unsqueeze(1)
        return recon, z


class ConvAE(nn.Module):
    def __init__(self, input_len: int, latent_dim: int = 32):
        super().__init__()
        self.input_len = int(input_len)
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=2, padding=4),
            nn.GELU(),
            nn.Conv1d(16, 32, 9, stride=2, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, 9, stride=2, padding=4),
            nn.GELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.input_len)
            feat = self.enc(dummy)
        self.shape = tuple(feat.shape[1:])
        flat = int(torch.tensor(self.shape).prod())
        self.to_latent = nn.Linear(flat, latent_dim)
        self.from_latent = nn.Linear(latent_dim, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 9, stride=2, padding=4, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 16, 9, stride=2, padding=4, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(16, 1, 9, stride=2, padding=4, output_padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(torch.flatten(self.enc(x), 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        feat = self.from_latent(z).view(z.shape[0], *self.shape)
        recon = self.dec(feat)
        if recon.shape[-1] != self.input_len:
            recon = F.interpolate(recon, size=self.input_len, mode="linear", align_corners=False)
        return recon, z


class AttentionAE(nn.Module):
    def __init__(self, input_len: int, latent_dim: int = 32, patch_len: int = 10, heads: int = 4):
        super().__init__()
        self.input_len = int(input_len)
        self.patch_len = max(2, int(patch_len))
        self.n_tokens = math.ceil(self.input_len / self.patch_len)
        self.padded_len = self.n_tokens * self.patch_len
        dim = 64
        self.proj = nn.Linear(self.patch_len, dim)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=128, batch_first=True, activation="gelu")
        self.encoder_block = nn.TransformerEncoder(layer, num_layers=2)
        self.to_latent = nn.Linear(dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, dim)
        self.dec = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, self.padded_len))
        self.last_token_energy: torch.Tensor | None = None

    def _patches(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] < self.padded_len:
            x = F.pad(x, (0, self.padded_len - x.shape[-1]))
        return x[:, 0, : self.padded_len].view(x.shape[0], self.n_tokens, self.patch_len)

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.proj(self._patches(x)) + self.pos
        out = self.encoder_block(tok)
        self.last_token_energy = out.detach().pow(2).mean(dim=2)
        return out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_tokens(x)
        return self.to_latent(tokens.mean(dim=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        hidden = self.from_latent(z)
        recon = self.dec(hidden)[:, None, : self.input_len]
        return recon, z

    def attention_importance(self, data: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
        scores = []
        self.eval()
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                _ = self(data[start : start + batch_size])
                if self.last_token_energy is not None:
                    scores.append(self.last_token_energy.cpu())
        if not scores:
            return torch.zeros(self.input_len)
        token_score = torch.cat(scores, dim=0).mean(dim=0)
        expanded = token_score.repeat_interleave(self.patch_len)[: self.input_len]
        return expanded


class ConvVAE(ConvAE):
    def __init__(self, input_len: int, latent_dim: int = 32):
        super().__init__(input_len, latent_dim * 2)
        self.latent_dim = latent_dim

    def encode_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = super().encode(x)
        mu, logvar = stats[:, : self.latent_dim], stats[:, self.latent_dim :]
        return mu, logvar.clamp(-8.0, 6.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_stats(x)[0]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_stats(x)
        z = self.reparameterize(mu, logvar)
        feat = self.from_latent(z).view(z.shape[0], *self.shape)
        recon = self.dec(feat)
        if recon.shape[-1] != self.input_len:
            recon = F.interpolate(recon, size=self.input_len, mode="linear", align_corners=False)
        return recon, mu, logvar, z


class MlpVAE(MlpAE):
    def __init__(self, input_len: int, latent_dim: int = 32):
        super().__init__(input_len, latent_dim * 2)
        self.latent_dim = latent_dim

    def encode_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self.encoder(x.squeeze(1))
        mu, logvar = stats[:, : self.latent_dim], stats[:, self.latent_dim :]
        return mu, logvar.clamp(-8.0, 6.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_stats(x)[0]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_stats(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z).unsqueeze(1)
        return recon, mu, logvar, z


class AttentionVAE(AttentionAE):
    def __init__(self, input_len: int, latent_dim: int = 32, patch_len: int = 10, heads: int = 4):
        super().__init__(input_len, latent_dim * 2, patch_len=patch_len, heads=heads)
        self.latent_dim = latent_dim

    def encode_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self.to_latent(self.encode_tokens(x).mean(dim=1))
        mu, logvar = stats[:, : self.latent_dim], stats[:, self.latent_dim :]
        return mu, logvar.clamp(-8.0, 6.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_stats(x)[0]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_stats(x)
        z = self.reparameterize(mu, logvar)
        hidden = self.from_latent(z)
        recon = self.dec(hidden)[:, None, : self.input_len]
        return recon, mu, logvar, z


def build_model(kind: str, input_len: int, latent_dim: int) -> nn.Module:
    if kind == "ae_mlp":
        return MlpAE(input_len, latent_dim)
    if kind == "ae_conv":
        return ConvAE(input_len, latent_dim)
    if kind == "ae_attention":
        return AttentionAE(input_len, latent_dim)
    if kind == "vae_mlp":
        return MlpVAE(input_len, latent_dim)
    if kind == "vae_conv":
        return ConvVAE(input_len, latent_dim)
    if kind == "vae_attention":
        return AttentionVAE(input_len, latent_dim)
    raise ValueError(f"unknown model kind {kind!r}")


def is_vae(kind: str) -> bool:
    return kind.startswith("vae_")

