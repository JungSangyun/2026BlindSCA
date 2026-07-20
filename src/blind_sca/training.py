from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .models import AttentionAE, AttentionVAE, build_model, is_vae
from .utils import normalize01


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    latent_dim: int = 32
    beta: float = 1e-3
    denoise_std: float = 0.0


def train_auto_model(kind: str, data: np.ndarray, cfg: TrainConfig, device: torch.device):
    model = build_model(kind, data.shape[1], cfg.latent_dim).to(device)
    tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(1)
    loader = DataLoader(TensorDataset(tensor), batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        rec_total = 0.0
        kl_total = 0.0
        n = 0
        for (x_cpu,) in loader:
            x = x_cpu.to(device, non_blocking=True)
            inp = x + cfg.denoise_std * torch.randn_like(x) if cfg.denoise_std > 0 else x
            opt.zero_grad(set_to_none=True)
            if is_vae(kind):
                recon, mu, logvar, _ = model(inp)
                rec = F.mse_loss(recon, x)
                kl = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))
                loss = rec + cfg.beta * kl
            else:
                recon, _ = model(inp)
                rec = F.mse_loss(recon, x)
                kl = torch.tensor(0.0, device=device)
                loss = rec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            b = x.shape[0]
            total += float(loss.detach()) * b
            rec_total += float(rec.detach()) * b
            kl_total += float(kl.detach()) * b
            n += b
        history.append({"epoch": epoch, "loss": total / n, "recon": rec_total / n, "kl": kl_total / n})
    return model, history


def _encoder_target(model, kind: str, x: torch.Tensor) -> torch.Tensor:
    if is_vae(kind):
        mu, logvar = model.encode_stats(x)
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        return kl.mean()
    z = model.encode(x)
    return z.pow(2).mean()


def gradient_importance(model, kind: str, data: np.ndarray, device: torch.device, target: str, batch_size: int = 128) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(1)
    accum = np.zeros(data.shape[1], dtype=np.float64)
    n = 0
    for start in range(0, len(tensor), batch_size):
        x = tensor[start : start + batch_size].to(device).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        if target == "encoder":
            score = _encoder_target(model, kind, x)
        elif target == "decoder":
            if is_vae(kind):
                recon, _, _, _ = model(x)
            else:
                recon, _ = model(x)
            score = (recon - x).pow(2).mean()
        else:
            raise ValueError(target)
        grad = torch.autograd.grad(score, x, retain_graph=False, create_graph=False)[0]
        attr = (grad * x).abs().detach().cpu().numpy()[:, 0, :]
        accum += attr.sum(axis=0)
        n += attr.shape[0]
    return normalize01(accum / max(n, 1))


@torch.no_grad()
def reconstruction_importance(model, kind: str, data: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(1)
    accum = np.zeros(data.shape[1], dtype=np.float64)
    n = 0
    for start in range(0, len(tensor), batch_size):
        x = tensor[start : start + batch_size].to(device)
        if is_vae(kind):
            recon, _, _, _ = model(x)
        else:
            recon, _ = model(x)
        err = (recon - x).pow(2).detach().cpu().numpy()[:, 0, :]
        accum += err.sum(axis=0)
        n += err.shape[0]
    return normalize01(accum / max(n, 1))


def attention_importance(model, data: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray | None:
    if not isinstance(model, (AttentionAE, AttentionVAE)):
        return None
    tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(1).to(device)
    return normalize01(model.attention_importance(tensor, batch_size=batch_size).cpu().numpy())

