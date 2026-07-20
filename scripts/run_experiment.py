#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from blind_sca.aes import AES128_KEY
from blind_sca.joint import estimate_noise_std, score_experiment_pois
from blind_sca.plots import (
    plot_importance_with_pois,
    plot_joint_distribution_3d,
    plot_pois_on_waveform,
    plot_rank_summary,
)
from blind_sca.selection import cpa_selection, model_score_selection, variance_selection
from blind_sca.training import TrainConfig, attention_importance, gradient_importance, reconstruction_importance, train_auto_model
from blind_sca.utils import ensure_dir, load_dataset, moving_average, normalize01, set_seed, standardize_train_apply, write_csv, write_json


def parse_region(text: str) -> tuple[int, int]:
    lo, hi = text.split(":")
    return int(lo), int(hi)


def experiment_dir(name: str, mode: str) -> Path:
    return ROOT / "experiments" / f"{name}_{mode}"


def full_score_from_crop(score: np.ndarray, region: tuple[int, int], trace_len: int) -> np.ndarray:
    out = np.zeros(trace_len, dtype=np.float64)
    out[region[0] : region[1]] = score
    return out


def run_baseline(args) -> None:
    textin, _, trace = load_dataset(ROOT / "data")
    use_regions = args.domain == "crop"
    outdir = experiment_dir(args.experiment, args.domain)
    figdir = ensure_dir(outdir / "fig")
    if args.experiment == "variance":
        m_pois, y_pois, m_score, y_score = variance_selection(
            trace, args.n_select, args.m_region, args.y_region, args.min_distance, use_regions
        )
        selector_extra = []
    elif args.experiment == "cpa":
        m_pois, y_pois, m_score, y_score, selector_extra = cpa_selection(
            trace, textin, args.n_select, args.m_region, args.y_region, args.min_distance, use_regions
        )
        write_csv(outdir / "cpa_selector_keys.csv", selector_extra)
    else:
        raise ValueError(args.experiment)

    noise_std = estimate_noise_std(trace, args.n_noise, args.noise_percentile)
    rows, sign_rows = score_experiment_pois(trace, m_pois, y_pois, args.n_score, noise_std)
    write_csv(outdir / "key_ranks.csv", rows)
    write_csv(outdir / "global_sign_summary.csv", sign_rows)
    write_json(
        outdir / "summary.json",
        {
            "experiment": args.experiment,
            "domain": args.domain,
            "m_region": list(args.m_region),
            "y_region": list(args.y_region),
            "m_pois": m_pois,
            "y_pois": y_pois,
            "n_select": args.n_select,
            "n_score": args.n_score,
            "noise_std": noise_std,
            "selected_exact_true_rank0": sum(int(r["true_rank"]) == 0 for r in rows),
            "selected_true_or_complement_rank0": sum(int(r["true_or_complement_rank"]) == 0 for r in rows),
            "best_global_sign": sign_rows[0] if sign_rows else None,
        },
    )

    plot_pois_on_waveform(figdir / "poi_on_waveform.png", trace, m_pois, y_pois, args.m_region, args.y_region, args.experiment)
    plot_importance_with_pois(
        figdir / "importance_and_pois.png",
        trace,
        {args.experiment: (m_score, y_score)},
        {args.experiment: m_pois},
        {args.experiment: y_pois},
        args.m_region,
        args.y_region,
        f"{args.experiment} importance and selected POIs",
    )
    plot_rank_summary(figdir / "key_rank_summary.png", rows, f"{args.experiment} key ranks")
    for row in rows:
        if args.max_distribution_figs >= 16 or int(row["byte"]) < args.max_distribution_figs:
            plot_joint_distribution_3d(
                figdir / "joint_distribution_3d" / f"byte_{int(row['byte']):02d}.png",
                trace,
                row,
                args.n_score,
                noise_std,
                f"{args.experiment} byte {int(row['byte'])}",
            )
    write_report(outdir, args.experiment, args.domain, m_pois, y_pois, rows, sign_rows)


def run_model(args) -> None:
    _, _, trace = load_dataset(ROOT / "data")
    use_regions = args.domain == "crop"
    outdir = experiment_dir(args.experiment, args.domain)
    figdir = ensure_dir(outdir / "fig")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    trace_len = trace.shape[1]
    n_train = min(args.n_train, trace.shape[0])
    n_xai = min(args.n_xai, trace.shape[0])

    score_maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    selected_by_map: dict[str, tuple[list[int], list[int]]] = {}
    histories = {}
    for label, region in [("m", args.m_region), ("y", args.y_region)]:
        lo, hi = region if use_regions else (0, trace_len)
        train_raw = np.asarray(trace[:n_train, lo:hi], dtype=np.float64)
        xai_raw = np.asarray(trace[:n_xai, lo:hi], dtype=np.float64)
        train_data, mean, std = standardize_train_apply(train_raw, train_raw)
        xai_data = ((xai_raw - mean) / std).astype(np.float32)
        cfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            latent_dim=args.latent_dim,
            beta=args.beta,
            denoise_std=args.denoise_std,
        )
        model, history = train_auto_model(args.experiment, train_data, cfg, device)
        histories[label] = history
        torch.save(model.state_dict(), outdir / f"{label}_{args.experiment}.pt")
        maps = {
            "encoder_gradxinput": gradient_importance(model, args.experiment, xai_data, device, "encoder", args.xai_batch_size),
            "decoder_gradxinput": gradient_importance(model, args.experiment, xai_data, device, "decoder", args.xai_batch_size),
            "reconstruction_error": reconstruction_importance(model, args.experiment, xai_data, device, args.xai_batch_size),
        }
        att = attention_importance(model, xai_data, device, args.xai_batch_size)
        if att is not None:
            maps["attention_energy"] = att
        for map_name, score in maps.items():
            full = full_score_from_crop(moving_average(score, args.score_smooth), (lo, hi), trace_len)
            if map_name not in score_maps:
                score_maps[map_name] = (np.zeros(trace_len), np.zeros(trace_len))
            m_prev, y_prev = score_maps[map_name]
            if label == "m":
                score_maps[map_name] = (full, y_prev)
            else:
                score_maps[map_name] = (m_prev, full)

    all_rows = []
    noise_std = estimate_noise_std(trace, args.n_noise, args.noise_percentile)
    for map_name, (m_score, y_score) in score_maps.items():
        m_pois, y_pois = model_score_selection(
            normalize01(m_score),
            normalize01(y_score),
            args.m_region,
            args.y_region,
            args.min_distance,
            use_regions,
        )
        selected_by_map[map_name] = (m_pois, y_pois)
        rows, sign_rows = score_experiment_pois(trace, m_pois, y_pois, args.n_score, noise_std)
        for row in rows:
            row["map"] = map_name
        write_csv(outdir / f"{map_name}_key_ranks.csv", rows)
        write_csv(outdir / f"{map_name}_global_sign_summary.csv", sign_rows)
        all_rows.extend(rows)
        plot_pois_on_waveform(figdir / f"{map_name}_poi_on_waveform.png", trace, m_pois, y_pois, args.m_region, args.y_region, map_name)
        plot_rank_summary(figdir / f"{map_name}_key_rank_summary.png", rows, f"{args.experiment} {map_name} key ranks")
        for row in rows:
            if args.max_distribution_figs >= 16 or int(row["byte"]) < args.max_distribution_figs:
                plot_joint_distribution_3d(
                    figdir / "joint_distribution_3d" / map_name / f"byte_{int(row['byte']):02d}.png",
                    trace,
                    row,
                    args.n_score,
                    noise_std,
                    f"{args.experiment} {map_name} byte {int(row['byte'])}",
                )

    plot_importance_with_pois(
        figdir / "importance_and_pois.png",
        trace,
        score_maps,
        {k: v[0] for k, v in selected_by_map.items()},
        {k: v[1] for k, v in selected_by_map.items()},
        args.m_region,
        args.y_region,
        f"{args.experiment} XAI maps and selected POIs",
    )
    write_csv(outdir / "all_map_key_ranks.csv", all_rows)
    write_json(
        outdir / "summary.json",
        {
            "experiment": args.experiment,
            "domain": args.domain,
            "device": str(device),
            "m_region": list(args.m_region),
            "y_region": list(args.y_region),
            "maps": list(score_maps.keys()),
            "selected_pois": {k: {"m": v[0], "y": v[1]} for k, v in selected_by_map.items()},
            "n_train": n_train,
            "n_xai": n_xai,
            "n_score": args.n_score,
            "histories": histories,
        },
    )
    write_model_report(outdir, args.experiment, args.domain, selected_by_map, score_maps.keys(), all_rows)


def write_report(outdir: Path, experiment: str, domain: str, m_pois: list[int], y_pois: list[int], rows: list[dict], sign_rows: list[dict]) -> None:
    lines = [
        f"# {experiment} AES Blind SCA",
        "",
        f"- domain: `{domain}`",
        f"- exact true-key rank 0: `{sum(int(r['true_rank']) == 0 for r in rows)}/16`",
        f"- true-or-complement rank 0: `{sum(int(r['true_or_complement_rank']) == 0 for r in rows)}/16`",
        "",
        "## Figures",
        "",
        "- `fig/poi_on_waveform.png`",
        "- `fig/importance_and_pois.png`",
        "- `fig/key_rank_summary.png`",
        "- `fig/joint_distribution_3d/`",
        "",
        "## Selected POIs",
        "",
        f"- m: `{', '.join(map(str, m_pois))}`",
        f"- y: `{', '.join(map(str, y_pois))}`",
        "",
        "## Global Sign Summary",
        "",
        "| sign m | sign y | exact rank0 | true-or-complement rank0 | median TC rank | mean confidence |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sign_rows:
        lines.append(
            f"| {row['sign_m']:.0f} | {row['sign_y']:.0f} | {row['exact_true_rank0']}/16 | "
            f"{row['true_or_complement_rank0']}/16 | {row['median_true_or_complement_rank']:.1f} | {row['mean_confidence']:.2f} |"
        )
    lines += [
        "",
        "## Per Byte",
        "",
        "| byte | m POI | y POI | true key | best key | true rank | complement rank | TC rank |",
        "|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {int(row['byte'])} | {int(row['m_poi'])} | {int(row['y_poi'])} | "
            f"`0x{int(row['true_key']):02x}` | `0x{int(row['best_key']):02x}` | {int(row['true_rank'])} | "
            f"{int(row['complement_rank'])} | {int(row['true_or_complement_rank'])} |"
        )
    (outdir / "report.md").write_text("\n".join(lines) + "\n")


def write_model_report(outdir: Path, experiment: str, domain: str, selected_by_map: dict, map_names, rows: list[dict]) -> None:
    lines = [
        f"# {experiment} AES Blind SCA",
        "",
        f"- domain: `{domain}`",
        f"- maps: `{', '.join(map_names)}`",
        "",
        "## Figures",
        "",
        "- `fig/importance_and_pois.png`",
        "- per-map `fig/*_poi_on_waveform.png`",
        "- per-map `fig/*_key_rank_summary.png`",
        "- per-map `fig/joint_distribution_3d/<map>/`",
        "",
        "## Map Summary",
        "",
        "| map | exact rank0 | true-or-complement rank0 | selected m POIs | selected y POIs |",
        "|---|---:|---:|---|---|",
    ]
    for map_name in map_names:
        rs = [r for r in rows if r["map"] == map_name]
        m_pois, y_pois = selected_by_map[map_name]
        lines.append(
            f"| `{map_name}` | {sum(int(r['true_rank']) == 0 for r in rs)}/16 | "
            f"{sum(int(r['true_or_complement_rank']) == 0 for r in rs)}/16 | "
            f"`{', '.join(map(str, m_pois))}` | `{', '.join(map(str, y_pois))}` |"
        )
    lines += [
        "",
        "## Per Byte",
        "",
        "| map | byte | m POI | y POI | true key | best key | true rank | complement rank | TC rank |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['map']}` | {int(row['byte'])} | {int(row['m_poi'])} | {int(row['y_poi'])} | "
            f"`0x{int(row['true_key']):02x}` | `0x{int(row['best_key']):02x}` | {int(row['true_rank'])} | "
            f"{int(row['complement_rank'])} | {int(row['true_or_complement_rank'])} |"
        )
    (outdir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AES blind SCA POI-selection and joint-distribution experiments.")
    parser.add_argument("--experiment", required=True, choices=["variance", "cpa", "ae_mlp", "ae_conv", "ae_attention", "vae_mlp", "vae_conv", "vae_attention"])
    parser.add_argument("--domain", choices=["crop", "full"], default="crop")
    parser.add_argument("--m-region", type=parse_region, default=(84, 584))
    parser.add_argument("--y-region", type=parse_region, default=(1140, 1840))
    parser.add_argument("--n-select", type=int, default=8000)
    parser.add_argument("--n-score", type=int, default=30000)
    parser.add_argument("--n-noise", type=int, default=8000)
    parser.add_argument("--noise-percentile", type=float, default=20.0)
    parser.add_argument("--min-distance", type=int, default=20)
    parser.add_argument("--max-distribution-figs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--n-xai", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--xai-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--beta", type=float, default=1e-3)
    parser.add_argument("--denoise-std", type=float, default=0.0)
    parser.add_argument("--score-smooth", type=int, default=3)
    args = parser.parse_args()
    set_seed(args.seed)
    ensure_dir(experiment_dir(args.experiment, args.domain))
    if args.experiment in {"variance", "cpa"}:
        run_baseline(args)
    else:
        run_model(args)
    print(experiment_dir(args.experiment, args.domain))


if __name__ == "__main__":
    main()

