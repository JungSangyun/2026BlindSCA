#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    lines = [
        "# 2026Blind Experiment Index",
        "",
        "This file is generated from `experiments/*/summary.json` and per-experiment rank CSV files.",
        "",
        "| experiment | domain | maps | n_score | selected exact rank0 | selected TC rank0 | report |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for summary_path in sorted((ROOT / "experiments").glob("*/summary.json")):
        outdir = summary_path.parent
        summary = json.loads(summary_path.read_text())
        exp = summary.get("experiment", outdir.name)
        domain = summary.get("domain", "")
        maps = ",".join(summary.get("maps", [])) if "maps" in summary else "-"
        n_score = summary.get("n_score", "")
        rows = read_rows(outdir / "key_ranks.csv")
        if not rows:
            rows = read_rows(outdir / "all_map_key_ranks.csv")
        exact = sum(int(r.get("true_rank", 999)) == 0 for r in rows)
        tc = sum(int(r.get("true_or_complement_rank", 999)) == 0 for r in rows)
        denom = len(rows) if rows else 0
        report = outdir.relative_to(ROOT) / "report.md"
        lines.append(f"| `{exp}` | `{domain}` | `{maps}` | {n_score} | {exact}/{denom} | {tc}/{denom} | [{report}]({report}) |")
    (ROOT / "EXPERIMENTS.md").write_text("\n".join(lines) + "\n")
    print(ROOT / "EXPERIMENTS.md")


if __name__ == "__main__":
    main()

