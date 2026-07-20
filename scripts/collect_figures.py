#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    target = ROOT / "fig"
    target.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Figure Index",
        "",
        "Figures copied here are flattened copies from `experiments/*/fig/`.",
        "The original per-experiment figure folders remain the source of truth.",
        "",
        "| experiment | source | copied figure |",
        "|---|---|---|",
    ]
    for fig in sorted((ROOT / "experiments").glob("*/fig/**/*.png")):
        exp = fig.relative_to(ROOT / "experiments").parts[0]
        rel_inside = fig.relative_to(ROOT / "experiments" / exp / "fig")
        flat_name = f"{exp}__{'__'.join(rel_inside.parts)}"
        dest = target / flat_name
        shutil.copy2(fig, dest)
        lines.append(f"| `{exp}` | `{fig.relative_to(ROOT)}` | [`{flat_name}`]({flat_name}) |")
    (target / "README.md").write_text("\n".join(lines) + "\n")
    print(target / "README.md")


if __name__ == "__main__":
    main()
