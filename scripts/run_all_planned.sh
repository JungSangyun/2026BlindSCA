#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/conda_env/bin/python"

"$PY" "$ROOT/scripts/run_experiment.py" --experiment variance --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment cpa --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment ae_mlp --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment ae_conv --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment ae_attention --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment vae_mlp --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment vae_conv --domain crop
"$PY" "$ROOT/scripts/run_experiment.py" --experiment vae_attention --domain crop
"$PY" "$ROOT/scripts/summarize_results.py"

