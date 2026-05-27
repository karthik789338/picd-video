#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

for cfg in configs/physics_ablation/synthetic_phase2_ablation_*.yaml; do
  echo ""
  echo "======================================"
  echo "[TRAIN] ${cfg}"
  echo "======================================"

  python scripts/train_oracle.py --config "${cfg}" --model dynamic

  echo ""
  echo "======================================"
  echo "[EVAL] ${cfg}"
  echo "======================================"

  python scripts/evaluate_oracle.py --config "${cfg}" --model dynamic --split test
done

echo "[done] physics ablation dynamic runs complete"
