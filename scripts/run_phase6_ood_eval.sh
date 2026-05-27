#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

CONFIG_DIR="configs/phase6_ood"

for cfg in ${CONFIG_DIR}/synthetic_phase6_*.yaml; do
  echo ""
  echo "======================================"
  echo "[OOD EVAL] ${cfg}"
  echo "======================================"

  python scripts/evaluate_oracle.py --config "${cfg}" --model dynamic --split test
  python scripts/evaluate_oracle.py --config "${cfg}" --model static --split test
  python scripts/evaluate_oracle.py --config "${cfg}" --model nograph --split test
done

echo ""
echo "[done] Phase 6 OOD evaluation complete"
