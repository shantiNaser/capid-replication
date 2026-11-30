#!/usr/bin/env bash
# Re-score the authors' released prediction files on a CPU (no model is run, no GPU needed):
# Tables 1-4 of the CAPID paper + the leakage rate -> results/, and two figures -> figures/.
#
#   git clone https://github.com/MariaPonomarenko38/CAPID.git CAPID && git -C CAPID checkout e14c93d
#   bash scoring/make_all.sh
#
# The CAPID clone is only read as data. Optional: PYTHON (default python3), CAPID_DIR (default ./CAPID).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CAPID="${CAPID_DIR:-$ROOT/CAPID}"
PY="${PYTHON:-python3}"
PINNED=e14c93de9c72c2a0f1ecf32c5655b60402754131

if [ ! -d "$CAPID/results" ]; then
  echo "CAPID clone not found at $CAPID; see the top of this script." >&2
  exit 1
fi
got="$(git -C "$CAPID" rev-parse HEAD 2>/dev/null || echo unknown)"
[ "$got" = "$PINNED" ] || echo "WARNING: clone is at $got; the reported numbers were made at $PINNED" >&2

"$PY" -I "$ROOT/scoring/recompute_tables.py" \
  --capid "$CAPID" --out "$ROOT/results" --md "$ROOT/results/reproduced_vs_published.md"
mkdir -p "$ROOT/figures/previews"
"$PY" -I "$ROOT/scoring/make_figures.py" \
  --results "$ROOT/results/results.json" --figdir "$ROOT/figures" --previews "$ROOT/figures/previews"
"$PY" -I "$ROOT/figures/make_replication_figure.py"
