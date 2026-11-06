#!/usr/bin/env bash
# Serve GLM-5.3-Flash EXL3 on three DGX Sparks (TP=3, experimental): ./start.sh with TP=3.
# Needs WORKER (rank 1) and WORKER2 (rank 2) in scripts/local.sh, and a triangle of direct CX7 cables, one per
# pair: both QSFP ports of each Spark are used, each toward one peer, wired as a directed ring (a Spark's port 0
# to the next Spark's port 1), each cable its own subnet. ROCE=off here: the engine's one-shot RoCE all-gathers
# are a two-rank path, so NCCL carries every exchange. README: "Three Sparks (experimental)".
#
# Usage: ./start-tp3.sh [restart] [extra tensorfold serve args]   (as ./start.sh; ./stop.sh stops it)
#   DRY_RUN=1 ./start-tp3.sh             # print every rank's docker command, change nothing
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; echo; echo "./start.sh's options:"; echo ;;
esac
export TP=3 ROCE="${ROCE:-off}"
exec "$(dirname -- "$(readlink -f "$0")")/start.sh" "$@"
