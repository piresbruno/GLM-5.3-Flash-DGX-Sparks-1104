#!/usr/bin/env bash
# pair_links: the subnet pairing detect_links runs past two ranks. A node is linked to another where the two have
# addresses in one subnet (a direct cable, or a switch); a rank that shares no subnet with some other rank must
# come out as "missing a b", so the start fails naming the cabling instead of NCCL failing mid-load. The three
# shapes this kit can take:
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
# shellcheck source=scripts/prepare.sh
source scripts/prepare.sh

status=0
check() {
  local name=$1 want=$2 got
  got=$(printf '%s\n' "${@:3}" | pair_links 0 1 2)
  if [[ "$got" != "$want" ]]; then
    echo "pair-links: $name mismatch. want:" >&2
    printf '%s\n' "$want" >&2
    echo 'got:' >&2
    printf '%s\n' "$got" >&2
    status=1
  fi
}

# A triangle of direct cables, one subnet per pair: every rank holds the union of its devices toward both peers.
check triangle \
'peer 1 10.0.34.2
peer 2 10.0.36.2
rank 0 eth0 hcaA,hcaB 3
rank 1 eth1 hcaC,hcaD 5
rank 2 eth2 hcaE,hcaF 7' \
"0 default eth0" "0 ethA hcaA 10.0.34.1/24 3" "0 ethB hcaB 10.0.36.1/24 3" \
"1 default eth1" "1 ethC hcaC 10.0.34.2/24 5" "1 ethD hcaD 10.0.35.2/24 5" \
"2 default eth2" "2 ethE hcaE 10.0.35.3/24 7" "2 ethF hcaF 10.0.36.2/24 7"

# One switch, one subnet for all three: still paired, one device a rank.
check switch \
'peer 1 10.0.34.2
peer 2 10.0.34.3
rank 0 eth0 hcaA,hcaB 3
rank 1 eth1 hcaC 5
rank 2 eth2 hcaE 7' \
"0 default eth0" "0 ethA hcaA 10.0.34.1/24 3" "0 ethB hcaB 10.0.34.9/24 3" \
"1 default eth1" "1 ethC hcaC 10.0.34.2/24 5" \
"2 default eth2" "2 ethE hcaE 10.0.34.3/24 7"

# A missing cable: rank 2 shares no subnet with ranks 0 and 1 -- the "missing" pairs, and rank 2 keeps no devices.
check missing \
'peer 1 10.0.34.2
missing 0 2
rank 0 eth0 hcaA 3
missing 1 2
rank 1 eth1 hcaC 5
rank 2 eth2 - -' \
"0 default eth0" "0 ethA hcaA 10.0.34.1/24 3" \
"1 default eth1" "1 ethC hcaC 10.0.34.2/24 5" \
"2 default eth2" "2 ethE hcaE 10.0.99.3/24 7"

(( status == 0 )) && echo 'pair-links: pass'
exit "$status"
