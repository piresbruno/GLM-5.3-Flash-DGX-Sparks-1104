# The Sparks: this machine (rank 0, the HTTP API), and the workers over ssh: WORKER (rank 1), WORKER2 (rank 2 at
# TP=3). Each node's links to the others are found from the routes and subnets between them; the workers' images and
# weights are kept in step with this Spark's.
# Sourced by scripts/prepare.sh after its log/fail/warn/plan/shq helpers, and so by start.sh and stop.sh.
#
# The link discovery (link_info, rails, rail_info, rail_ping, cx7_peer) is adapted from the 2x DGX Sparks recipe's
# scripts/nodes.sh (github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold, branch zig-engine); its TP=3
# machinery (node_inventory, pair_links, the TP>2 detect_links and the per-worker settings) is ported from the same
# file. The lessons in it are that recipe's: the GID index must be the RoCE v2 entry that holds the node's own IPv4
# address, and a DGX Spark's QSFP port reaches the GB10 over two PCIe links, so one cable shows up as two netdevs and
# two RDMA devices and both have to be given to NCCL (and to the engine's RoCE path) for the port's full width. At
# TP=3 the three cables make a triangle (one per pair, both CX7 ports of a Spark used), each cable its own subnet,
# and a node's NCCL devices are the union of its devices toward every peer.
[[ "${_GLM_NODES_LOADED:-0}" == 1 ]] && return 0
_GLM_NODES_LOADED=1
# shellcheck source=scripts/memavail.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/memavail.sh"

# --- the workers -----------------------------------------------------------------------------------------------------
# wvar <NAME> <i>: worker i's own setting's name: NAME for worker 1 (WORKER, FABRIC_PEER, NFS_SERVER, WORKER_WEIGHTS),
# NAME<i> for the others (WORKER2, FABRIC_PEER2, NFS_SERVER2, WORKER_WEIGHTS2).
wvar() { if (( $2 == 1 )); then echo "$1"; else echo "$1$2"; fi; }
# wval <NAME> <i>: worker i's value of that setting (empty when unset).
wval() { local v; v=$(wvar "$1" "$2"); printf '%s' "${!v:-}"; }
# worker_target <i>: worker i's ssh target. worker_host <i>: its host part, for messages.
worker_target() { wval WORKER "$1"; }
worker_host() { local t; t=$(worker_target "$1"); printf '%s' "${t#*@}"; }
# The workers this start uses (1 .. TP-1), and every worker configured at all (stop.sh stops them all).
worker_ids() { seq 1 $((TP - 1)); }
configured_workers() { local i; for i in 1 2; do [[ -z "$(worker_target "$i")" ]] || echo "$i"; done; }
# worker i's weights mode: WORKER_WEIGHTS for worker 1, WORKER_WEIGHTS<i> (default: WORKER_WEIGHTS) for the others.
worker_weights() { local w; w=$(wval WORKER_WEIGHTS "$1"); printf '%s' "${w:-$WORKER_WEIGHTS}"; }

# check_workers: TP is 2 or 3, and WORKER .. WORKER<TP-1> are set, ssh-shaped and distinct (later ones are left out).
check_workers() {
  local i j h
  [[ "$TP" =~ ^[23]$ ]] || fail E_CONFIG "TP=$TP: ./start.sh wires two Sparks; ./start-tp3.sh wires three."
  for i in $(worker_ids); do
    h=$(worker_target "$i")
    [[ -n "$h" ]] || fail E_CONFIG "TP=$TP needs $((TP - 1)) workers: set $(wvar WORKER "$i")=user@<address of rank $i> in scripts/local.sh."
    [[ "$h" =~ ^[A-Za-z0-9_.@:-]+$ ]] || fail E_CONFIG "$(wvar WORKER "$i") must be an ssh target such as user@host, with no spaces."
    case "$(worker_weights "$i")" in
      rsync|nfs|check) ;;
      *) fail E_CONFIG "$(wvar WORKER_WEIGHTS "$i") must be rsync, nfs or check." ;;
    esac
    for (( j = 1; j < i; j++ )); do
      [[ "$h" != "$(worker_target "$j")" ]] || fail E_CONFIG "$(wvar WORKER "$i") and $(wvar WORKER "$j") are the same node ($h)."
    done
  done
}

# DRY_RUN=1 goes on without workers it cannot reach (a fictitious WORKER2): their values print as placeholders.
declare -A WORKER_DOWN=()

# wssh <i> <words...>: run a command on worker i. The words are quoted for the remote shell, so paths with spaces work;
# $HOME is left for the remote shell to expand when a word is exactly that.
wssh() {
  local i=$1; shift
  local a remote=''
  for a in "$@"; do
    case "$a" in '$HOME'|'$HOME'/*) remote+=" \"$a\"" ;; *) remote+=" $(printf '%q' "$a")" ;; esac
  done
  # shellcheck disable=SC2086
  ssh $SSH_OPTS -- "$(worker_target "$i")" "$remote"
}
# wsh <i> <script text>: run a snippet on worker i's bash (for a loop or a sent function definition).
# shellcheck disable=SC2086
wsh() { local i=$1; shift; ssh $SSH_OPTS -- "$(worker_target "$i")" bash -s <<< "$1"; }
# wfn <i> <function names...> -- <call text>: send those function definitions and run <call text> on worker i.
wfn() {
  local i=$1; shift
  local -a names=()
  while (( $# )) && [[ "$1" != -- ]]; do names+=("$1"); shift; done
  shift || true
  wsh "$i" "$(declare -f "${names[@]}"); $*"
}
worker_reachable() { wssh "$1" true >/dev/null 2>&1; }

# --- the link between the Sparks -------------------------------------------------------------------------------------
# link_info <peer address>: this node's side of the link to <peer>: "<address> <netdev> <rdma device> <gid index>".
# The netdev and source address come from the route to the peer; the RDMA device from sysfs; the GID index is the
# RoCE v2 entry that holds this node's own IPv4 address (an all-zero or v1 entry makes NCCL fail about a minute in).
# Self-contained: it is sent to the workers as text.
link_info() {
  local peer=$1 route dev src hca idx type gid want f
  route=$(ip -o -4 route get "$peer" 2>/dev/null) || return 1
  dev=$(sed -n 's/.* dev \([^ ]*\).*/\1/p' <<<"$route")
  src=$(sed -n 's/.* src \([^ ]*\).*/\1/p' <<<"$route")
  [[ -n "$dev" && -n "$src" ]] || return 1
  hca=$(ls /sys/class/net/"$dev"/device/infiniband 2>/dev/null | head -1)
  idx=""
  if [[ -n "$hca" ]]; then
    # shellcheck disable=SC2046
    want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"$src"))
    for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
      gid=$(cat "$f" 2>/dev/null) || continue
      [[ "$gid" == "$want" ]] || continue
      type=$(cat /sys/class/infiniband/"$hca"/ports/1/gid_attrs/types/"${f##*/}" 2>/dev/null)
      [[ "$type" == *v2* ]] && { idx=${f##*/}; break; }
    done
  fi
  echo "$src $dev ${hca:--} ${idx:--}"
}

# rails <netdev> <gid index>: the RDMA devices this node can run the link on, comma separated, the link's own first:
# every other RoCE device that is up, holds a RoCE v2 GID at the same index, and either sits on the link's subnet (a
# second cabled port) or is the same QSFP port's PCIe twin (same fN/npM tail, another PCIe prefix). The engine's RoCE
# path stripes over at most two, and NCCL takes the list as NCCL_IB_HCA. Self-contained.
rails() {
  local dev=$1 gid=$2 net cidr hcas other ip idx n tail other2 ib2
  cidr=$(ip -o -4 addr show dev "$dev" 2>/dev/null | awk '{print $4}' | head -1)
  hcas=$(ls /sys/class/net/"$dev"/device/infiniband 2>/dev/null | head -1)
  [[ -n "$hcas" ]] || { echo ""; return 0; }
  net=${cidr%/*}; net=${net%.*}            # the /24 the Sparks' links use; a wider mask falls back to the twin rule
  for n in /sys/class/net/*; do
    other=${n##*/}
    [[ "$other" == "$dev" || ! -d "$n/device/infiniband" || "$(cat "$n/operstate" 2>/dev/null)" != up ]] && continue
    ip=$(ip -o -4 addr show dev "$other" 2>/dev/null | awk '{print $4}' | head -1)
    [[ -n "$ip" && -n "$net" && "${ip%.*}" == "$net" ]] || continue
    idx=$(ls "$n/device/infiniband" 2>/dev/null | head -1)
    [[ -n "$idx" ]] || continue
    [[ "$(cat /sys/class/infiniband/"$idx"/ports/1/gid_attrs/types/"$gid" 2>/dev/null)" == *v2* ]] || continue
    [[ ",$hcas," == *",$idx,"* ]] || hcas+=",$idx"
  done
  tail=${dev##*f}
  [[ "$dev" =~ f[0-9]+np[0-9]+$ ]] || { echo "$hcas"; return 0; }
  for n in /sys/class/net/*; do
    other2=${n##*/}
    [[ "$other2" == "$dev" || "$other2" != *f"$tail" ]] && continue
    [[ -d "$n/device/infiniband" && "$(cat "$n/operstate" 2>/dev/null)" == up ]] || continue
    ib2=$(ls "$n/device/infiniband" 2>/dev/null | head -1)
    [[ -n "$ib2" && ",$hcas," != *",$ib2,"* ]] || continue
    [[ "$(cat /sys/class/infiniband/"$ib2"/ports/1/gid_attrs/types/"$gid" 2>/dev/null)" == *v2* ]] || continue
    hcas+=",$ib2"
  done
  echo "$hcas"
}

# rail_info <rdma device>: "<netdev> <IPv4 address> <MTU>" of the port a RoCE device sits on ("- - -" when it has none).
# Self-contained.
rail_info() {
  local n
  for n in /sys/class/infiniband/"$1"/device/net/*; do
    [[ -d "$n" ]] || continue
    echo "${n##*/} $(ip -o -4 addr show dev "${n##*/}" 2>/dev/null | awk '{print $4}' | head -1 | cut -d/ -f1) $(cat "$n/mtu" 2>/dev/null || echo 1500)"
    return 0
  done
  echo "- - -"
}

# rail_ping <local netdev> <peer address> <MTU>: a full-size, unfragmentable ping bound to that rail's own port, so a
# twin that is up and has a GID but no path to the peer's twin (no address, another subnet, a smaller MTU, a cable on
# another port) fails here instead of as vendor_err 0x81 in the first all-gather. Self-contained.
rail_ping() { ping -c2 -W2 -I "$1" -M do -s $(( $3 - 28 )) "$2" >/dev/null 2>&1; }

# cx7_peer <i>: worker i's address on one of its ConnectX-7 ports that a port of this Spark reaches directly (same
# subnet, no gateway). Empty when there is none, which means the pair is not cabled to each other.
cx7_peer() {
  local i=$1 a route dev
  for a in $(wsh "$i" 'for d in /sys/class/net/*; do [ -d "$d/device/infiniband" ] && ip -o -4 addr show dev "${d##*/}"; done' 2>/dev/null |
             awk '{print $4}' | cut -d/ -f1); do
    route=$(ip -o -4 route get "$a" 2>/dev/null) || continue
    [[ "$route" == *" via "* ]] && continue
    dev=$(sed -n 's/.* dev \([^ ]*\).*/\1/p' <<<"$route")
    [[ -d /sys/class/net/$dev/device/infiniband ]] && { echo "$a"; return 0; }
  done
  return 1
}

# Filled by detect_link (TP=2): this Spark's and the worker's side of the link.
LINK_SELF= LINK_PEER= LINK_DEV= LINK_HCA= LINK_GID=
WORKER_DEV= WORKER_HCA= WORKER_GID=
# Filled by detect_links (any TP): per rank r's placement and its side of each link.
declare -A NODE_DEV=() NODE_HCAS=() NODE_GID=() LINK_HEAD_ADDR=() LINK_WORKER_ADDR=()

# detect_link: TP=2's pairwise discovery. FABRIC_PEER / FABRIC_SELF / NCCL_SOCKET_IFNAME / TF_ROCE_HCA /
# NCCL_IB_GID_INDEX, each kept when it was set by hand. Rails past the first are probed and dropped when they do not
# reach the peer's matching rail.
detect_link() {
  local peer self dev hca gid whca wgid wdev info winfo
  peer=$FABRIC_PEER
  if [[ -z "$peer" ]]; then
    peer=$(cx7_peer 1 || true)
    [[ -n "$peer" ]] || fail E_FABRIC "Found no ConnectX-7 address of $(worker_host 1) that a port of this Spark reaches directly. Cable the two Sparks and give them addresses on one subnet, or set FABRIC_PEER to the worker's address on the link."
  fi
  info=$(link_info "$peer") || fail E_FABRIC "No route to $peer: check the link to $(worker_host 1), or set FABRIC_PEER."
  read -r self dev hca gid <<< "$info"
  [[ "$hca" != - ]] || fail E_FABRIC "The route to $peer leaves over $dev, which is not an RDMA port. Set FABRIC_PEER to the worker's address on the Sparks' direct link."
  [[ "$gid" != - ]] || fail E_FABRIC "$hca has no RoCE v2 GID holding $self. Give the link's port an IPv4 address on both Sparks, or set NCCL_IB_GID_INDEX by hand."
  winfo=$(wfn 1 link_info -- "link_info $self") || fail E_FABRIC "Could not read $(worker_host 1)'s side of the link to $self."
  read -r _ wdev whca wgid <<< "$winfo"
  [[ "$whca" != - && "$wgid" != - ]] || fail E_FABRIC "$(worker_host 1)'s route back to $self does not leave over an RDMA port with a RoCE v2 GID ($wdev/$whca, gid $wgid)."
  LINK_SELF=${FABRIC_SELF:-$self}; LINK_PEER=$peer
  LINK_DEV=${NCCL_SOCKET_IFNAME:-$dev}; WORKER_DEV=$wdev
  LINK_GID=${NCCL_IB_GID_INDEX:-$gid}; WORKER_GID=${NCCL_IB_GID_INDEX:-$wgid}
  if [[ -n "$TF_ROCE_HCA" ]]; then
    LINK_HCA=$TF_ROCE_HCA; WORKER_HCA=$TF_ROCE_HCA
  else
    LINK_HCA=$(rails "$LINK_DEV" "$LINK_GID"); [[ -n "$LINK_HCA" ]] || LINK_HCA=$hca
    WORKER_HCA=$(wfn 1 rails -- "rails $(printf '%q' "$wdev") $(printf '%q' "$WORKER_GID")"); [[ -n "$WORKER_HCA" ]] || WORKER_HCA=$whca
    probe_rails
  fi
  NODE_DEV[0]=$LINK_DEV; NODE_HCAS[0]=$LINK_HCA; NODE_GID[0]=$LINK_GID
  NODE_DEV[1]=$WORKER_DEV; NODE_HCAS[1]=$WORKER_HCA; NODE_GID[1]=$WORKER_GID
  LINK_HEAD_ADDR[1]=$LINK_SELF; LINK_WORKER_ADDR[1]=$LINK_PEER
  log "[I_FABRIC] Link: $LINK_SELF ($LINK_DEV) <-> $LINK_PEER ($WORKER_DEV); RDMA $LINK_HCA <-> $WORKER_HCA, RoCE v2 GID $LINK_GID/$WORKER_GID."
}

# probe_rails: rail k of this Spark is checked against rail k of the worker, in both directions, before it is used;
# the pairing is by list position, so a rail that is up with a GID but has no path to its partner would end as
# vendor_err 0x81 in the first all-gather. The first device, the link itself, is never probed: ssh already came over it.
probe_rails() {
  local -a mine=() theirs=() keep_mine=() keep_theirs=()
  local k ok hca wrail mdev mip mmtu wdev2 wip wmtu mtu
  IFS=, read -r -a mine <<< "$LINK_HCA"
  IFS=, read -r -a theirs <<< "$WORKER_HCA"
  keep_mine=("${mine[0]}"); keep_theirs=("${theirs[0]}")
  for (( k = 1; k < ${#mine[@]}; k++ )); do
    hca=${mine[k]}; wrail=${theirs[k]:-}
    if [[ -z "$wrail" ]]; then
      warn W_FABRIC "$(worker_host 1) offers no rail beside ${theirs[0]} to pair with $hca: leaving $hca out."
      continue
    fi
    read -r mdev mip mmtu <<< "$(rail_info "$hca")"
    read -r wdev2 wip wmtu <<< "$(wfn 1 rail_info -- "rail_info $(printf '%q' "$wrail")")"
    if [[ "$mip" == - || "$wip" == - ]]; then
      warn W_FABRIC "Rail $hca ($mdev) or $wrail ($wdev2) on $(worker_host 1) has no IPv4 address: leaving the pair out."
      continue
    fi
    mtu=$(( mmtu < wmtu ? mmtu : wmtu ))
    ok=1
    rail_ping "$mdev" "$wip" "$mtu" || ok=0
    (( ok == 0 )) || wfn 1 rail_ping -- "rail_ping $(printf '%q' "$wdev2") $(printf '%q' "$mip") $mtu" || ok=0
    if (( ok )); then
      keep_mine+=("$hca"); keep_theirs+=("$wrail")
    else
      warn W_FABRIC "Rail $hca <-> $wrail does not carry a $mtu-byte ping between $mip and $wip: leaving the pair out (the link keeps ${keep_mine[0]})."
    fi
  done
  LINK_HCA=$(IFS=,; printf '%s' "${keep_mine[*]}")
  WORKER_HCA=$(IFS=,; printf '%s' "${keep_theirs[*]}")
}

# node_inventory [master]: this node's default-route netdev ("default <netdev>"), whether it routes to <master>
# ("master ok|none"), and one line per RoCE netdev that is up with an IPv4 address: "<netdev> <rdma device>
# <address/prefix> <RoCE v2 GID index of that address, or ->". Read-only (ip and sysfs). Self-contained.
node_inventory() {
  local n dev hca cidr want idx f
  echo "default $(ip -o -4 route show default 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)"
  [[ -z "${1:-}" ]] || { ip -o -4 route get "$1" >/dev/null 2>&1 && echo "master ok" || echo "master none"; }
  for n in /sys/class/net/*; do
    dev=${n##*/}
    [[ -d $n/device/infiniband && "$(cat "$n/operstate" 2>/dev/null)" == up ]] || continue
    hca=$(ls "$n/device/infiniband" | head -1)
    for cidr in $(ip -o -4 addr show dev "$dev" | awk '{print $4}'); do
      want=$(printf '0000:0000:0000:0000:0000:ffff:%02x%02x:%02x%02x' $(tr '.' ' ' <<<"${cidr%/*}"))
      idx=-
      for f in /sys/class/infiniband/"$hca"/ports/1/gids/*; do
        [[ "$(cat "$f" 2>/dev/null)" == "$want" ]] || continue
        [[ "$(cat /sys/class/infiniband/"$hca"/ports/1/gid_attrs/types/"${f##*/}" 2>/dev/null)" == *v2* ]] && { idx=${f##*/}; break; }
      done
      echo "$dev $hca $cidr $idx"
    done
  done
}

# pair_links <ranks...> (stdin: node_inventory lines, each prefixed with its rank): two nodes are linked where they
# have addresses in one subnet (a direct cable, or a switch). Prints "rank <r> <default netdev> <hcas> <gid or ->" (a
# node's RoCE devices toward all its peers, in its sysfs order; the GID index when it is one for all of them), "peer <i>
# <worker i's lowest address on its link to the head>" and "missing <a> <b>" for two ranks without a common subnet.
pair_links() {
  python3 -c '
import ipaddress, sys
nodes, default = {}, {}
for line in sys.stdin:
    f = line.split()
    if len(f) == 3 and f[1] == "default":
        default[int(f[0])] = f[2]
    elif len(f) == 5:
        nodes.setdefault(int(f[0]), []).append((f[1], f[2], ipaddress.ip_interface(f[3]), f[4]))
ranks = [int(x) for x in sys.argv[1:]]
linked = lambda e, others: any(e[2].network == o[2].network for o in others)
for r in ranks:
    used = set()
    for s in ranks:
        if s == r:
            continue
        mine = [e for e in nodes.get(r, []) if linked(e, nodes.get(s, []))]
        if not mine:
            if r < s:
                print("missing", r, s)
            continue
        used.update(id(e) for e in mine)
        if r == 0:
            print("peer", s, min(o[2].ip for o in nodes[s] if linked(o, mine)))
    hcas, gids = [], set()
    for e in nodes.get(r, []):              # in the node sysfs order
        if id(e) in used and e[1] not in hcas:
            hcas.append(e[1]); gids.add(e[3])
    print("rank", r, default.get(r) or "-", ",".join(hcas) or "-", gids.pop() if len(gids) == 1 else "-")
' "$@"
}

# detect_links: the ranks' placement and links at any TP. TP=2 takes detect_link's pairwise path above. TP>2: every
# node's RoCE netdevs, paired by subnet (pair_links); a node's NCCL devices are the union of its devices toward all
# its peers. NCCL's bootstrap socket goes over each node's default-route netdev (NCCL_SOCKET_IFNAME overrides it): on
# a triangle every pair has its own subnet, so no CX7 netdev reaches both peers, and the 10.0.0.x-style addresses
# some setups route over the cables sit on lo. The rendezvous is MASTER_ADDR (config.sh).
detect_links() {
  if (( TP == 2 )); then detect_link; return; fi
  local r i peer kind a b c d line missing="" names
  [[ -n "$MASTER_ADDR" ]] || fail E_FABRIC 'no MASTER_ADDR: set it to an address of this node that every worker reaches (its LAN address)'
  local -a inv=()
  inv[0]=$(node_inventory "$MASTER_ADDR")
  for i in $(worker_ids); do
    if [[ -n "${WORKER_DOWN[$i]:-}" ]]; then inv[i]=""; continue; fi
    inv[i]=$(wfn "$i" node_inventory -- "node_inventory $(printf '%q' "$MASTER_ADDR")" 2>/dev/null || true)
    [[ "${inv[i]}" != *"master none"* ]] ||
      fail E_FABRIC "$(worker_host "$i") has no route to MASTER_ADDR $MASTER_ADDR: set MASTER_ADDR to an address of this node it reaches"
  done
  local pairs
  pairs=$(for r in 0 $(worker_ids); do [[ -n "${WORKER_DOWN[$r]:-}" ]] || sed "s/^/$r /" <<<"${inv[r]}"; done | pair_links 0 $(worker_ids)) ||
    fail E_FABRIC 'could not pair the nodes'"'"' links'
  while read -r kind a b c d; do
    case "$kind" in
      rank)
        NODE_DEV[$a]=${NCCL_SOCKET_IFNAME:-$b}; NODE_HCAS[$a]=$c; NODE_GID[$a]=$d
        [[ "$d" != - ]] || NODE_GID[$a]="" ;;
      peer)
        # the head's side of that link from its route to the worker's address there (FABRIC_PEER<i> overrides it)
        peer=$(wval FABRIC_PEER "$a"); peer=${peer:-$b}
        # a host name (an /etc/hosts alias of the CX7 address, say) is resolved first, as at TP=2
        if [[ ! "$peer" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then
          c=$(getent ahostsv4 "$peer" | awk 'NR == 1 {print $1}') || true
          [[ -n "$c" ]] || fail E_FABRIC "cannot resolve $peer ($(wvar FABRIC_PEER "$a")) to an IPv4 address"
          peer=$c
        fi
        read -r LINK_HEAD_ADDR[$a] _ <<<"$(link_info "$peer")" || true
        LINK_WORKER_ADDR[$a]=$peer ;;
      missing) missing+=" $a-$b" ;;
    esac
  done <<<"$pairs"
  for r in 0 $(worker_ids); do
    if [[ -n "${WORKER_DOWN[$r]:-}" ]]; then
      names=$(wvar WORKER "$r")
      NODE_DEV[$r]="<$names:netdev>"; NODE_HCAS[$r]="<$names:hcas>"; NODE_GID[$r]="<$names:gid>"
      LINK_HEAD_ADDR[$r]="<head address toward $names>"; LINK_WORKER_ADDR[$r]="<$names:address>"
      continue
    fi
    names="this node"; (( r == 0 )) || names=$(worker_host "$r")
    [[ -n "${NODE_DEV[$r]:-}" && "${NODE_DEV[$r]}" != - ]] ||
      fail E_FABRIC "rank $r ($names) has no default route: set NCCL_SOCKET_IFNAME to the netdev of the network all the Sparks share"
    [[ -n "${NODE_HCAS[$r]:-}" && "${NODE_HCAS[$r]}" != - ]] ||
      fail E_FABRIC "rank $r ($names) shares no RoCE subnet with any other rank: check the CX7 cabling and addresses (ip -4 addr)"
  done
  for line in $missing; do
    a=${line%-*}; b=${line#*-}
    if [[ -n "${WORKER_DOWN[$a]:-}${WORKER_DOWN[$b]:-}" ]]; then
      warn W_FABRIC "DRY_RUN: the link between ranks $a and $b is unknown (a worker that cannot be reached)"
      continue
    fi
    fail E_FABRIC "ranks $a and $b share no RoCE subnet: $TP Sparks need a link between every pair (a triangle of direct cables; see README \"Three Sparks (experimental)\")"
  done
  for r in 0 $(worker_ids); do
    names="this node"; (( r == 0 )) || names=$(worker_host "$r")
    log "[I_FABRIC] rank $r ($names): NCCL data over ${NODE_HCAS[$r]}, bootstrap over ${NODE_DEV[$r]}, GID ${NODE_GID[$r]:-per device}."
  done
}

# --- the image on the Sparks -----------------------------------------------------------------------------------------
# An image's identity by content (its layers' diffIDs and runtime config), the same under Docker's overlay2 and
# containerd image stores: .Id is the config digest under one and the manifest digest under the other, so it would
# never match across a mixed pair. The template holds no spaces: it passes through ssh, which re-splits arguments.
IMAGE_IDENT='{{.RootFS.Layers}}{{.Config.Env}}{{.Config.Entrypoint}}{{.Config.Cmd}}{{.Config.WorkingDir}}'
image_ident() { local s; s=$(docker image inspect -f "$IMAGE_IDENT" "$1" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing; }
worker_image_ident() { local s; s=$(wssh "$1" docker image inspect -f "$IMAGE_IDENT" "$2" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing; }

# ship_image <i>: worker i runs the very image this Spark built. When its copy is missing or different, the image is
# streamed over that worker's link (docker save | ssh docker load), which is why the pins are hashed into the tag.
ship_image() {
  local i=$1 here there
  if [[ "$DRY_RUN" == 1 ]]; then
    log "Compare the image on both Sparks by content; when $(worker_host "$i")'s copy differs or is missing:"
    plan docker save "$IMAGE" '|' ssh "$(worker_target "$i")" docker load
    return 0
  fi
  here=$(image_ident "$IMAGE")
  [[ "$here" != missing ]] || fail E_IMAGE "The image $IMAGE is not on this Spark. Run scripts/prepare.sh --image first."
  there=$(worker_image_ident "$i" "$IMAGE")
  if [[ "$here" == "$there" ]]; then
    log "[I_IMAGE] $(worker_host "$i") already runs this image ($IMAGE, ${here:0:12})."
    return 0
  fi
  log "Sending $IMAGE to $(worker_host "$i") (its copy is ${there:0:12}); this takes a few minutes over the link."
  # shellcheck disable=SC2086
  docker save "$IMAGE" | ssh $SSH_OPTS -- "$(worker_target "$i")" docker load >/dev/null \
    || fail E_IMAGE "Could not load $IMAGE on $(worker_host "$i"). Check its disk space and Docker access."
  there=$(worker_image_ident "$i" "$IMAGE")
  [[ "$here" == "$there" ]] || fail E_IMAGE "$(worker_host "$i") still reports another image for $IMAGE (${there:0:12} against ${here:0:12})."
  log "[I_IMAGE] $(worker_host "$i") now runs this image ($IMAGE, ${here:0:12})."
}

# --- the workers' memory, disk and weights ---------------------------------------------------------------------------
# The worker's available memory, counted as the engine counts it (memavail.sh's rule, sent over ssh).
worker_avail_gib() { wfn "$1" mem_counting mem_avail_gb -- 'mem_avail_gb' 2>/dev/null | awk '{print $1}'; }
worker_free_gib() { wssh "$1" df -Pk -- "$2" 2>/dev/null | awk 'END {printf "%d\n", $4 / 1048576}'; }

# worker_weights_ready <i> <dir> <revision>: worker i holds that checkpoint at that revision (the marker this recipe
# writes), or, for a local checkpoint with no marker, at least a config.json and shards.
worker_weights_ready() {
  local i=$1; shift
  wssh "$i" test -f "$1/config.json" >/dev/null 2>&1 || return 1
  [[ -n "$2" ]] || return 0
  local marker
  marker=$(wssh "$i" cat "$1/.revision" 2>/dev/null || true)
  if [[ -n "$marker" ]]; then
    [[ "$marker" == "$2" ]]
  else
    # No marker at all: a MODEL_SOURCE=local checkpoint prepared outside this recipe. Its config.json and shards
    # stand for it, as the header comment says. MODEL_REVISION defaults with :-, so the argument above is never
    # empty in the recipe's calls and cannot itself say "skip the marker".
    wssh "$i" sh -c 'ls "$1"/*.safetensors >/dev/null 2>&1' sh "$1" >/dev/null 2>&1
  fi
}

# --- the workers' weights --------------------------------------------------------------------------------------------
# send_dir <i> <local dir> <worker dir> <what>: rsync over worker i's link, resumable, never deleting anything there.
send_dir() {
  local i=$1 src=$2 dst=$3 what=$4
  if [[ "$DRY_RUN" == 1 ]]; then
    plan rsync -a --partial --inplace -e "ssh $SSH_OPTS -o Compression=no" "$src/" "$(worker_target "$i"):$dst/"
    return 0
  fi
  log "Sending the $what to $(worker_host "$i"):$dst over the link (resumable)."
  wssh "$i" mkdir -p "$dst" || fail E_WEIGHTS "Could not create $dst on $(worker_host "$i")."
  # shellcheck disable=SC2086
  rsync -a --partial --inplace --exclude '.downloading' \
    -e "ssh $SSH_OPTS -o Compression=no -c aes128-gcm@openssh.com" "$src/" "$(worker_target "$i"):$dst/" \
    || fail E_WEIGHTS "Could not send the $what to $(worker_host "$i"). Check its disk space and the link."
}

# nfs_volume <i> <worker volume> <exported path> <container path>: a read-only NFS volume on worker i for one
# directory, created when it is missing and refused when it points somewhere else.
nfs_volume() {
  local i=$1 vol=$2 path=$3 at=$4 server have
  server=$(wval NFS_SERVER "$i"); server=${server:-${LINK_HEAD_ADDR[$i]:-$LINK_SELF}}
  [[ -n "$server" ]] || fail E_WEIGHTS 'NFS_SERVER is empty and the link address is unknown: set NFS_SERVER to this Spark'"'"'s address on the link.'
  if [[ "$DRY_RUN" == 1 ]]; then
    plan ssh "$(worker_target "$i")" docker volume create --driver local --opt type=nfs --opt "device=:$path" \
      --opt "o=addr=$server,$NFS_OPTS" "$vol"
    return 0
  fi
  have=$(wssh "$i" docker volume inspect -f '{{index .Options "device"}} {{index .Options "o"}}' "$vol" 2>/dev/null || true)
  if [[ -z "$have" ]]; then
    wssh "$i" docker volume create --driver local --opt type=nfs --opt "device=:$path" \
      --opt "o=addr=$server,$NFS_OPTS" "$vol" >/dev/null \
      || fail E_WEIGHTS "Could not create the Docker volume $vol on $(worker_host "$i")."
  elif [[ "${have%% *}" != ":$path" || "$have" != *"addr=$server,"* ]]; then
    fail E_WEIGHTS "$(worker_host "$i")'s Docker volume $vol is ${have%% *} from ${have#* }, not :$path from $server. Remove it there (docker volume rm $vol), or set $(wvar NFS_SERVER "$i") / NFS_MODEL_VOLUME / NFS_DFLASH2_VOLUME."
  fi
  # A mount only proves itself when something reads it: an export that does not reach the worker hangs or refuses here,
  # before the ranks are started and a hard mount can wedge a load.
  wssh "$i" docker run --rm --network host -v "$vol:/w:ro" --entrypoint /bin/sh "$IMAGE" -c 'test -f /w/config.json' \
    >/dev/null 2>&1 || fail E_WEIGHTS "$(worker_host "$i") cannot read $path over NFS from $server (volume $vol). Export it to that worker's link address, read-only, and run: sudo exportfs -ra. On this Spark: 'echo \"$path ${LINK_WORKER_ADDR[$i]:-$LINK_PEER}(ro,no_subtree_check,all_squash,anonuid=$(id -u),anongid=$(id -g))\" | sudo tee -a /etc/exports && sudo systemctl enable --now nfs-server && sudo exportfs -ra'."
  log "[I_WEIGHTS] $(worker_host "$i") reads $at over NFS from $server:$path (volume $vol)."
}

# worker_mount_args <i>: worker i's -v arguments for /model and /dflash2 (by worker_weights). Every rank is given the
# same container paths, so all get the same `serve /model --drafter /dflash2` command line and their settings
# fingerprints agree.
worker_mount_args() {
  local i=$1
  WORKER_MOUNTS=()
  case "$(worker_weights "$i")" in
    nfs)
      WORKER_MOUNTS+=(-v "$NFS_MODEL_VOLUME:/model:ro")
      [[ "$DRAFTER" != dflash2 ]] || WORKER_MOUNTS+=(-v "$NFS_DFLASH2_VOLUME:/dflash2:ro")
      ;;
    *)
      WORKER_MOUNTS+=(-v "$WORKER_MODEL_DIR:/model:ro")
      [[ "$DRAFTER" != dflash2 ]] || WORKER_MOUNTS+=(-v "$WORKER_DFLASH2_DIR:/dflash2:ro")
      ;;
  esac
  (( ${#OVERLAY_MOUNT[@]} )) || return 0
  WORKER_MOUNTS+=(-v "$WORKER_OVERLAY:/model/config.json:ro")
}

# prepare_worker_weights <i>: leaves worker i's weights ready for launch, by worker_weights <i>.
prepare_worker_weights() {
  local i=$1
  case "$(worker_weights "$i")" in
    nfs)
      nfs_volume "$i" "$NFS_MODEL_VOLUME" "$MODEL_DIR" /model
      [[ "$DRAFTER" != dflash2 ]] || nfs_volume "$i" "$NFS_DFLASH2_VOLUME" "$DFLASH2_DIR" /dflash2
      ;;
    rsync)
      if [[ "$DRY_RUN" == 1 ]]; then
        log "When $(worker_host "$i")'s checkpoint is missing or another revision:"
        send_dir "$i" "$MODEL_DIR" "$WORKER_MODEL_DIR" checkpoint
        [[ "$DRAFTER" != dflash2 ]] || send_dir "$i" "$DFLASH2_DIR" "$WORKER_DFLASH2_DIR" 'DFlash2 weights'
      else
        if worker_weights_ready "$i" "$WORKER_MODEL_DIR" "$MODEL_REVISION"; then
          log "[I_WEIGHTS] $(worker_host "$i") already holds the checkpoint at ${MODEL_REVISION:0:12} ($WORKER_MODEL_DIR)."
        else
          send_dir "$i" "$MODEL_DIR" "$WORKER_MODEL_DIR" checkpoint
        fi
        if [[ "$DRAFTER" == dflash2 ]]; then
          if wssh "$i" test -f "$WORKER_DFLASH2_DIR/config.json" >/dev/null 2>&1; then
            log "[I_WEIGHTS] $(worker_host "$i") already holds the DFlash2 weights ($WORKER_DFLASH2_DIR)."
          else
            send_dir "$i" "$DFLASH2_DIR" "$WORKER_DFLASH2_DIR" 'DFlash2 weights'
          fi
        fi
      fi
      ;;
    check)
      if [[ "$DRY_RUN" != 1 ]]; then
        worker_weights_ready "$i" "$WORKER_MODEL_DIR" "$MODEL_REVISION" \
          || fail E_WEIGHTS "$(worker_host "$i") has no checkpoint at ${MODEL_REVISION:0:12} in $WORKER_MODEL_DIR. Set $(wvar WORKER_WEIGHTS "$i")=rsync to send this Spark's copy, nfs to mount it, or write $MODEL_REVISION to $WORKER_MODEL_DIR/.revision when that tree is this checkpoint."
        [[ "$DRAFTER" != dflash2 ]] || wssh "$i" test -f "$WORKER_DFLASH2_DIR/config.json" >/dev/null 2>&1 \
          || fail E_WEIGHTS "$(worker_host "$i") has no DFlash2 weights in $WORKER_DFLASH2_DIR ($(wvar WORKER_WEIGHTS "$i")=check)."
        log "[I_WEIGHTS] $(worker_host "$i") holds the checkpoint and the drafter."
      fi
      ;;
  esac
  # The config.json overlay is this Spark's file; the worker gets it over the same path the launch mounts it from.
  if (( ${#OVERLAY_MOUNT[@]} )); then
    [[ "$DRY_RUN" == 1 ]] || { wssh "$i" mkdir -p "$(dirname -- "$WORKER_OVERLAY")" && \
      wssh "$i" tee "$WORKER_OVERLAY" < "$STATE_DIR/model-config.json" >/dev/null; } \
      || fail E_WEIGHTS "Could not place the config.json overlay on $(worker_host "$i")."
  fi
}
