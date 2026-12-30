# shellcheck shell=bash
# Loopback ports for the job's servers (part of scripts/lib.sh).
#   pick_ports          sets ASP_{LLM,EMBED,MEM,ENV,SHOP_ENV,WEBSHOP}_PORT (called by load_site)
#   owns_port PORT PID  is PORT served by PID or one of its descendants? (used by wait_health)

# Why per-job ports: fixed ports broke when two jobs landed on one node. The second memory
# server failed to bind and its runner silently talked to the other job's servers (vLLM even
# shares a port between processes). So each job takes its own block of 6 ports:
#   LLM +0, embedding +1, memory +2, env (physics) +3, env (shopping) +4, WebShop +5
# (the run-time labeler uses +6, see lib/labeler.sh). The search starts at a block chosen from
# the job id, so different jobs start at different blocks, and takes the first block with no
# port in use on the node. Blocks lie below the kernel's ephemeral port range.
#   ASP_PORT_BASE=10000   lowest port of the search
#   ASP_FIXED_PORTS=1     keep the ASP_*_PORT values as set (defaults 18080, 18081, ...)
pick_ports() {
    if [[ "${ASP_FIXED_PORTS:-0}" == 1 ]]; then
        : "${ASP_LLM_PORT:=18080}" "${ASP_EMBED_PORT:=18081}" "${ASP_MEM_PORT:=18000}"
        : "${ASP_ENV_PORT:=18001}" "${ASP_SHOP_ENV_PORT:=18005}" "${ASP_WEBSHOP_PORT:=36004}"
        return 0
    fi
    local base=${ASP_PORT_BASE:-10000} span=10 top lo nblocks start i b p busy
    lo=$(cut -f1 /proc/sys/net/ipv4/ip_local_port_range 2>/dev/null || echo 32768)
    top=$(( lo < 32768 ? lo : 32768 ))
    nblocks=$(( (top - base) / span ))
    start=$(( ${SLURM_JOB_ID:-$$} % nblocks ))
    for ((i = 0; i < nblocks; i++)); do
        b=$(( base + ((start + i) % nblocks) * span ))
        busy=0
        for ((p = b; p < b + 6; p++)); do
            if command -v ss > /dev/null; then
                [[ -n "$(ss -Htan "( sport = :$p )" 2>/dev/null)" ]] && { busy=1; break; }
            elif (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
                busy=1; break
            fi
        done
        if (( ! busy )); then
            ASP_LLM_PORT=$b ASP_EMBED_PORT=$((b + 1)) ASP_MEM_PORT=$((b + 2))
            ASP_ENV_PORT=$((b + 3)) ASP_SHOP_ENV_PORT=$((b + 4)) ASP_WEBSHOP_PORT=$((b + 5))
            return 0
        fi
    done
    echo "no free block of 6 ports in $base-$top"; exit 1
}

# owns_port PORT PID: true if the socket listening on PORT belongs to PID or a descendant of
# it (also when ss cannot tell). Catches another job's server answering our health check.
owns_port() {
    local port=$1 root=$2 pids pid cur
    command -v ss > /dev/null || return 0
    pids=$(ss -Htlnp "( sport = :$port )" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u)
    [[ -n "$pids" ]] || return 0
    for pid in $pids; do
        cur=$pid
        while [[ -n "$cur" && "$cur" != 0 && "$cur" != 1 ]]; do   # walk up the parent chain
            [[ "$cur" == "$root" ]] && return 0
            cur=$(awk '{print $4}' "/proc/$cur/stat" 2>/dev/null)
        done
    done
    return 1
}
