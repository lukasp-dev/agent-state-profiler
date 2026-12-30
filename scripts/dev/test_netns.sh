#!/bin/bash
#SBATCH --job-name=asp-netns-test
#SBATCH --time=00:30:00
# Does a run work inside a private network namespace (ASP_NETNS=1, enter_netns in lib/netns.sh)?
# Checks, on a GPU node: CUDA (bf16 matmuls on every GPU, monitor/gpu_check), NVML, perf_event_open
# hardware counters, a vLLM server on 127.0.0.1 answering requests, no route to the outside, and
# that /proc/net/dev's lo inside counts only this job's bytes. ~3 min on one GPU. Prints PASS /
# FAIL per check and exits non-zero if any failed; files go to runs/<date-time>_netns-test.
#   sbatch $ASP_SLURM_ARGS --gres=gpu:h200:1 scripts/dev/test_netns.sh      (passed 2026-12-22, job 17493331)
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
export ASP_NETNS="${ASP_NETNS:-1}" ASP_LABELER=off ASP_SITE_UPDATE=0 ASP_GPU_CHECK_S="${ASP_GPU_CHECK_S:-5}"
enter_netns "$@"
new_run_dir netns-test
trap cleanup_children EXIT TERM INT
pass=0; fail=0
ok()  { echo "PASS $*"; pass=$((pass + 1)); }
bad() { echo "FAIL $*"; fail=$((fail + 1)); }

echo "== namespace"
echo "uid inside: $(id -u)   net ns: $(readlink /proc/self/ns/net)   host: $(hostname)"
grep -E '^ *lo:' /proc/net/dev | awk '{print "lo inside at start: " $2 " bytes, " $3 " packets"}'
# shellcheck disable=SC2015  # ok always succeeds, so this is if-then-else
[[ "${ASP_IN_NETNS:-}" == 1 ]] && ok "running inside the namespace" || bad "not in a namespace (ASP_IN_NETNS unset)"
setup_local_disk

echo "== CUDA"
if gpu_check; then ok "cuda: gpu_check ran on every GPU"; else bad "cuda: gpu_check (see $OUT/gpu_check.log)"; fi

echo "== NVML and perf counters"
if "$ASP_PYTHON" - <<'PY'
import os, sys, time
import pynvml
pynvml.nvmlInit()
n = pynvml.nvmlDeviceGetCount()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
name = pynvml.nvmlDeviceGetName(h); name = name.decode() if isinstance(name, bytes) else name
print(f"nvml: {n} GPU(s), first {name}, {pynvml.nvmlDeviceGetMemoryInfo(h).total >> 30} GiB, util {pynvml.nvmlDeviceGetUtilizationRates(h).gpu} %")
sys.path.insert(0, os.environ['ASP_ROOT'] + '/src')
from agent_state_profiler.monitor.hwcounters import HwCounters
hw = HwCounters()
info = hw.info()
if not hw.events or info.get('reason'):
    print('perf: no events:', info); sys.exit(1)
hw.sample({os.getpid(): 't'})
t = time.monotonic(); x = 0
while time.monotonic() - t < 0.3: x += 1
r = hw.sample({os.getpid(): 't'}).get('t') or {}
print(f"perf: events {info['events']}, this process: cycles {r.get('cycles')}, instructions {r.get('instructions')}, ipc {r.get('ipc')}")
sys.exit(0 if (r.get('cycles') or 0) > 0 else 1)
PY
then ok "nvml + perf counters"; else bad "nvml or perf counters"; fi

echo "== gpt-oss chat-format vocab (openai_harmony) without network"
if "$ASP_PYTHON" -c 'from openai_harmony import load_harmony_encoding, HarmonyEncodingName; load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)' 2> /dev/null; then
    ok "harmony: o200k_base.tiktoken loaded from TIKTOKEN_ENCODINGS_BASE=${TIKTOKEN_ENCODINGS_BASE:-unset}"
else
    bad "harmony: vocab load failed; a gpt-oss labeler would die here (see lib/netns.sh enter_netns)"
fi
echo "== vLLM embedding server inside the namespace"
[[ -n "${ASP_EMBED_PORT:-}" ]] || pick_ports
embed_model=$(stage_model embed "$ASP_EMBED_MODEL")
lo0=$(awk '/^ *lo:/{print $2}' /proc/net/dev); pk0=$(awk '/^ *lo:/{print $3}' /proc/net/dev)
"$ASP_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$embed_model" --served-model-name Qwen/Qwen3-Embedding-0.6B \
    --host 127.0.0.1 --port "$ASP_EMBED_PORT" --dtype bfloat16 --enforce-eager \
    --gpu-memory-utilization "$ASP_EMBED_GPU_UTIL" --runner pooling --convert embed \
    > "$OUT/vllm-embed.log" 2>&1 &
epid=$!
CHILDREN+=("$epid")
if wait_health embed "http://127.0.0.1:$ASP_EMBED_PORT/health" "$epid" 120; then
    ok "vllm: server up on 127.0.0.1:$ASP_EMBED_PORT"
    n=0
    for i in 1 2 3 4 5; do
        curl -fsS "http://127.0.0.1:$ASP_EMBED_PORT/v1/embeddings" -H 'Content-Type: application/json' \
            -d '{"model":"Qwen/Qwen3-Embedding-0.6B","input":"network namespace test"}' > "$OUT/embed-$i.json" && n=$((n + 1))
    done
    # shellcheck disable=SC2015  # ok always succeeds
    (( n == 5 )) && ok "vllm: $n/5 embedding requests answered ($(wc -c < "$OUT/embed-1.json") bytes each)" || bad "vllm: only $n/5 requests answered"
    curl -fsS "http://127.0.0.1:$ASP_EMBED_PORT/metrics" > "$OUT/metrics.txt" && ok "vllm: /metrics $(wc -c < "$OUT/metrics.txt") bytes (what the sampler scrapes every second)"
else
    tail -30 "$OUT/vllm-embed.log"; bad "vllm: server did not come up (see $OUT/vllm-embed.log)"
fi
lo1=$(awk '/^ *lo:/{print $2}' /proc/net/dev); pk1=$(awk '/^ *lo:/{print $3}' /proc/net/dev)
echo "lo inside during the vLLM part: $((lo1 - lo0)) bytes, $((pk1 - pk0)) packets (only this job)"

echo "== outside world"
if timeout 15 curl -sS -m 10 -o /dev/null https://huggingface.co 2> "$OUT/curl-out.txt"; then
    bad "external network reachable from inside the namespace"
else
    ok "no external network ($(tr -d '\n' < "$OUT/curl-out.txt" | cut -c1-80))"
fi
echo "== result: $pass passed, $fail failed"
(( fail == 0 ))
