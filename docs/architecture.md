# System architecture

Five figures. `python3 docs/architecture/draw.py docs/architecture/mem_timeline_17498647.json`
regenerates the SVGs (`rsvg-convert -z 1.5` renders PNGs). The figures with a longer
explanation are on the Notion pages "Agent State Profiler 시스템 구조" and the report
"Contention and hint delivery".

## Figure 1: the path of one run

![pipeline](architecture/fig1-pipeline.svg)

`scripts/slurm/submit.sh` turns a workload and a model preset into one `sbatch` call. On the
GPU node `scripts/run/shopping.sh` (with `scripts/lib.sh`) enters a private network namespace,
checks the placement, stages the model and the venv to the node's NVMe, starts the servers,
runs the runner, and syncs the run directory to Lustre. It queues `scripts/slurm/update_site.sh`
(cpu-small, outside the namespace) which builds the missing views with `views/site.py`,
encrypts them and deploys `web/` to Vercel.

## Figure 2: the processes of one job and who calls whom

![job](architecture/fig2-job.svg)

The benchmark's own processes (runner, memory service, env service, WebShop server) are
MemoryArena code started through this package's entry points so the tracing hooks are in
place; the LLM, embedding and run-time labeler servers are vLLM. The profiler's processes
are the adapter daemon (`adapter/daemon.py`) and the samplers (`monitor/resources.py`,
`monitor/progress.py`). The process group names in the figure are the Groups chips of the
resource page.

## Figure 3: from raw data to analysis to the places it is read

![analysis](architecture/fig3-analysis.svg)

`docs/profiling.md` describes every file and tool in the middle column.

## Figure 4: from the Action–State graph to memory hints

![mapping](architecture/fig4-mapping-to-memory.svg)

The chain the whole project is built for: `state_access` / `state_derive` events → taxonomy
state (kind-fixed or labeled from content) → the adapter's online hints per state
(`adapter/hints.py`: expected reuse, priority, discardable, reconstructability) → a hint word
(17 bits, or the 3 PTE software bits) → create / update / access / release requests to the OS
side (`adapter/backend.py`: a log, or /dev/shm files with madvise). `adapter.replay` scores
the hints against what the run really did.

## Figure 5: where memory contention appeared in run 17498647

![memory](architecture/fig5-memory-timeline.svg)

The job cgroup (128 GiB) was at its limit while the model files were staged through the page
cache: 23 GiB reclaimed, 2.7 GiB refaulted. During the episodes the job used 54–80 GiB and
nothing was reclaimed. Data: `resources.jsonl` (cgroup section), summarised in
`architecture/mem_timeline_17498647.json`.
