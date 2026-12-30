# Run status: smoke tests and contention samples (2026-12-29)

## Terms

- **Smoke test:** one run per benchmark × baseline (memory system) on the smallest input
  (`SMOKE=1`). It checks that the code path runs end to end. It is hidden on the site as a
  test run.
- **Sample run:** the same combination on the input chosen for memory contention. These were
  meant for the paper and the site.

## Sample runs: cancelled on 2026-12-29

The sample runs were cancelled before they started, so that the KV-cache test (below) is not
delayed and the GPU budget is not spent. About 100 GPU-hours were left on gts-ag117.
`scripts/slurm/submit_samples.sh BENCHMARK BASELINE [--after SMOKE_JOB]` submits them again.

The planned samples were one input per benchmark, each run with every baseline:

| benchmark | input |
|---|---|
| shopping | the bundled task |
| physics | paper 2310.20045 (the smoke test runs the whole paper, so the smoke test is the sample) |
| AMA-Bench | episode 184 (WEB, 166K tokens) |
| BEAM | 100K chat 11 |

Kept: BEAM chat 11 × longcontext (17867346) and × memorag (17867347). They are the
unlimited-KV baselines that the KV test is compared against.

## Smoke test status by combination

`passed` means the job ended with exit code 0, `session_end runner_returned` was recorded,
and the summary was checked.

| benchmark | long context | mem0 | memgpt / letta | memorag | hipporag2 |
|---|---|---|---|---|---|
| shopping | passed 17855971 | passed 17854475 | pending 17867361 (17862702: throttled node) | passed 17856620 | passed 17856755 (a 300 s stall from the old preimport bug; timing not usable) |
| BEAM 100K | passed 17856833 | passed 17854489 | passed 17860540 | passed 17860545 | pending 17867355 (17864017: throttled node) |
| AMA-Bench | pending 17867365 (tokenizer fix, tested offline) | passed 17859639 | passed 17859242 (see note 1) | pending 17867792 (17860465: labeler hang, see note 2) | pending 17867353 (17860547: throttled node) |
| physics 2310.20045 | pending 17854472 | pending 17854476 | pending 17854478 | pending 17854480 | pending 17854484 |

Pending smoke jobs were set to `Nice=100`, so they start after the KV test.

1. AMA × memgpt: 13 of 279 Letta calls failed with "Finish reason was length", and accuracy
   was 0.17 on 12 questions. The run works, but the cause has to be found before its numbers
   are used.
2. AMA × memorag (17860465): the run-time labeler (gpt-oss-120b) stopped in vLLM's CUDA-graph
   memory profiling for 1 h. GPU 1 showed 100 % utilization at 119 W. Host memory stayed at
   108 GiB, so the memory limit was not the cause. The root cause is unknown: no stack was
   taken.

BEAM answer files from before the rsync fix (`--append-verify` / `--checksum` in
lib/local_disk.sh) can be doubled JSON. That affects 6 BEAM smoke runs; the scores computed
inside each job are not affected.

## KV-cache test (running next)

BEAM 100K chat 11, with the LLM KV cache fixed at 34 GiB (about 139K tokens; 32 GiB is about
130.9K tokens, which is below the 131,072-token maximum request):

- longcontext: 17869404
- memorag: 17869405

The prediction from the smoke runs is that only longcontext slows down, from prefix-cache
eviction. memorag (KV peak about 30K tokens) should not change. If that holds, the next run is
concurrent agents: `CONCURRENT=1` in scripts/run/beam.sh, one agent per chat, with
`CHATS=11,12,20,18`.

## Throttled nodes, excluded in every submission

- atl1-1-02-012-2-0
- atl1-1-02-014-9-0
