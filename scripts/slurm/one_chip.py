#!/usr/bin/env python3
"""Did this job get one whole CPU chip? (require_one_chip in scripts/lib/placement.sh)

Reads the job's CPU set, the node's NUMA domains with their chip (physical package) and the
NUMA node of every visible GPU, and says whether everything sits on one chip and the job holds
all of that chip's CPUs, so no other job can use its cores, its L3 cache or its memory
controllers. Slurm itself cannot express this: it lists the node as 4 "sockets" (the NUMA
domains), not 2 chips.

stdin, one item per line:
    cpus <cpulist>                       the job's Cpus_allowed_list
    node <id> <chip> <cpulist>           one line per NUMA domain
    gpu <index> <numa>                   one line per visible GPU (numa may be ? or -1)
Prints one line: "yes chip N: ..." or "no: ..." and exits 0 / 1 (2 on bad input).
"""
import sys


def cpuset(s):
    out = set()
    for part in s.replace(' ', '').split(','):
        if not part:
            continue
        a, _, b = part.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    job = None
    nodes = {}      # numa id -> (chip, cpus)
    gpus = []       # (index, numa)
    for line in sys.stdin:
        f = line.split()
        if not f:
            continue
        if f[0] == 'cpus' and len(f) == 2:
            job = cpuset(f[1])
        elif f[0] == 'node' and len(f) == 4:
            nodes[int(f[1])] = (f[2], cpuset(f[3]))
        elif f[0] == 'gpu' and len(f) == 3:
            gpus.append((f[1], f[2]))
    if job is None or not nodes or not gpus:
        print('no: placement unknown (missing cpus, NUMA nodes or GPUs)')
        return 2
    chips = {}      # chip -> all cpus of that chip
    for chip, cpus in nodes.values():
        chips.setdefault(chip, set()).update(cpus)
    gpu_chips = set()
    for idx, numa in gpus:
        try:
            gpu_chips.add(nodes[int(numa)][0])
        except (ValueError, KeyError):
            print(f'no: GPU {idx} has no NUMA node ({numa}); cannot tell its chip')
            return 1
    cpu_chips = {chip for chip, cpus in chips.items() if job & cpus}
    if len(gpu_chips) > 1:
        print(f'no: the {len(gpus)} GPUs sit on chips {sorted(gpu_chips)}')
        return 1
    if len(cpu_chips) > 1:
        print(f'no: the {len(job)} CPUs span chips {sorted(cpu_chips)}')
        return 1
    chip = next(iter(gpu_chips))
    if cpu_chips != {chip}:
        print(f'no: GPUs on chip {chip}, CPUs on chip {sorted(cpu_chips)}')
        return 1
    missing = chips[chip] - job
    if missing:
        print(f'no: chip {chip} has {len(chips[chip])} CPUs, the job holds {len(job & chips[chip])}; '
              f'{len(missing)} left for other jobs')
        return 1
    print(f'yes chip {chip}: {len(gpus)} GPUs and all {len(chips[chip])} CPUs of the chip '
          f'(NUMA {sorted(n for n, (c, _) in nodes.items() if c == chip)})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
