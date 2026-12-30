"""The job's process tree and the group each process belongs to (llm, memory, runner, ...).

Used by both samplers that run beside the job (started by scripts/lib.sh): the progress.log
tick (ticks.py) and resources.jsonl (resources.py).

    tree = job_tree(root_pid) or full_scan_tree(root_pid)  # pid -> [ppid, cmdline, ...]
    groups = ProcessGroups(tree, root_pid, llm_port=18080, embed_port=18081)
    groups.of(pid)                                         # -> 'llm', 'memory', 'job', ...
"""
import os

PAGE_SIZE = os.sysconf('SC_PAGE_SIZE')

# Command-line fragments -> group (checked after the vLLM servers and the sampler itself).
COMMAND_GROUPS = (('launch_lite', 'webshop'), ('java', 'java'), ('trace_shopping', 'runner'),
                  ('shopping.run', 'runner'), ('ama_bench', 'runner'),
                  ('service_entry.py memory', 'memory'), ('services memory', 'memory'),
                  ('service_entry.py env', 'env'), ('services env', 'env'))
# Order in which groups are listed in progress.log lines.
GROUP_ORDER = ['llm', 'embed', 'runner', 'memory', 'env', 'webshop', 'java', 'job']


def _cmdline(pid):
    with open(f'/proc/{pid}/cmdline', 'rb') as f:
        return f.read().replace(b'\0', b' ').decode(errors='replace')


def full_scan_tree(root):
    """pid -> [ppid, cmdline, state, utime+stime ticks, rss bytes] for root and its
    descendants, found by reading /proc/*/stat of every process on the node."""
    procs = {}
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            with open(f'/proc/{name}/stat') as f:
                stat = f.read()
            fields = stat[stat.rindex(')') + 2:].split()
            state, ppid, cpu_ticks = fields[0], int(fields[1]), int(fields[11]) + int(fields[12])
            procs[int(name)] = [ppid, None, state, cpu_ticks, int(fields[21]) * PAGE_SIZE]
        except (OSError, ValueError, IndexError):
            pass
    children = {}
    for pid, (ppid, *_rest) in procs.items():
        children.setdefault(ppid, []).append(pid)
    tree, todo = {}, [root]
    while todo:
        pid = todo.pop()
        if pid not in procs:
            continue
        tree[pid] = procs[pid]
        todo.extend(children.get(pid, []))
    for pid, info in tree.items():
        try:
            info[1] = _cmdline(pid)
        except OSError:
            info[1] = ''
    return tree


def job_tree(root):
    """pid -> [ppid, cmdline] for root and its descendants, via the children files. None if
    the kernel has no /proc/<pid>/task/<tid>/children (then use full_scan_tree).

    Much cheaper than full_scan_tree on a shared node (~4000 processes, ~150 ms)."""
    if not os.path.exists(f'/proc/{root}/task/{root}/children'):
        return None
    tree, todo = {}, [(root, None)]
    while todo:
        pid, ppid = todo.pop()
        if pid in tree:
            continue
        try:
            cmd = _cmdline(pid)
            tids = os.listdir(f'/proc/{pid}/task')
        except OSError:
            continue
        tree[pid] = [ppid, cmd]
        for tid in tids:
            try:
                with open(f'/proc/{pid}/task/{tid}/children') as f:
                    kids = f.read().split()
            except OSError:
                continue
            todo.extend((int(kid), pid) for kid in kids)
    return tree


def _role_from_environment(pid):
    """ASP_PROC of the process: the role the job script gave it (inherited by its children)."""
    try:
        with open(f'/proc/{pid}/environ', 'rb') as f:
            for entry in f.read().split(b'\0'):
                if entry.startswith(b'ASP_PROC='):
                    return entry[len(b'ASP_PROC='):].decode()
    except OSError:
        pass
    return None


def process_group(pid, cmd, llm_port, embed_port):
    """Group of one process from its command line (or its ASP_PROC), None if unknown."""
    if 'progress' in cmd and 'sample' in cmd:
        return 'sample'
    if 'vllm' in cmd and 'asp-labeler/' in cmd:     # run-time taxonomy labeler (lib.sh start_labeler)
        return 'labeler'
    if 'vllm' in cmd and f'--port {embed_port}' in cmd:
        return 'embed'
    if 'vllm' in cmd and f'--port {llm_port}' in cmd:
        return 'llm'
    for fragment, group in COMMAND_GROUPS:
        if fragment in cmd:
            return group
    return _role_from_environment(pid)


class ProcessGroups:
    """Group of every process in a tree: its own (process_group), else its parent's; 'job'
    for unknown processes right under the root. Results are cached per instance."""

    def __init__(self, tree, root_pid, llm_port, embed_port, cache=None):
        self.tree, self.root_pid = tree, root_pid
        self.llm_port, self.embed_port = llm_port, embed_port
        self.cache = {} if cache is None else cache

    def of(self, pid):
        if pid in self.cache:
            return self.cache[pid]
        ppid, cmd = self.tree[pid][0], self.tree[pid][1]
        group = process_group(pid, cmd, self.llm_port, self.embed_port)
        if group is None:
            group = self.of(ppid) if ppid in self.tree and ppid != self.root_pid else 'job'
        self.cache[pid] = group
        return group


def group_rank(group):
    """Sort key: GROUP_ORDER first, anything else after."""
    return GROUP_ORDER.index(group) if group in GROUP_ORDER else 99
