"""Download the official shopping fixtures and select one shortest bundled shopping task.

Run once by hand before the first shopping run (README; scripts/run/shopping.sh checks for
its output):

    ASP_SHOPPING_INPUTS=<inputs dir> ASP_SHOPPING_DATA=<data dir> \\
        python -m agent_state_profiler.workloads.shopping.prepare

Into ASP_SHOPPING_INPUTS: official_tasks.jsonl (MemoryArena's bundled_shopping rows),
selected_row.json (fewest products, then shortest instructions, then row id), task.json
(the task MemoryArena's own code reconstructs from that row) and data_manifest.json.
Into ASP_SHOPPING_DATA: the full official product DB and search index (no replacement
simulator, no trimmed catalog). Files already complete are not downloaded again.
"""
import concurrent.futures
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import requests

from agent_state_profiler.paths import arena

TASKS_REPO = 'ZexueHe/memoryarena'
TASKS_FILE = 'bundled_shopping/data.jsonl'
PRODUCT_DB_REPO = 'ai-hyz/MemoryArena-product-db'
PRODUCT_DB_FILES = {'items_shuffle.json', 'items_ins_v2.json', 'domain_data.json'}
PRODUCT_DB_PREFIXES = ('search_engine/indexes-full/', 'product_catalog/')
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = (20, 180)     # connect, read
DOWNLOAD_WORKERS = 4
TASK_FILES_MODULE = 'env/env_systems/web_shopping_env/runtime/runner/task_files.py'


def download(repo, name, dest):
    """One file of a Hugging Face dataset repo, skipped when dest already has its size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{repo}/resolve/main/{name}'
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as response:
        response.raise_for_status()
        size = int(response.headers.get('Content-Length', 0))
        if dest.exists() and size and dest.stat().st_size == size:
            return
        partial = dest.with_name(dest.name + '.partial')
        with partial.open('wb') as f:
            for chunk in response.iter_content(DOWNLOAD_CHUNK_BYTES):
                f.write(chunk)
        partial.replace(dest)
    print('downloaded', name, dest.stat().st_size, flush=True)


def shortest_task(rows):
    """Fewest products, then the shortest instructions, then the row id."""
    return min(rows, key=lambda row: (len(row['questions']), sum(map(len, row['questions'])), row['id']))


def load_task_files_module(arena_root):
    """MemoryArena's task_files.py, imported alone (without the unrelated agents its package
    would import), with the module stubs it expects."""
    parent = 'shopping_fixture_runtime'
    package = types.ModuleType(parent)
    package.__path__ = []
    sys.modules[parent] = package
    runtime_paths = types.ModuleType(parent + '.runtime_paths')
    runtime_paths.MEMORYARENA_ROOT = arena_root
    sys.modules[runtime_paths.__name__] = runtime_paths
    runner_package = types.ModuleType(parent + '.runner')
    runner_package.__path__ = []
    sys.modules[runner_package.__name__] = runner_package
    spec = importlib.util.spec_from_file_location(parent + '.runner.task_files', arena_root / TASK_FILES_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def product_db_files():
    """The product DB repo's files to fetch: the full product universe and the full index."""
    api = requests.get(f'https://huggingface.co/api/datasets/{PRODUCT_DB_REPO}/tree/main',
                       params={'recursive': True, 'limit': 1000}, timeout=30)
    api.raise_for_status()
    files = [entry for entry in api.json() if entry['type'] == 'file']
    names = [entry['path'] for entry in files
             if entry['path'] in PRODUCT_DB_FILES or entry['path'].startswith(PRODUCT_DB_PREFIXES)]
    return files, names


def main():
    arena_root = arena()
    inputs = Path(os.environ['ASP_SHOPPING_INPUTS'])
    data = Path(os.environ['ASP_SHOPPING_DATA'])
    inputs.mkdir(parents=True, exist_ok=True)

    download(TASKS_REPO, TASKS_FILE, inputs / 'official_tasks.jsonl')
    rows = [json.loads(line) for line in (inputs / 'official_tasks.jsonl').read_text().splitlines() if line.strip()]
    row = shortest_task(rows)
    (inputs / 'selected_row.json').write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n')
    print('selected', row['id'], row['category'], 'products', len(row['questions']), flush=True)
    # Reuse the benchmark's own reconstruction.
    task = load_task_files_module(arena_root)._reconstruct_task_def_from_hf_row(row)
    (inputs / 'task.json').write_text(json.dumps(task, ensure_ascii=False, indent=2) + '\n')

    files, names = product_db_files()
    (inputs / 'data_manifest.json').write_text(json.dumps([f for f in files if f['path'] in names], indent=2) + '\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(download, PRODUCT_DB_REPO, name, data / name) for name in names]
        for future in concurrent.futures.as_completed(futures):
            future.result()


if __name__ == '__main__':
    main()
