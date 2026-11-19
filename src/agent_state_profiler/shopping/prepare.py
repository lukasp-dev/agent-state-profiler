"""Download official fixtures and select one shortest bundled shopping task."""
import os
from pathlib import Path
import json, requests, concurrent.futures, sys
from agent_state_profiler.paths import arena
ARENA=arena()
# OUT receives the selected task inputs; DATA the official product DB and search index.
OUT=Path(os.environ['ASP_SHOPPING_INPUTS'])
DATA=Path(os.environ['ASP_SHOPPING_DATA'])

def download(repo, name, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/datasets/{repo}/resolve/main/{name}'
    with requests.get(url,stream=True,timeout=(20,180)) as response:
        response.raise_for_status()
        size=int(response.headers.get('Content-Length',0))
        if dest.exists() and size and dest.stat().st_size==size:return
        tmp=dest.with_name(dest.name+'.partial')
        with tmp.open('wb') as f:
            for chunk in response.iter_content(8*1024*1024): f.write(chunk)
        tmp.replace(dest)
    print('downloaded',name,dest.stat().st_size,flush=True)

OUT.mkdir(parents=True,exist_ok=True)
download('ZexueHe/memoryarena','bundled_shopping/data.jsonl',OUT/'official_tasks.jsonl')
rows=[json.loads(line) for line in (OUT/'official_tasks.jsonl').read_text().splitlines() if line.strip()]
row=min(rows,key=lambda r:(len(r['questions']),sum(map(len,r['questions'])),r['id']))
(OUT/'selected_row.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n')
print('selected',row['id'],row['category'],'products',len(row['questions']),flush=True)
# Reuse the benchmark's own reconstruction without importing unrelated agents.
import importlib.util, types
path=ARENA/'env/env_systems/web_shopping_env/runtime/runner/task_files.py'
parent='shopping_fixture_runtime'
pkg=types.ModuleType(parent);pkg.__path__=[];sys.modules[parent]=pkg
paths=types.ModuleType(parent+'.runtime_paths');paths.MEMORYARENA_ROOT=ARENA
sys.modules[paths.__name__]=paths
runner_pkg=types.ModuleType(parent+'.runner');runner_pkg.__path__=[];sys.modules[runner_pkg.__name__]=runner_pkg
spec=importlib.util.spec_from_file_location(parent+'.runner.task_files',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
task=module._reconstruct_task_def_from_hf_row(row)
(OUT/'task.json').write_text(json.dumps(task,ensure_ascii=False,indent=2)+'\n')
api=requests.get('https://huggingface.co/api/datasets/ai-hyz/MemoryArena-product-db/tree/main',params={'recursive':True,'limit':1000},timeout=30);api.raise_for_status()
files=[x for x in api.json() if x['type']=='file']
# Full official product universe and full index; no replacement simulator or trimmed catalog.
names=[x['path'] for x in files if x['path'] in {'items_shuffle.json','items_ins_v2.json','domain_data.json'} or x['path'].startswith('search_engine/indexes-full/') or x['path'].startswith('product_catalog/')]
(OUT/'data_manifest.json').write_text(json.dumps([x for x in files if x['path'] in names],indent=2)+'\n')
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures=[pool.submit(download,'ai-hyz/MemoryArena-product-db',name,DATA/name) for name in names]
    for future in concurrent.futures.as_completed(futures):future.result()
