"""Write the slim product catalog the shopping runner reads instead of items_shuffle.json.

MemoryArena's runner (env/.../runtime/runner/summary_build.py) loads the whole 5.5 GB
items_shuffle.json once per run, only to look up product names by ASIN for the per-step
result summary. It reads the file named by COMBO_WEBSHOP_PRODUCT_DATA when set, so we
give it a file with just the fields that lookup uses (asin plus name, with the same
fallbacks the loader applies: title, small_description). That cuts about 40 s and 11 GiB
of RSS from every run; nothing the agent sees changes, the WebShop server still loads
the full catalog. The output has the same shape as the input (a JSON list of products),
so the loader needs no change.

    python -m agent_state_profiler.workloads.shopping.slim_catalog <data dir>

reads <data dir>/items_shuffle.json and writes <data dir>/items_names.json atomically.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

try:
    import ijson  # streaming parser: the full file does not fit comfortably in RAM
except ImportError:  # pragma: no cover
    ijson = None

FIELDS = ('asin', 'name', 'title', 'small_description')


def _items(path: Path):
    if ijson is not None:
        with open(path, 'rb') as f:
            yield from ijson.items(f, 'item', use_float=True)
    else:
        with open(path, encoding='utf-8') as f:
            yield from json.load(f)


def slim(data_dir: Path, src_name: str = 'items_shuffle.json', out_name: str = 'items_names.json') -> Path:
    src = data_dir / src_name
    out = data_dir / out_name
    tmp = out.with_suffix('.json.tmp')
    t0 = time.time()
    n = kept = 0
    with open(tmp, 'w', encoding='utf-8') as w:
        w.write('[')
        for it in _items(src):
            n += 1
            asin = it.get('asin')
            if not asin:
                continue
            rec = {'asin': asin}
            for k in FIELDS[1:]:
                v = it.get(k)
                if v:
                    rec[k] = v
                    break  # the loader takes the first non-empty of these, in this order
            if kept:
                w.write(',\n')
            w.write(json.dumps(rec, ensure_ascii=False))
            kept += 1
        w.write(']\n')
    os.replace(tmp, out)
    print(f'{src_name}: {n} products, {kept} with an ASIN -> {out} '
          f'({out.stat().st_size / 2**20:.0f} MB) in {time.time() - t0:.0f}s')
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    slim(Path(argv[0]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
