"""analysis/hardware.py reads a run's capacities from the files every run has."""
import json
from pathlib import Path

from agent_state_profiler.analysis.hardware import hardware

SMI = """\
|   0  NVIDIA H200                    On  |   00000000:BB:00.0 Off |                    0 |
| N/A   36C    P0             80W /  560W |       0MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
|   1  NVIDIA H200                    On  |   00000000:DB:00.0 Off |                    0 |
| N/A   32C    P0             80W /  560W |       0MiB / 143771MiB |      0%      Default |

index, name, power.limit [W], enforced.power.limit [W], power.default_limit [W], power.max_limit [W], clocks.max.sm [MHz], clocks.max.memory [MHz]
0, NVIDIA H200, 560.00 W, 560.00 W, 700.00 W, 700.00 W, 1980 MHz, 3201 MHz, [deprecated], Enabled
1, NVIDIA H200, 560.00 W, 560.00 W, 700.00 W, 700.00 W, 1980 MHz, 3201 MHz, [deprecated], Enabled
"""
PLACEMENT = """\
network namespace: private (lo counts only this job)
job cpus: 3,7,11,15,19,23,27,31,33,37,41,45,49,53,57,61
job mem nodes: 0-3
node0: cpus 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60 chip 0
node1: cpus 2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62 chip 0
node2: cpus 1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61 chip 1
node3: cpus 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63 chip 1
gpu 0 ( 00000000:BB:00.0): numa 3
gpu 1 ( 00000000:DB:00.0): numa 2
"""
VLLM = """\
(APIServer pid=1) INFO 12-21 23:28:54 [utils.py:233] non-default args: {'host': '127.0.0.1', 'port': 10030, 'model': '/tmp/x/models/qwen3.8-27b-fp8', 'max_model_len': 131072, 'served_model_name': ['Qwen/Qwen3.8-27B'], 'gpu_memory_utilization': 0.75}
(EngineCore pid=2) INFO 12-21 23:29:15 [gpu_model_runner.py:4566] Model loading took 27.64 GiB memory and 5.457287 seconds
(EngineCore pid=2) INFO 12-21 23:30:34 [gpu_worker.py:456] Available KV cache memory: 73.43 GiB
(EngineCore pid=2) INFO 12-21 23:30:34 [kv_cache_utils.py:1316] GPU KV cache size: 300,272 tokens
(EngineCore pid=2) INFO 12-21 23:30:34 [kv_cache_utils.py:1321] Maximum concurrency for 131,072 tokens per request: 8.82x
"""


def make_run(tmp_path, with_meta=False):
    (tmp_path / 'gpu-info.txt').write_text(SMI)
    (tmp_path / 'placement.txt').write_text(PLACEMENT)
    (tmp_path / 'vllm.log').write_text(VLLM)
    (tmp_path / 'host.txt').write_text('node-1.example\n')
    meta = {'kind': 'res_meta', 'time_ns': 0, 'mono_ns': 0}
    if with_meta:
        meta['capacity'] = {'host': 'node-1.example', 'gpus': [{'index': 0, 'name': 'NVIDIA H200', 'mem_total': 150000000000,
                                                                 'power_limit_w': 560.0, 'max_sm_mhz': 1980, 'numa': 3}],
                            'cpu': {'node_cores': 64, 'job_cores': 16, 'model': 'Xeon'},
                            'memory': {'node_total': 2 * 2 ** 40, 'cgroup_limit': 128 * 2 ** 30}}
    sample = {'kind': 'res_sample', 'time_ns': 1, 'mono_ns': 1, 'meminfo': {'MemTotal': 2163474784256, 'SwapTotal': 8589930496},
              'cgroup': {'max': 137438953472}}
    (tmp_path / 'resources.jsonl').write_text(json.dumps(meta) + '\n' + json.dumps(sample) + '\n')
    return tmp_path


def test_from_files(tmp_path):
    hw = hardware(make_run(tmp_path))
    assert [g['index'] for g in hw['gpus']] == [0, 1]
    g = hw['gpus'][0]
    assert g['name'] == 'NVIDIA H200' and g['mem_total'] == 143771 * 2 ** 20
    assert g['power_limit_w'] == 560 and g['max_sm_mhz'] == 1980 and g['max_mem_mhz'] == 3201 and g['numa'] == 3
    assert hw['gpus'][1]['numa'] == 2
    assert hw['cpu'] == {'job_cores': 16, 'numa_nodes': 4, 'node_cores': 64}
    assert hw['netns'] is True
    assert hw['memory'] == {'node_total': 2163474784256, 'swap_total': 8589930496, 'cgroup_limit': 137438953472}
    s = hw['servers']['llm']
    assert s['model'] == 'qwen3.8-27b-fp8' and s['max_model_len'] == 131072 and s['kv_cache_tokens'] == 300272
    assert s['kv_cache_gib'] == 73.43 and s['max_concurrency'] == 8.82 and s['weights_gib'] == 27.64
    assert hw['host'] == 'node-1.example'
    assert hw['text'].startswith('2× NVIDIA H200, 140 GiB each · 16 of 64 CPU cores · 128 GiB RAM limit of 2 TiB on the node')
    assert 'KV cache 300,272 tokens (73.4 GiB)' in hw['text']


def test_meta_wins(tmp_path):
    hw = hardware(make_run(tmp_path, with_meta=True))
    # the sampler's NVML record is preferred; nvidia-smi only fills what it lacks (GPU 1, mem clock)
    assert hw['gpus'][0]['mem_total'] == 150000000000 and hw['gpus'][0]['max_mem_mhz'] == 3201
    assert hw['gpus'][1]['name'] == 'NVIDIA H200'
    assert hw['cpu']['model'] == 'Xeon' and hw['cpu']['job_cores'] == 16
    assert hw['memory']['cgroup_limit'] == 128 * 2 ** 30 and hw['memory']['swap_total'] == 8589930496


def test_empty_run(tmp_path):
    hw = hardware(tmp_path)
    assert hw['gpus'] == [] and hw['text'] == '' and hw['servers'] == {} and 'netns' not in hw
