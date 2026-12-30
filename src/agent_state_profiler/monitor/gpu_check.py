"""GPU health check before a run: load every visible GPU and refuse a GPU that cannot hold its
clocks (overheating, hardware slowdown), so a long measured run does not start on it.

    python -m agent_state_profiler.monitor.gpu_check [--seconds 20] [--out gpu_check.json]

Run by the job script (gpu_check in scripts/lib/servers.sh) before the model servers start.

Each visible GPU runs bf16 matrix multiplies for --seconds (all GPUs at once, as in the run).
During the second half NVML is read every 0.25 s: SM clock, temperature, throttle reasons.
A GPU fails when, under that load:
  - its median SM clock is below ASP_GPU_MIN_CLOCK_FRAC (0.5) of its maximum SM clock, or
    (a healthy H200 under this load sits at its power cap, sw_power, near 1300 of 1980 MHz,
    about 0.66; the overheated GPU this is for held 450 MHz, 0.23)
  - a thermal / hardware-slowdown throttle reason is set in more than 20% of the readings
    (sw_thermal, hw_thermal, hw_slowdown, hw_power_brake; sw_power alone is the normal power
    cap under full load and is only reported), or
  - its temperature reaches ASP_GPU_MAX_TEMP_C (87).
The measured bf16 TFLOP/s is reported too (not a criterion: it depends on the matrix size).

Exit status 0: all GPUs fine; 3: at least one failed (the reason is printed and written to
--out). Example of what it catches: a run whose agent GPU sat at 86-92 C with sw_thermal set
and its SM clock held at 450 MHz (max 1980), three times slower than a healthy H200.
"""
import argparse
import json
import os
import socket
import statistics
import sys
import threading
import time

BAD = {0x20: 'sw_thermal', 0x40: 'hw_thermal', 0x8: 'hw_slowdown', 0x80: 'hw_power_brake'}
INFO = {0x4: 'sw_power'}


def load(dev, seconds, n, done):
    import torch
    torch.cuda.set_device(dev)
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize(dev)
    t0, it = time.perf_counter(), 0
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize(dev)
        it += 10
    done[dev] = 2 * n ** 3 * it / (time.perf_counter() - t0) / 1e12


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=float(os.environ.get('ASP_GPU_CHECK_S', '20')))
    ap.add_argument('--size', type=int, default=8192)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    min_frac = float(os.environ.get('ASP_GPU_MIN_CLOCK_FRAC', '0.5'))
    max_temp = float(os.environ.get('ASP_GPU_MAX_TEMP_C', '87'))

    import pynvml as nv
    import torch
    nv.nvmlInit()
    ndev = torch.cuda.device_count()
    if ndev == 0:
        print('gpu check: no visible GPU', flush=True)
        sys.exit(3)
    # torch device i -> NVML handle: match by PCI bus id (CUDA_VISIBLE_DEVICES renumbers devices)
    handles = []
    for i in range(ndev):
        p = torch.cuda.get_device_properties(i)
        try:
            h = nv.nvmlDeviceGetHandleByPciBusId(f'{p.pci_domain_id:08X}:{p.pci_bus_id:02X}:{p.pci_device_id:02X}.0')
        except Exception:
            h = nv.nvmlDeviceGetHandleByIndex(i)
        handles.append(h)

    tflops, threads = {}, []
    for i in range(ndev):
        th = threading.Thread(target=load, args=(i, a.seconds, a.size, tflops), daemon=True)
        th.start()
        threads.append(th)
    time.sleep(a.seconds / 2)
    samples = {i: [] for i in range(ndev)}
    while any(th.is_alive() for th in threads):
        for i, h in enumerate(handles):
            try:
                fn = getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
                samples[i].append((nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                                   nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU), fn(h)))
            except Exception:
                pass
        time.sleep(0.25)
    for th in threads:
        th.join()

    report, failed = [], []
    for i, h in enumerate(handles):
        s = samples[i]
        max_clock = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)
        clock = statistics.median(x[0] for x in s) if s else 0
        temp = max((x[1] for x in s), default=0)
        reasons = {name: sum(1 for x in s if x[2] & bit) / len(s) for bit, name in {**BAD, **INFO}.items()} if s else {}
        why = []
        if clock < min_frac * max_clock:
            why.append(f'SM clock {clock} MHz under load < {min_frac:.0%} of max {max_clock} MHz')
        why += [f'{name} in {frac:.0%} of readings' for name, frac in reasons.items() if name in BAD.values() and frac > 0.2]
        if temp >= max_temp:
            why.append(f'temperature {temp} C >= {max_temp:.0f} C')
        r = dict(device=i, uuid=nv.nvmlDeviceGetUUID(h), name=nv.nvmlDeviceGetName(h), sm_clock_mhz=clock,
                 max_sm_clock_mhz=max_clock, max_temp_c=temp, throttle_frac={k: round(v, 2) for k, v in reasons.items() if v},
                 bf16_tflops=round(tflops.get(i, 0), 1), readings=len(s), ok=not why, why=why)
        report.append(r)
        if why:
            failed.append(r)
        print(f"gpu check: GPU {i} {'ok  ' if not why else 'FAIL'} clock {clock}/{max_clock} MHz, max {temp} C, "
              f"{r['bf16_tflops']} TFLOP/s bf16, throttle {r['throttle_frac'] or 'none'}"
              + (f" -> {'; '.join(why)}" if why else ''), flush=True)
    out = dict(host=socket.gethostname(), seconds=a.seconds, min_clock_frac=min_frac, max_temp_c=max_temp,
               gpus=report, ok=not failed)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=2)
    if failed:
        print(f'gpu check: FAILED on {out["host"]}; resubmit with --exclude={out["host"].split(".")[0]} '
              '(ASP_GPU_CHECK=0 skips the check)', flush=True)
        sys.exit(3)


if __name__ == '__main__':
    main()
