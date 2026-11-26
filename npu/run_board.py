# On the SL2619 board: run one compiled model (.vmfb) over saved inputs, save the outputs, then time it.
# usage: PYTHONPATH=<torq python runtime> python3 run_board.py MODEL.vmfb X.npy OUT.npy N_TIMED
# NPU busy time comes from the torq driver's statistics in sysfs.
import sys, time, json, numpy as np, iree.runtime as ireert

path, xpath, opath, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
STAT = "/sys/class/misc/torq/statistics/torq_inference_time"


def npu_us():
    return int(open(STAT).read().split()[0])


dev = ireert.get_device("torq")
ctx = ireert.SystemContext(config=ireert.Config(device=dev))
ctx.add_vm_module(ireert.VmModule.copy_buffer(ctx.instance, open(path, "rb").read()))
f = ctx.modules.module["main"]

X = np.load(xpath)
outs = []
for x in X:
    y = f(x)
    outs.append(np.asarray(y.to_host() if hasattr(y, "to_host") else y))
np.save(opath, np.array(outs))

x = X[0]
for _ in range(20):
    f(x)
ts, a = [], npu_us()
for _ in range(n):
    t0 = time.perf_counter()
    y = f(x)
    np.asarray(y.to_host() if hasattr(y, "to_host") else y)
    ts.append((time.perf_counter() - t0) * 1e3)
b = npu_us()
ts = np.array(ts)
print(json.dumps({"model": path.split("/")[-1], "n": n,
                  "wall_ms_median": round(float(np.median(ts)), 3),
                  "wall_ms_p90": round(float(np.percentile(ts, 90)), 3),
                  "npu_busy_ms": round((b - a) / n / 1e3, 3)}))
