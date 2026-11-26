"""Compare the NPU outputs (out/, copied back from the board) with the LiteRT reference (io/): same top answer,
bit-exact outputs, and the largest difference in quantisation steps. Run from the repository root.
    python analysis/compare.py   -> also writes out/kwsr_npu.npy, the 4,890 keyword outputs in one file
"""
import glob, os, re
import numpy as np


def parts(pat):
    fs = sorted(glob.glob(pat), key=lambda f: int(re.findall(r"(\d+)_out", f)[-1]))
    return np.concatenate([np.load(f).reshape(np.load(f).shape[0], -1) for f in fs]) if fs else None


def report(name, out, ref, top=True):
    if out is None:
        print(f"{name:28s} no output"); return
    out = out.reshape(len(out), -1).astype(int); ref = ref.reshape(len(ref), -1)[:len(out)].astype(int)
    agree = f"same answer {int((out.argmax(1) == ref.argmax(1)).sum())}/{len(out)}, " if top else ""
    print(f"{name:28s} {agree}exact {int((out == ref).all(1).sum())}/{len(out)}, max difference {int(abs(out - ref).max())} steps")


load = lambda f: np.load(f) if os.path.exists(f) else None
for m in ("kws", "ic", "ad", "vww", "sww"):
    report(f"{m} (random inputs)" if m != "ic" else "ic (first 1000 CIFAR-10)", load(f"out/{m}_out.npy"), np.load(f"io/{m}_ref.npy"), m != "ad")
report("ic, split runs", parts("out/ic_out*.npy"), np.load("io/ic_ref.npy"))
k = parts("out/kwsr_out*.npy")
if k is not None:
    np.save("out/kwsr_npu.npy", k)
report("kws, Speech Commands", k, np.load("io/kwsr_ref.npy"))
report("vww, COCO", parts("out/vwwc_out*.npy"), np.load("io/vwwc_ref.npy"))
report("sww, test recording", load("out/swwr_npu.npy"), np.load("io/swwr_ref.npy"))
report("sww, first rewrite (k11)", load("out/swwr_k11_out.npy"), np.load("io/swwr_ref.npy"))
report("ad, ToyCar windows", parts("out/adr_xb*_out.npy"), np.load("io/adr_ref.npy"), top=False)
