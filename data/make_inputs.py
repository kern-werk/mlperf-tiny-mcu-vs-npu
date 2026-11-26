"""Test inputs and LiteRT reference outputs for the first checks: 50 random int8 inputs per model, and the first
1,000 CIFAR-10 test images for the image classifier. Run from the repository root after setup/fetch.sh.
    python data/make_inputs.py   -> io/{kws,ic,ad,vww,sww}_x.npy, io/*_ref.npy, io/ic_labels.npy
"""
import pickle
import numpy as np
from ai_edge_litert.interpreter import Interpreter

rng = np.random.default_rng(0)
for m in ["kws", "ic", "ad", "vww", "sww"]:
    it = Interpreter(f"models/{m}.tflite"); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    shp = list(i["shape"])
    if m == "ic":
        d = pickle.load(open("downloads/cifar-10-batches-py/test_batch", "rb"), encoding="bytes")
        x = d[b"data"][:1000].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.int16) - 128
        x = x.astype(np.int8)[:, None]
        np.save("io/ic_labels.npy", np.array(d[b"labels"][:1000]))
    else:
        x = rng.integers(-128, 128, size=[50] + shp, dtype=np.int16).astype(np.int8)
    ys = []
    for xi in x:
        it.set_tensor(i["index"], xi); it.invoke(); ys.append(it.get_tensor(o["index"]).copy())
    np.save(f"io/{m}_x.npy", x); np.save(f"io/{m}_ref.npy", np.array(ys))
    print(m, x.shape)
lab, r = np.load("io/ic_labels.npy"), np.load("io/ic_ref.npy")
print("ic reference accuracy", (r.reshape(len(r), -1).argmax(1) == lab).mean())
