"""Shape the real-data inputs for the boards. Run from the repository root after the data/ scripts.
The NPU runtime fails after about 1,000 calls in one process, so long sets are split into files run one per process;
each input also gets the model's batch dimension of 1.
    io/ic_x0..9.npy       CIFAR-10, 100 photos each
    io/kwsr_x0..9.npy     Speech Commands, 500 clips each (the last one 390)
    io/kwsr_sub_*.npy     the 300 clips for the microcontroller: the first 25 of each of the 12 classes
    io/swwr_x.npy         the wake-word recording as 282 windows of 30 frames (one per 32 ms step); swwr_xb.npy batched
    io/adr_xb0..42.npy    ToyCar windows, 800 each
    io/vwws_xb.npy        the 16 photos of the figure, batched
"""
import numpy as np

ic = np.load("io/ic_x.npy")
for i in range(10):
    np.save(f"io/ic_x{i}.npy", ic[i * 100:(i + 1) * 100])

k = np.load("io/kwsr_x.npy")
for i in range(10):
    np.save(f"io/kwsr_x{i}.npy", k[i * 500:(i + 1) * 500][:, None])
y = np.load("io/kwsr_labels.npy")
sub = np.concatenate([np.where(y == c)[0][:25] for c in range(12)])
np.save("io/kwsr_sub_idx.npy", sub)
np.save("io/kwsr_sub_x.npy", k[sub]); np.save("io/kwsr_sub_ref.npy", np.load("io/kwsr_ref.npy")[sub])

s = np.load("io/swwr_spec.npy")
w = np.stack([s[i:i + 30] for i in range(len(s) - 29)])[:, :, None, :]
np.save("io/swwr_x.npy", w); np.save("io/swwr_xb.npy", w[:, None])

a = np.load("io/adr_x.npy")
for i in range(0, len(a), 800):
    np.save(f"io/adr_xb{i // 800}.npy", a[i:i + 800][:, None])

np.save("io/vwws_xb.npy", np.load("io/vwws_x.npy"))
print("ok:", len(ic), "photos,", len(k), "clips,", len(w), "wake-word windows,", len(a), "ToyCar windows")
