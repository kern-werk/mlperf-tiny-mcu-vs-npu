"""ToyCar (DCASE 2020 task 2 dev, test split) through the MLPerf Tiny anomaly detector, as its reference does:
log-mel 128 bins (n_fft 1024, hop 512, power 2, 10*log10), 5 frames -> 640-vectors; score = mean over the clip of
the squared error between the input and the autoencoder's output. AUC per machine id.
    python data/ad_toycar_auc.py   -> io/adr_scores.json, prints the AUC per toy car
"""
import os, sys, zipfile, io, json
import numpy as np, librosa
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__)); TINY = os.path.dirname(HERE); IO = os.path.join(TINY, "io")
TOYCAR = os.path.join(TINY, "downloads/toycar.zip")   # DCASE 2020 task 2 dev data, ToyCar (setup/fetch.sh)
it = Interpreter(os.path.join(TINY, "models/ad.tflite")); it.allocate_tensors()
I, O = it.get_input_details()[0], it.get_output_details()[0]
(si, zi), (so, zo) = I["quantization"], O["quantization"]


def mel(y, sr):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=512, n_mels=128, power=2.0)
    return 20.0 / 2.0 * np.log10(m + sys.float_info.epsilon)          # 128 x T


def vectors(lm):
    n = lm.shape[1] - 4
    return np.concatenate([lm[:, t:t + n].T for t in range(5)], axis=1)   # n x 640


def score(V):
    q = np.clip(np.round(V / si + zi), -128, 127).astype(np.int8)
    out = []
    for v in q:
        it.set_tensor(I["index"], v[None]); it.invoke()
        out.append(it.get_tensor(O["index"])[0].copy())
    out = np.array(out)
    rec = (out.astype(np.float32) - zo) * so
    return float(np.mean(np.square(V - rec))), q, out


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


z = zipfile.ZipFile(TOYCAR)
names = sorted(n for n in z.namelist() if n.startswith("ToyCar/test/") and n.endswith(".wav"))
res = []
keep = {}
for k, n in enumerate(names):
    y, sr = librosa.load(io.BytesIO(z.read(n)), sr=None, mono=True)
    lm = mel(y, sr)
    s, q, out = score(vectors(lm))
    base = n.split("/")[-1]
    mid = base.split("_id_")[1][:2]
    res.append((base, mid, base.startswith("anomaly"), s))
    if k % 200 == 0: print(k, base, round(s, 2), flush=True)
json.dump(res, open(os.path.join(IO, "adr_scores.json"), "w"))
for mid in sorted({r[1] for r in res}):
    pos = [r[3] for r in res if r[1] == mid and r[2]]; neg = [r[3] for r in res if r[1] == mid and not r[2]]
    print("id", mid, "AUC", round(auc(pos, neg), 4), "normal", len(neg), "anomaly", len(pos))
