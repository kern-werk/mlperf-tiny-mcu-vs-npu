"""Subset of ToyCar id_01 for the chips: the first 50 normal and 50 anomalous test clips (by name).
    python data/ad_toycar_subset.py
    -> io/adr_x.npy (int8 vectors, n x 640), adr_ref.npy (LiteRT outputs), adr_clips.json (name, anomalous, start, count, score)
       adr_show.npz: one normal and one anomalous clip for the figure: log-mel (128 x T) and per-window error
Same preprocessing as real_ad.py (the MLPerf Tiny reference).
"""
import os, sys, json, zipfile, io
import numpy as np, librosa
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__)); TINY = os.path.dirname(HERE); IO = os.path.join(TINY, "io")
TOYCAR = os.path.join(TINY, "downloads/toycar.zip")   # DCASE 2020 task 2 dev data, ToyCar (setup/fetch.sh)
it = Interpreter(os.path.join(TINY, "models/ad.tflite")); it.allocate_tensors()
I, O = it.get_input_details()[0], it.get_output_details()[0]
(si, zi), (so, zo) = I["quantization"], O["quantization"]

z = zipfile.ZipFile(TOYCAR)
names = sorted(n for n in z.namelist() if "/test/" in n and "_id_01_" in n and n.endswith(".wav"))
norm = [n for n in names if "/normal_" in n][:50]
anom = [n for n in names if "/anomaly_" in n][:50]
X, REF, clips, show = [], [], [], {}
start = 0
for n in norm + anom:
    y, sr = librosa.load(io.BytesIO(z.read(n)), sr=None, mono=True)
    lm = 10.0 * np.log10(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=512, n_mels=128, power=2.0) + sys.float_info.epsilon)
    k = lm.shape[1] - 4
    V = np.concatenate([lm[:, t:t + k].T for t in range(5)], axis=1)
    q = np.clip(np.round(V / si + zi), -128, 127).astype(np.int8)
    out = []
    for v in q:
        it.set_tensor(I["index"], v[None]); it.invoke(); out.append(it.get_tensor(O["index"])[0].copy())
    out = np.array(out)
    err = np.mean(np.square(V - (out.astype(np.float32) - zo) * so), axis=1)
    name = n.split("/")[-1]
    clips.append({"name": name, "anomalous": "anomaly" in name, "start": start, "count": len(q), "score": float(err.mean())})
    X.append(q); REF.append(out); start += len(q)
    show[name] = (lm, err, y[::8])
np.save(os.path.join(IO, "adr_x.npy"), np.concatenate(X))
np.save(os.path.join(IO, "adr_ref.npy"), np.concatenate(REF))
json.dump(clips, open(os.path.join(IO, "adr_clips.json"), "w"))
# for the figure: the median-score normal clip and the anomalous clip closest to the anomalous median
sn = sorted([c for c in clips if not c["anomalous"]], key=lambda c: c["score"])
sa = sorted([c for c in clips if c["anomalous"]], key=lambda c: c["score"])
a, b = sn[len(sn) // 2]["name"], sa[len(sa) // 2]["name"]
np.savez_compressed(os.path.join(IO, "adr_show.npz"), normal_name=a, anomaly_name=b,
                    normal_mel=show[a][0].astype(np.float16), anomaly_mel=show[b][0].astype(np.float16),
                    normal_err=show[a][1], anomaly_err=show[b][1],
                    normal_wave=show[a][2].astype(np.float16), anomaly_wave=show[b][2].astype(np.float16))
pos = np.array([c["score"] for c in clips if c["anomalous"]]); neg = np.array([c["score"] for c in clips if not c["anomalous"]])
auc = (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))
print("vectors", start, "clips", len(clips), "AUC on the 100", round(float(auc), 4), "show", a, b)
