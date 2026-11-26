"""Pack what the post-029 figures need from the real-data runs into io/real_fig.json (run from the repository root, after the board runs)."""
import json, wave, glob, os
import numpy as np

J = {}
# ---- kws: accuracy, NPU agreement, four example clips
lab = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes", "silence", "unknown"]
y = np.load("io/kwsr_labels.npy"); ref = np.load("io/kwsr_ref.npy").astype(int); x = np.load("io/kwsr_x.npy")
files = json.load(open("io/kwsr_files.json"))
npu = np.load("out/kwsr_npu.npy")
J["kws"] = {"n": int(len(y)), "ref_acc": float((ref.argmax(1) == y).mean()), "npu_agree": int((npu.argmax(1) == ref.argmax(1)).sum()),
            "npu_acc": float((npu.argmax(1) == y).mean()), "npu_maxdiff": int(abs(npu - ref).max()), "labels": lab,
            "per_class_acc": [float((ref.argmax(1)[y == c] == c).mean()) for c in range(12)]}
ex = []
for word in ("yes", "stop", "left", "unknown"):
    c = lab.index(word)
    idx = [i for i in np.where(y == c)[0] if True][3]
    a = wave.open(os.path.join("downloads/speech_commands_test", files[idx]))
    s = np.frombuffer(a.readframes(a.getnframes()), np.int16).astype(np.float32)
    s = np.pad(s, (0, max(0, 16000 - len(s))))[:16000]
    env = np.abs(s).reshape(160, 100).max(1)
    p = (ref[idx] + 128) / 256
    ex.append({"file": files[idx], "label": lab[y[idx]], "word": files[idx].split("/")[-1].split("_")[0] if word == "unknown" else word,
               "env": (env / max(1, env.max())).round(3).tolist(), "feat": x[idx].reshape(49, 10).astype(int).tolist(),
               "answer": lab[int(ref[idx].argmax())], "p": round(float(p.max()), 3)})
J["kws"]["examples"] = ex
# ---- sww: the 10 s recording
wav = np.load("io/swwr_wave.npy").astype(np.float32)
env = np.abs(wav[:4000]).reshape(500, 8).max(1)
sref = np.load("io/swwr_ref.npy").astype(int); snpu = np.load("out/swwr_npu.npy").reshape(-1, 3).astype(int)
sold = np.load("out/swwr_k11_out.npy")  # the first, 11-wide rewrite (npu/sww/rewrite.sh k11).reshape(-1, 3).astype(int)
J["sww"] = {"env": (env / env.max()).round(3).tolist(), "spec": np.load("io/swwr_spec.npy").astype(int).tolist(),
            "p_ref": ((sref[:, 0] + 128) / 256).round(3).tolist(), "p_npu": ((snpu[:, 0] + 128) / 256).round(3).tolist(),
            "p_old": ((sold[:, 0] + 128) / 256).round(3).tolist(),
            "npu_agree": int((snpu.argmax(1) == sref.argmax(1)).sum()), "old_agree": int((sold.argmax(1) == sref.argmax(1)).sum()),
            "n": int(len(sref)), "npu_maxdiff": int(abs(snpu - sref).max()), "old_maxdiff": int(abs(sold - sref).max()),
            "marvin": [[1.0, 0.7], [4.0, 0.8], [7.0, 0.9]], "frame_s": 0.032, "window": 30}
# ---- ad
show = np.load("io/adr_show.npz")
clips = json.load(open("io/adr_clips.json"))
J["ad"] = {"clips": [{"anomalous": c["anomalous"], "score": round(c["score"], 3), "name": c["name"]} for c in clips],
           "auc_all": {"01": 0.779, "02": 0.8356, "03": 0.6165, "04": 0.8317}}
for k in ("normal", "anomaly"):
    J["ad"][k] = {"name": str(show[k + "_name"]), "mel": np.asarray(show[k + "_mel"], np.float32)[::2, ::2].round(1).tolist(),
                  "err": np.asarray(show[k + "_err"]).round(2).tolist()}
outs = sorted(glob.glob("out/adr_xb*_out.npy"), key=lambda f: int(f.split("xb")[1].split("_")[0]))
if outs:
    o = np.concatenate([np.load(f).reshape(-1, 640) for f in outs]).astype(int)
    r = np.load("io/adr_ref.npy").astype(int)
    J["ad"]["npu_n"] = int(len(o)); J["ad"]["npu_maxdiff"] = int(abs(o - r[:len(o)]).max())
    J["ad"]["npu_exact_frac"] = float((o == r[:len(o)]).mean())
# ---- vww photos
vs = json.load(open("io/vwws_show.json"))
vn = np.load("out/vwws_out.npy").reshape(-1, 2).astype(int) if os.path.exists("out/vwws_out.npy") else None
for i, s in enumerate(vs):
    if vn is not None:
        s["npu"] = vn[i].tolist()
J["vww"] = {"photos": vs}
# ---- ic: first 8 CIFAR test images, label and reference answer
ic_ref = np.load("io/ic_ref.npy").reshape(-1, 10).astype(int); ic_y = np.load("io/ic_labels.npy")
cls = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
J["ic"] = {"labels": cls, "first": [{"label": cls[int(ic_y[i])], "answer": cls[int(ic_ref[i].argmax())],
                                     "p": round(float((ic_ref[i].max() + 128) / 256), 3)} for i in range(12)],
           "ref_acc": float((ic_ref.argmax(1) == ic_y[:len(ic_ref)]).mean()), "n": int(len(ic_ref))}
json.dump(J, open("io/real_fig.json", "w"))
print({k: (len(json.dumps(v)) // 1024) for k, v in J.items()}, "KB")
