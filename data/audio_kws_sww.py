"""Real inputs for kws and sww, preprocessed as the MLPerf Tiny reference does (numpy port of its tf.signal code).

    python data/audio_kws_sww.py kws   -> io/kwsr_x.npy (int8 N x 49 x 10 x 1), kwsr_labels.npy, kwsr_files.json, kwsr_ref.npy
    python data/audio_kws_sww.py sww   -> io/swwr_spec.npy (int8 T x 40), swwr_ref.npy (windows x 3), swwr_wave.npy
Reference = LiteRT on the .tflite in models/. Needs downloads/speech_commands_test and downloads/tiny (setup/fetch.sh).
"""
import json, os, sys, wave
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = os.path.dirname(HERE)
IO = os.path.join(TINY, "io")
REF = os.path.join(TINY, "downloads/tiny/benchmark/training")


def read_wav(p):
    w = wave.open(p)
    n, ch = w.getnframes(), w.getnchannels()
    a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch)[:, 0]
    return a.astype(np.float32)


def hz_to_mel(f):
    return 1127.0 * np.log1p(f / 700.0)


def tf_mel_matrix(num_mel, num_bins, sr, lo, hi):
    """tf.signal.linear_to_mel_weight_matrix."""
    lin = np.linspace(0.0, sr / 2.0, num_bins)[1:]
    sm = hz_to_mel(lin)[:, None]
    edges = np.linspace(hz_to_mel(lo), hz_to_mel(hi), num_mel + 2)
    l, c, u = edges[:-2], edges[1:-1], edges[2:]
    w = np.maximum(0.0, np.minimum((sm - l) / (c - l), (u - sm) / (u - c)))
    return np.pad(w, [[1, 0], [0, 0]]).astype(np.float32)


def stft(x, n, step, win):
    nf = 1 + (len(x) - n) // step
    fft = 1 << (n - 1).bit_length()
    fr = np.stack([x[i * step:i * step + n] for i in range(nf)]) * win
    return np.fft.rfft(fr, fft)


def run(model, xs):
    it = Interpreter(os.path.join(TINY, "models", model + ".tflite"))
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in xs:
        it.set_tensor(i["index"], x.reshape(i["shape"]))
        it.invoke()
        out.append(it.get_tensor(o["index"]).reshape(-1).copy())
    return np.array(out)


def quant(model, f, trunc=False):
    it = Interpreter(os.path.join(TINY, "models", model + ".tflite"))
    s, z = it.get_input_details()[0]["quantization"]
    q = f / s + z
    q = np.trunc(q) if trunc else np.round(q)
    return np.clip(q, -128, 127).astype(np.int8)


# ---------------------------------------------------------------- kws
KWS_LABELS = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes", "_silence_", "_unknown_"]


def kws_features(a):
    a = a / np.max(a) if np.max(a) != 0 else a          # the reference divides by reduce_max
    a = np.pad(a, (0, max(0, 16000 - len(a))))[:16000]
    n = 480
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)      # hann, periodic
    spec = np.abs(stft(a, n, 320, win)).astype(np.float32)        # 49 x 257
    mel = spec @ tf_mel_matrix(40, 257, 16000, 20.0, 4000.0)
    lm = np.log(mel + 1e-6)
    N = 40
    k = np.arange(N)[:, None]
    nn = np.arange(N)[None, :]
    dct = 2.0 * np.cos(np.pi * k * (2 * nn + 1) / (2 * N)) / np.sqrt(2.0 * N)
    return (lm @ dct.T)[:, :10]                                    # 49 x 10


def kws():
    d = os.path.join(TINY, "downloads/speech_commands_test")
    files, labels = [], []
    for li, lab in enumerate(KWS_LABELS):
        for f in sorted(os.listdir(os.path.join(d, lab))):
            if f.endswith(".wav"):
                files.append(f"{lab}/{f}")
                labels.append(li)
    feats = np.stack([kws_features(read_wav(os.path.join(d, f))) for f in files])
    x = quant("kws", feats)[..., None]
    ref = run("kws", x)
    acc = float(np.mean(ref.argmax(1) == np.array(labels)))
    print("kws", len(files), "clips, reference accuracy", round(acc, 4))
    np.save(os.path.join(IO, "kwsr_x.npy"), x)
    np.save(os.path.join(IO, "kwsr_labels.npy"), np.array(labels))
    np.save(os.path.join(IO, "kwsr_ref.npy"), ref)
    json.dump(files, open(os.path.join(IO, "kwsr_files.json"), "w"))


# ---------------------------------------------------------------- sww
def sww_features(a):
    a = a / 2 ** 15
    c = 1 - 2 ** -5
    a = a - c * np.concatenate([[0.0], a[:-1]])
    n = 1024
    win = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))   # hamming, symmetric
    p = (np.abs(stft(a, n, 512, win)) ** 2) / n
    p = np.clip(p, 1e-30, p.max())
    mel = p @ tf_mel_matrix(40, 513, 16000, 0.0, 8000.0)
    lm = 10 * np.log10(mel)
    return np.clip((lm + 52) / 64.0, 0, 1)                          # T x 40


def sww():
    p = os.path.join(REF, "streaming_wakeword/short_wav_easy10s.wav")
    a = read_wav(p)
    f = sww_features(a)
    q = quant("sww", f, trunc=True)
    wins = [q[i:i + 30][:, None, :] for i in range(len(q) - 30 + 1)]
    ref = run("sww", np.stack(wins))
    prob = (ref[:, 0].astype(np.float32) + 128) / 256
    t_end = (np.arange(len(wins)) + 30) * 0.032                     # time at the end of each window
    print("sww frames", q.shape, "windows", len(wins))
    for th in (0.5, 0.95):
        hits = t_end[prob > th]
        print(" >", th, "at", np.round(hits, 2).tolist())
    np.save(os.path.join(IO, "swwr_spec.npy"), q)
    np.save(os.path.join(IO, "swwr_ref.npy"), ref)
    np.save(os.path.join(IO, "swwr_wave.npy"), a[::40].astype(np.int16))   # 400 Hz envelope, for the figure


if __name__ == "__main__":
    {"kws": kws, "sww": sww}[sys.argv[1]]()
