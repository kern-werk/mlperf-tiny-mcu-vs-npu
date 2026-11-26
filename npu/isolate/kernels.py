# Isolated depthwise tests for torq: one layer, input 1x1xWx128 int8 (zp -128), random weights,
# output int32 accumulators rescaled with a simple per-tensor scale. Writes iso/<name>.mlir and the
# numpy reference function spec to iso/spec.json.  usage: python npu/isolate/kernels.py build | check
import json, os, sys
import numpy as np

D = "iso"
os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(0)
C = 128
CASES = {  # name: (W in, kernel, pad_l, pad_r, slice (start, len) or None)
    "k5v": (24, 5, 0, 0, None),
    "k7v": (24, 7, 0, 0, None),
    "k9v": (24, 9, 0, 0, None),
    "k11v": (25, 11, 0, 0, None),
    "k11same_sl": (24, 11, 5, 5, (5, 15)),   # centred kernel, zero tap last, crop [5:20]
    "k3v": (24, 3, 0, 0, None),
    "slice": (24, 0, 0, 0, (5, 15)),
}


def hexs(a):
    return a.astype(np.int8).tobytes().hex().upper()


def build():
    spec = {}
    for name, (W, K, pl, pr, sl) in CASES.items():
        w = rng.integers(-127, 128, (K, C)).astype(np.int8) if K else None
        lines = []
        cur, curW = "%arg0", W
        if K:
            outW = W + pl + pr - K + 1
            lines += [
                f'    %w = "tosa.const"() <{{values = dense<"0x{hexs(w)}"> : tensor<1x{K}x1x{C}xi8>}}> : () -> tensor<1x{K}x1x{C}xi8>',
                f"    %ws = tosa.const_shape  {{values = dense<[1, {K}, {C}, 1]> : tensor<4xindex>}} : () -> !tosa.shape<4>",
                f"    %wr = tosa.reshape %w, %ws : (tensor<1x{K}x1x{C}xi8>, !tosa.shape<4>) -> tensor<1x{K}x{C}x1xi8>",
                f'    %b = "tosa.const"() <{{values = dense<0> : tensor<{C}xi32>}}> : () -> tensor<{C}xi32>',
                '    %izp = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>',
                '    %wzp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>',
                f"    %acc = tosa.depthwise_conv2d %arg0, %wr, %b, %izp, %wzp {{acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, {pl}, {pr}>, stride = array<i64: 1, 1>}} : (tensor<1x1x{W}x{C}xi8>, tensor<1x{K}x{C}x1xi8>, tensor<{C}xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x{outW}x{C}xi32>",
                '    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>',
                '    %sh = "tosa.const"() <{values = dense<40> : tensor<1xi8>}> : () -> tensor<1xi8>',
                '    %z0 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>',
                '    %z8 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>',
                f"    %r = tosa.rescale %acc, %m, %sh, %z0, %z8 {{input_unsigned = false, output_unsigned = false, per_channel = false, rounding_mode = DOUBLE_ROUND, scale32 = true}} : (tensor<1x1x{outW}x{C}xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x{outW}x{C}xi8>",
            ]
            cur, curW = "%r", outW
        if sl:
            s0, n = sl
            lines += [
                f"    %ss = tosa.const_shape  {{values = dense<[0, 0, {s0}, 0]> : tensor<4xindex>}} : () -> !tosa.shape<4>",
                f"    %sz = tosa.const_shape  {{values = dense<[1, 1, {n}, {C}]> : tensor<4xindex>}} : () -> !tosa.shape<4>",
                f"    %o = tosa.slice {cur}, %ss, %sz : (tensor<1x1x{curW}x{C}xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x1x{n}x{C}xi8>",
            ]
            cur, curW = "%o", n
        body = "\n".join(lines)
        open(f"{D}/{name}.mlir", "w").write(
            f"module {{\n  func.func @main(%arg0: tensor<1x1x{W}x{C}xi8>) -> tensor<1x1x{curW}x{C}xi8> {{\n{body}\n"
            f"    return {cur} : tensor<1x1x{curW}x{C}xi8>\n  }}\n}}\n")
        x = rng.integers(-128, 128, (6, 1, 1, 1, W, C)).astype(np.int8)
        x[0] = -128
        x[1] = -128; x[1, 0, 0, 0, W // 2, :] = 127
        np.save(f"{D}/{name}_x.npy", x)
        spec[name] = (W, K, pl, pr, sl, w.tolist() if K else None)
    json.dump(spec, open(f"{D}/spec.json", "w"))
    print(" ".join(CASES))


def ref(x, W, K, pl, pr, sl, w):
    a = x.reshape(W, C).astype(np.int64) + 128
    if K:
        a = np.concatenate([np.zeros((pl, C), np.int64), a, np.zeros((pr, C), np.int64)])
        w = np.array(w, np.int64)
        n = len(a) - K + 1
        acc = np.stack([(a[t:t + K] * w).sum(0) for t in range(n)])
        y = np.clip((acc * (1 << 30) + (1 << 39)) >> 40, -128, 127)
    else:
        y = a - 128
    if sl:
        y = y[sl[0]:sl[0] + sl[1]]
    return y


def check():
    spec = json.load(open(f"{D}/spec.json"))
    for name, s in spec.items():
        p = f"{D}/{name}_o.npy"
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            print(name, "no output"); continue
        x = np.load(f"{D}/{name}_x.npy")
        o = np.load(p).astype(np.int64)
        d = [int(abs(o[i].reshape(-1, C) - ref(x[i], *s)).max()) for i in range(len(x))]
        print(f"{name:12s} maxdiff per input {d}")


{"build": build, "check": check}[sys.argv[1]]()
