# Isolated tests of exact kernel-10 depthwise decompositions on torq (input 1x1x24x128, zp -128, out 15).
#  addi32 : two 1x5 depthwise on slices [0:19] and [5:24], int32 accumulators added, one rescale
#  concat : slices concatenated on channels (1x1x19x256), one regular 1x5 conv2d 256 -> 128 with
#           W[o, k, c] = w[k, o] if c == o, w[k+5, o] if c == 128 + o, else 0
# usage: python npu/isolate/split.py build | check
import os, sys
import numpy as np

D = "iso"
C, W = 128, 24
rng = np.random.default_rng(1)


def hexs(a):
    return a.astype(np.int8).tobytes().hex().upper()


HEAD = [
    '    %b = "tosa.const"() <{values = dense<0> : tensor<128xi32>}> : () -> tensor<128xi32>',
    '    %izp = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>',
    '    %wzp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>',
    '    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>',
    '    %sh = "tosa.const"() <{values = dense<40> : tensor<1xi8>}> : () -> tensor<1xi8>',
    '    %z0 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>',
    '    %z8 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>',
    "    %s0 = tosa.const_shape  {values = dense<[0, 0, 0, 0]> : tensor<4xindex>} : () -> !tosa.shape<4>",
    "    %s5 = tosa.const_shape  {values = dense<[0, 0, 5, 0]> : tensor<4xindex>} : () -> !tosa.shape<4>",
    "    %sz = tosa.const_shape  {values = dense<[1, 1, 19, 128]> : tensor<4xindex>} : () -> !tosa.shape<4>",
    "    %xa = tosa.slice %arg0, %s0, %sz : (tensor<1x1x24x128xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x1x19x128xi8>",
    "    %xb = tosa.slice %arg0, %s5, %sz : (tensor<1x1x24x128xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x1x19x128xi8>",
]
ATT = "{acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>}"
RES = ("    %r = tosa.rescale %acc, %m, %sh, %z0, %z8 {input_unsigned = false, output_unsigned = false, per_channel = false, "
       "rounding_mode = DOUBLE_ROUND, scale32 = true} : (tensor<1x1x15x128xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, "
       "tensor<1xi8>) -> tensor<1x1x15x128xi8>")


def module(lines):
    body = "\n".join(HEAD + lines + [RES])
    return ("module {\n  func.func @main(%arg0: tensor<1x1x24x128xi8>) -> tensor<1x1x15x128xi8> {\n" + body +
            "\n    return %r : tensor<1x1x15x128xi8>\n  }\n}\n")


def build():
    w = rng.integers(-127, 128, (10, C)).astype(np.int8)
    np.save(f"{D}/split_w.npy", w)
    dw = lambda n, part: [
        f'    %w{n} = "tosa.const"() <{{values = dense<"0x{hexs(part)}"> : tensor<1x5x1x128xi8>}}> : () -> tensor<1x5x1x128xi8>',
        f"    %ws{n} = tosa.const_shape  {{values = dense<[1, 5, 128, 1]> : tensor<4xindex>}} : () -> !tosa.shape<4>",
        f"    %wr{n} = tosa.reshape %w{n}, %ws{n} : (tensor<1x5x1x128xi8>, !tosa.shape<4>) -> tensor<1x5x128x1xi8>"]
    a = dw("a", w[:5]) + dw("b", w[5:]) + [
        f"    %da = tosa.depthwise_conv2d %xa, %wra, %b, %izp, %wzp {ATT} : (tensor<1x1x19x128xi8>, tensor<1x5x128x1xi8>, tensor<128xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x15x128xi32>",
        f"    %db = tosa.depthwise_conv2d %xb, %wrb, %b, %izp, %wzp {ATT} : (tensor<1x1x19x128xi8>, tensor<1x5x128x1xi8>, tensor<128xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x15x128xi32>",
        "    %acc = tosa.add %da, %db : (tensor<1x1x15x128xi32>, tensor<1x1x15x128xi32>) -> tensor<1x1x15x128xi32>"]
    open(f"{D}/addi32.mlir", "w").write(module(a))
    Wc = np.zeros((C, 1, 5, 2 * C), np.int8)
    for o in range(C):
        Wc[o, 0, :, o] = w[:5, o]
        Wc[o, 0, :, C + o] = w[5:, o]
    c = [
        "    %xc = tosa.concat %xa, %xb {axis = 3 : i32} : (tensor<1x1x19x128xi8>, tensor<1x1x19x128xi8>) -> tensor<1x1x19x256xi8>",
        f'    %wc = "tosa.const"() <{{values = dense<"0x{hexs(Wc)}"> : tensor<128x1x5x256xi8>}}> : () -> tensor<128x1x5x256xi8>',
        f"    %acc = tosa.conv2d %xc, %wc, %b, %izp, %wzp {ATT} : (tensor<1x1x19x256xi8>, tensor<128x1x5x256xi8>, tensor<128xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x15x128xi32>"]
    open(f"{D}/concat.mlir", "w").write(module(c))
    x = rng.integers(-128, 128, (6, 1, 1, W, C)).astype(np.int8)
    x[0] = -128
    x[1] = -128; x[1, 0, 0, 12, :] = 127
    np.save(f"{D}/split_x.npy", x)
    print("addi32 concat")


def check():
    w = np.load(f"{D}/split_w.npy").astype(np.int64)
    x = np.load(f"{D}/split_x.npy")
    for n in ("addi32", "concat"):
        p = f"{D}/{n}_o.npy"
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            print(n, "no output"); continue
        o = np.load(p).astype(np.int64).reshape(len(x), 15, C)
        d = []
        for i in range(len(x)):
            a = x[i].reshape(W, C).astype(np.int64) + 128
            acc = np.stack([(a[t:t + 10] * w).sum(0) for t in range(15)])
            y = np.clip((acc * (1 << 30) + (1 << 39)) >> 40, -128, 127)
            d.append(int(abs(o[i] - y).max()))
        print(f"{n:8s} maxdiff per input {d}")


{"build": build, "check": check}[sys.argv[1]]()
