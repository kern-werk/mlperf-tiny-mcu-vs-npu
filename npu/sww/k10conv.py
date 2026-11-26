# Final fix of the 1x10 kernel (replaces the 1x11 + right-pad of hw2.py, which compiles but gives wrong results on real
# audio). Only convolutions, because torq crashes on slice/concat inside this graph:
#   %80 (1x1x24x128) -> conv2d 1x7, pad right 1, one-hot weights: channel c = x[t, c], channel 128+c = x[t+5, c]
#      -> 1x1x19x256 int32 -> rescale x1 (zero points -128 in and out): an exact int8 copy
#   -> conv2d 1x5 256 -> 128, W[o,k,o] = w[k,o], W[o,k,128+o] = w[k+5,o]  == the 1x10 depthwise, same accumulators.
# usage: python npu/sww/k10conv.py SIDE2.mlir OUT.mlir   (SIDE2 = output of hw2.py)
import re, sys
import numpy as np
s = open(sys.argv[1]).read()
m = re.search(r'    %46 = "tosa.const"\(\) <\{values = dense<"0x([0-9A-F]+)"> : tensor<1x11x1x128xi8>\}>', s)
k11 = np.frombuffer(bytes.fromhex(m.group(1)), np.int8).reshape(11, 128)
assert not k11[10].any()
w = k11[:10]
S = np.zeros((256, 1, 7, 128), np.int8)
for c in range(128):
    S[c, 0, 0, c] = 1
    S[128 + c, 0, 5, c] = 1
Wc = np.zeros((128, 1, 5, 256), np.int8)
for o in range(128):
    Wc[o, 0, :, o] = w[:5, o]
    Wc[o, 0, :, 128 + o] = w[5:, o]
L82 = re.search(r"    %82 = tosa\.depthwise_conv2d %80, %81, (%\d+), (%\d+), (%\d+) .*\n", s)
b, izp, wzp = L82.groups()
A0 = "{acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>}"
A1 = "{acc_type = i32, dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 1>, stride = array<i64: 1, 1>}"
hx = lambda a: a.tobytes().hex().upper()
new = f"""    %c82S = "tosa.const"() <{{values = dense<"0x{hx(S)}"> : tensor<256x1x7x128xi8>}}> : () -> tensor<256x1x7x128xi8>
    %c82b0 = "tosa.const"() <{{values = dense<0> : tensor<256xi32>}}> : () -> tensor<256xi32>
    %c82sh = tosa.conv2d %80, %c82S, %c82b0, {izp}, {wzp} {A1} : (tensor<1x1x24x128xi8>, tensor<256x1x7x128xi8>, tensor<256xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x19x256xi32>
    %c82m = "tosa.const"() <{{values = dense<1073741824> : tensor<1xi32>}}> : () -> tensor<1xi32>
    %c82s = "tosa.const"() <{{values = dense<30> : tensor<1xi8>}}> : () -> tensor<1xi8>
    %c82z = "tosa.const"() <{{values = dense<0> : tensor<1xi32>}}> : () -> tensor<1xi32>
    %c82x = tosa.rescale %c82sh, %c82m, %c82s, %c82z, {izp} {{input_unsigned = false, output_unsigned = false, per_channel = false, rounding_mode = DOUBLE_ROUND, scale32 = true}} : (tensor<1x1x19x256xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x19x256xi8>
    %c82w = "tosa.const"() <{{values = dense<"0x{hx(Wc)}"> : tensor<128x1x5x256xi8>}}> : () -> tensor<128x1x5x256xi8>
    %82 = tosa.conv2d %c82x, %c82w, {b}, {izp}, {wzp} {A0} : (tensor<1x1x19x256xi8>, tensor<128x1x5x256xi8>, tensor<128xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x15x128xi32>
"""
s = s.replace(L82.group(0), new)
s = re.sub(r"    %81 = tosa\.reshape %46, .*\n", "", s)
s = re.sub(r'    %46 = "tosa\.const".*\n', "", s)
open(sys.argv[2], "w").write(s)
print("ok")
