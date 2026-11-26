# On the sideways sww graph (sideways.py), two exact rewrites for torq-compile:
#  1. %82, the 1x10 depthwise kernel ("No HW support"): extended to 1x11 with a zero
#     weight and one column of right padding. The weight zero point is 0, so the
#     extra tap adds nothing and the output is the same 15 columns.
#  2. %88, the 1x15 depthwise kernel over exactly 15 columns (assertion): a weighted
#     sum over all 15 columns per channel. The 1x15x128 input is reshaped (free) to
#     1x1x1x1920, channel index w*128+c, and multiplied by a 1x1 conv whose weights
#     are block-diagonal: W[c, w*128+c] = k[w, c]. Same accumulators, same bias.
# usage: python npu/sww/hw2.py IN.mlir OUT.mlir
import re, sys
import numpy as np
s = open(sys.argv[1]).read()


def const_bytes(name):
    m = re.search(rf'    {name} = "tosa.const"\(\) <{{values = dense<"0x([0-9A-F]+)"> : (tensor<[^>]+>)}}>', s)
    return np.frombuffer(bytes.fromhex(m.group(1)), dtype=np.int8), m.group(2)


def const_line(name, arr, ty):
    hx = arr.astype(np.int8).tobytes().hex().upper()
    return f'    {name} = "tosa.const"() <{{values = dense<"0x{hx}"> : {ty}}}> : () -> {ty}'


# 1. kernel 10 -> 11
k10, ty = const_bytes("%46")
assert ty == "tensor<1x10x1x128xi8>"
k11 = np.concatenate([k10.reshape(10, 128), np.zeros((1, 128), np.int8)])
s = s.replace(re.search(r'    %46 = "tosa.const".*\n', s).group(0), const_line("%46", k11, "tensor<1x11x1x128xi8>") + "\n")
s = s.replace("dense<[1, 10, 128, 1]>", "dense<[1, 11, 128, 1]>")
s = s.replace("(tensor<1x10x1x128xi8>, !tosa.shape<4>) -> tensor<1x10x128x1xi8>",
              "(tensor<1x11x1x128xi8>, !tosa.shape<4>) -> tensor<1x11x128x1xi8>")
l82 = re.search(r"    %82 = tosa\.depthwise_conv2d .*\n", s).group(0)
n82 = l82.replace("pad = array<i64: 0, 0, 0, 0>", "pad = array<i64: 0, 0, 0, 1>").replace("tensor<1x10x128x1xi8>", "tensor<1x11x128x1xi8>")
assert n82 != l82
s = s.replace(l82, n82)

# 2. the full-width kernel 15 -> a 1x1 conv over 1920 channels
k15, ty = const_bytes("%37")
assert ty == "tensor<1x15x1x128xi8>"
k = k15.reshape(15, 128)
W = np.zeros((128, 1920), np.int8)
for w in range(15):
    W[np.arange(128), w * 128 + np.arange(128)] = k[w]
l88 = re.search(r"    %88 = tosa\.depthwise_conv2d (%\d+), %87, (%\d+), (%\d+), (%\d+) \{(.*?)\} : .*\n", s)
x, bias, izp, wzp, attrs = l88.groups()
new = [const_line("%w88", W.reshape(128, 1, 1, 1920), "tensor<128x1x1x1920xi8>"),
       "    %f88s = tosa.const_shape  {values = dense<[1, 1, 1, 1920]> : tensor<4xindex>} : () -> !tosa.shape<4>",
       f"    %f88 = tosa.reshape {x}, %f88s : (tensor<1x1x15x128xi8>, !tosa.shape<4>) -> tensor<1x1x1x1920xi8>",
       f"    %88 = tosa.conv2d %f88, %w88, {bias}, {izp}, {wzp} {{{attrs}}} : (tensor<1x1x1x1920xi8>, "
       f"tensor<128x1x1x1920xi8>, tensor<128xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x1x1x128xi32>"]
s = s.replace(l88.group(0), "\n".join(new) + "\n")
open(sys.argv[2], "w").write(s)
print("ok")
