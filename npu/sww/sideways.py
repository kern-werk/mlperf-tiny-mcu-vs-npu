# Turn the sww TOSA graph sideways: activations 1xHx1xC become 1x1xHxC and the
# depthwise kernels Kx1 become 1xK. A dimension of size 1 does not change the
# memory order, so every reshape here is free and the result is identical.
# usage: python npu/sww/sideways.py IN.mlir OUT.mlir
import re, sys
L = open(sys.argv[1]).read().split("\n")
ACT = re.compile(r"tensor<1x(\d+)x1x(\d+)x(i8|i32)>")
shape_vals = {}                       # const_shape name -> line index
for i, l in enumerate(L):
    m = re.match(r"\s*(%\d+) = tosa\.const_shape", l)
    if m:
        shape_vals[m.group(1)] = i
out = []
for i, l in enumerate(L):
    if "tosa.const" in l or l.lstrip().startswith("func.func"):
        out.append(l); continue
    m = re.match(r"(\s*%\d+ = tosa\.reshape (%\d+), (%\d+) : \()(tensor<[^>]+>)(, !tosa\.shape<4>\) -> )tensor<(\d+)x1x(\d+)x1xi8>$", l)
    if m:   # depthwise weights: 1xKx1xC const -> KxCx... becomes 1xKxCx1
        k, c = m.group(6), m.group(7)
        si = shape_vals[m.group(3)]
        L[si] = L[si].replace(f"dense<[{k}, 1, {c}, 1]>", f"dense<[1, {k}, {c}, 1]>")
        out.append(f"{m.group(1)}{m.group(4)}{m.group(5)}tensor<1x{k}x{c}x1xi8>")
        continue
    l = ACT.sub(lambda m: f"tensor<1x1x{m.group(1)}x{m.group(2)}x{m.group(3)}>", l)
    l = re.sub(r"tensor<1x1x1x1x(\d+)x", r"tensor<1x1x1x\1x", l)
    l = l.replace("%arg0,", "%side_in,")
    if "tosa.depthwise_conv2d" in l:
        l = re.sub(r"tensor<(\d+)x1x(\d+)x1xi8>", r"tensor<1x\1x\2x1xi8>", l)
    out.append(l)
# rewrite const_shape lines changed above (they were appended before the edit)
for name, si in shape_vals.items():
    out[si] = L[si]
# the input stays 1x30x1x40: reshape it once, at the top of the body
body = next(i for i, l in enumerate(out) if l.lstrip().startswith("func.func")) + 1
out[body:body] = ["    %side_s = tosa.const_shape  {values = dense<[1, 1, 30, 40]> : tensor<4xindex>} : () -> !tosa.shape<4>",
                  "    %side_in = tosa.reshape %arg0, %side_s : (tensor<1x30x1x40xi8>, !tosa.shape<4>) -> tensor<1x1x30x40xi8>"]
open(sys.argv[2], "w").write("\n".join(out))
