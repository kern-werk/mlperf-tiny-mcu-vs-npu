# Cut a TOSA mlir after value %N: return it instead of the real output.
# usage: python npu/sww/cut.py IN.mlir N OUT.mlir
import re, sys
src, n, dst = sys.argv[1], sys.argv[2], sys.argv[3]
L = open(src).read().split("\n")
defn = next(i for i, l in enumerate(L) if re.match(rf"\s*%{n} = ", l))
ty = re.search(r"-> (tensor<[^>]+>)\s*$", L[defn]).group(1)
ret = next(i for i, l in enumerate(L) if l.strip().startswith("return "))
out = L[:defn + 1] + [f"    return %{n} : {ty}"] + L[ret + 1:]
s = "\n".join(out)
# the function signature's result type
s = re.sub(r"(func\.func @\w+\([^)]*\)\s*->\s*\(?)tensor<[^>]+>", lambda m: m.group(1) + ty, s, count=1)
open(dst, "w").write(s)
