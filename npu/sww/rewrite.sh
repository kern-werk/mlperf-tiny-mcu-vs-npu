#!/bin/sh
# The wake-word model on the Torq NPU: three exact graph rewrites, then compile. Run from the repository root,
# in the torq-compiler venv, after `npu/compile.sh sww` has made build/sww_b1.mlir (its compile fails).
#   1. sideways.py  activations 1xHx1xC -> 1x1xHxC: as delivered, every NPU job times out on the board
#   2. hw2.py       the 15-wide last layer as a 1x1 conv over 1920 channels (the original crashes the compiler),
#                   and the 10-wide kernel as 11 wide with a zero tap (rejected otherwise: "No HW support")
#   3. k10conv.py   replaces the 11-wide kernel, which compiles but gives wrong answers on real audio, with two
#                   5-wide halves side by side as 256 channels: exact
# `rewrite.sh k11` stops after step 2, the first version, to reproduce the wrong answers.
set -e
python npu/sww/sideways.py build/sww_b1.mlir build/sww_side.mlir
python npu/sww/hw2.py build/sww_side.mlir build/sww_side2.mlir
if [ "$1" = k11 ]; then
  torq-compile build/sww_side2.mlir --torq-hw=SL2610 -o build/sww_k11.vmfb && echo "build/sww_k11.vmfb"
  exit
fi
python npu/sww/k10conv.py build/sww_side2.mlir build/sww_npu.mlir
torq-compile build/sww_npu.mlir --torq-hw=SL2610 -o build/sww.vmfb && echo "build/sww.vmfb"
