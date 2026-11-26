#!/bin/sh
# Compile the five MLPerf Tiny models for the Synaptics SL2619's Torq NPU (SL2610 family), on an x86-64 Linux host.
# Needs the venv from requirements.txt: torq-compiler[onnx,tflite]==2.3.0. Run from the repository root.
#   build/M.mlir      TOSA, converted from the .tflite
#   build/M_b1.mlir   batch dimension fixed to 1 (the converter leaves it dynamic; Torq needs it static)
#   build/M.vmfb      the compiled model, for npu/run_board.py on the board
# The wake word (sww) does not compile as delivered: see npu/sww/rewrite.sh.
set -e
mkdir -p build
for m in ${@:-kws ic ad vww}; do
  tosa-converter-for-tflite models/$m.tflite --text -o build/$m.mlir
  sed "s/tensor<?x/tensor<1x/g" build/$m.mlir > build/${m}_b1.mlir
  torq-compile build/${m}_b1.mlir --torq-hw=SL2610 -o build/$m.vmfb > build/$m.log 2>&1 \
    && echo "$m ok, $(wc -c < build/$m.vmfb) bytes" || { echo "$m failed, see build/$m.log"; }
done
