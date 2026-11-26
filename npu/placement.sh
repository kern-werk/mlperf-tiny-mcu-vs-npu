#!/bin/sh
# Check that every layer runs on the NPU: dump the IR before Torq outlines CPU tasks and look for programs placed on
# the CSS core or the host CPU. None means the whole model is on the NPU. Run in the torq-compiler venv.
#   npu/placement.sh build/kws_b1.mlir build/sww_npu.mlir ...
for f in "$@"; do
  n=$(torq-compile "$f" --torq-hw=SL2610 -o /dev/null --mlir-print-ir-before=torq-outline-cpu-tasks 2>&1 \
      | grep -c -e "torq_hl.program<css" -e "torq_hl.program<host")
  echo "$f: $n programs off the NPU"
done
