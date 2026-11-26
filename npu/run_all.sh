#!/bin/sh
# On the SL2619 board, as root, in a directory holding build/*.vmfb, io/ and run_board.py: run every model over its
# inputs, save the outputs in out/ and print the timing (median of N calls on the first input). CPU and NPU
# governors are set to performance for the run, then restored. TORQ_PY: the Torq Python runtime of the board image.
: "${TORQ_PY:?set TORQ_PY to the torq python runtime directory of the board}"
CPU=/sys/devices/system/cpu/cpufreq/policy0/scaling_governor
NPU=$(ls -d /sys/class/devfreq/*synpu*/governor | head -1)
old_c=$(cat $CPU); old_n=$(cat $NPU)
echo performance > $CPU; echo performance > $NPU
mkdir -p out
run() { [ -f "$2" ] && PYTHONPATH=$TORQ_PY python3 run_board.py "$@" 2>&1 | grep -v Warn; }

# random inputs and timing (500 timed calls)
for m in kws ic ad vww sww; do run build/$m.vmfb io/${m}_x.npy out/${m}_out.npy 500; done
# real data, one process per file
for i in 0 1 2 3 4 5 6 7 8 9; do run build/ic.vmfb io/ic_x$i.npy out/ic_out$i.npy 20; done
for i in 0 1 2 3 4 5 6 7 8 9; do run build/kws.vmfb io/kwsr_x$i.npy out/kwsr_out$i.npy 20; done
for i in 0 1 2 3 4; do run build/vww.vmfb io/vwwc_x$i.npy out/vwwc_out$i.npy 20; done
run build/vww.vmfb io/vwws_xb.npy out/vwws_out.npy 20
for f in io/adr_xb*.npy; do run build/ad.vmfb $f out/$(basename $f .npy)_out.npy 20; done
run build/sww.vmfb io/swwr_xb.npy out/swwr_npu.npy 500
run build/sww_k11.vmfb io/swwr_xb.npy out/swwr_k11_out.npy 20     # the first rewrite, if built

echo $old_c > $CPU; echo $old_n > $NPU
