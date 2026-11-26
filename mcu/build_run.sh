#!/bin/bash
# Build one generated sketch, flash it to the STM32H5 of the Arduino Ventuno Q, wait for it to finish, and read its
# results from RAM over SWD (without halting the CPU). Runs on the Ventuno Q's Linux side, as root, with the Arduino
# tools of the board image (arduino-cli as user arduino, openocd driving the STM32's SWD pins over GPIO).
#   mcu/build_run.sh SKETCHDIR MODEL [-O3]      e.g. mcu/build_run.sh sketches kws -O3
# SKETCHDIR is the output of gen_sketches.py. Arduino builds with -Os by default; -O3 cut every time by 21-30%.
# Results: kw_res = [status, n, same top answer, exact, exact values, values, max difference, first us,
#                    median us, min us, max us, arena bytes];  kw_done = 0x600DD00E when finished.
set -e
D=$(realpath $1); m=$2; opt=${3:--Os}; b=ventunoq
B=/tmp/kw_build/$m$opt
LIBS=${LIBS:-$(ls -d /home/arduino/.arduino15/internal/* | paste -sd,)}   # libraries the Arduino core's Bridge needs
OCD=${OCD:-"/opt/openocd/bin/openocd -s /opt/openocd/share/openocd/scripts -f /opt/openocd/openocd_gpiod.cfg"}
P=$(ls /home/arduino/.arduino15/packages/arduino/hardware/zephyr/*/platform.txt)
CF=$(grep '^compiler.c.flags=' $P | cut -d= -f2- | sed "s/-Os/$opt/")
XF=$(grep '^compiler.cpp.flags=' $P | cut -d= -f2- | sed "s/-Os/$opt/")
# static link mode: in the default (dynamic) mode, sketches with a model inside never start, with no error
su - arduino -s /bin/bash -c "arduino-cli compile -b arduino:zephyr:$b --board-options link_mode=static --libraries '$LIBS' \
  --build-path $B --build-property 'compiler.c.flags=$CF' --build-property 'compiler.cpp.flags=$XF' $D/$b/kw_$m" | grep -E "Sketch uses|Global|rror" >&2
su - arduino -c "arduino-cli upload -b arduino:zephyr:$b --board-options link_mode=static -p /dev/ttyACM0 --input-dir $B" > $B.upload.log 2>&1
T=$(ls -d /home/arduino/.arduino15/packages/zephyr/tools/arm-zephyr-eabi/*/bin)
addr() { $T/arm-zephyr-eabi-nm $B/kw_$m.ino.elf | awk -v s=$1 '$3==s{print $1}'; }
RES=$(addr kw_res); DONE=$(addr kw_done); PRED=$(addr kw_pred)
for i in $(seq 120); do
  sleep 5
  d=$($OCD -c init -c "mdw 0x$DONE 1" -c shutdown 2>&1 | awk '/^0x/{print $2}')
  [ "$d" = "600dd00e" ] || [ "$d" = "00000bad" ] && break
done
r=$($OCD -c init -c "mdw 0x$RES 12" -c shutdown 2>&1 | awk '/^0x/{for(i=2;i<=NF;i++) printf "%d ", strtonum("0x"$i)}')
p=$($OCD -c init -c "mdb 0x$PRED 64" -c shutdown 2>&1 | awk '/^0x/{for(i=2;i<=NF;i++) printf "%d ", strtonum("0x"$i)}')
echo "$m $opt done=$d res: $r pred: $p"
