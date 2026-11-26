<!--
Draft for a Hackster.io project page. Each section below maps to a field of Hackster's project editor.
Images: upload the PNGs from docs/img/ where marked [image: ...]. Code: attach the GitHub repository.
-->

# Title

MLPerf Tiny on an Arduino Ventuno Q microcontroller and a 1 TOPS NPU

# Short description (Hackster's "elevator pitch", 140 characters max)

Five MLPerf Tiny models on a Cortex-M33 with no accelerator and on a 1 TOPS NPU, on real speech, sounds and photos: speed, memory, accuracy.

# Cover image

[image: docs/img/029-og.png]

# Difficulty / time

Advanced. About a day to reproduce, most of it downloading datasets and building sketches.

# Things used in this project

**Hardware components**

| Item | Qty |
|---|---|
| Arduino Ventuno Q (its STM32H5F5 microcontroller: Cortex-M33, 240 MHz, 1 MB flash and 128 KB of RAM per sketch) | 1 |
| Synaptics SL2619 board (SL2610 family, 1 TOPS Torq NPU, 2 GB DRAM, Linux) | 1 |
| A Linux PC (x86-64), for the Torq compiler | 1 |

**Software apps and online services**

- Arduino CLI with the Arduino Zephyr core 0.56.3 (`arduino:zephyr:ventunoq`)
- TensorFlow Lite Micro with CMSIS-NN, through the Arduino library Chirale_TensorFlowLite 2.0.0
- Synaptics Torq compiler and runtime 2.3.0 (`pip install "torq-compiler[onnx,tflite]==2.3.0"`)
- LiteRT (TensorFlow Lite) on the PC, as the reference
- OpenOCD, to read results from the microcontroller over SWD
- The MLPerf Tiny reference models (MLCommons)

# Story

## Why

AI chips are sold on TOPS, and the numbers keep growing. But many useful models are tiny: a keyword spotter, a wake word, a vibration monitor, a person detector. How far does a plain microcontroller go on them, and what does a small NPU add?

We took the two smallest chips in our lab and gave both the same five models:

- the STM32H5 microcontroller of an Arduino Ventuno Q, with no accelerator at all;
- the Synaptics SL2619, a Linux processor with a 1 TOPS NPU.

We fed them real speech, real machine sounds and real photos, and checked every answer against the reference.

## The five models

MLPerf Tiny is the standard benchmark for machine learning on microcontrollers. It defines five jobs and a reference int8 model for each. All five are small enough for a microcontroller's flash: from 54 KB to 333 KB of weights.

[image: docs/img/029-1-tasks.png]

| Job | Model | Weights | Multiply-adds | Real test data |
|---|---|---:|---:|---|
| Anomaly detection | autoencoder | 277 KB | 0.26 M | ToyCar recordings (ToyADMOS, DCASE 2020) |
| Wake word ("Marvin") | streaming CNN | 75 KB | 0.83 M | the benchmark's 10 s test recording |
| Keyword spotting | DS-CNN | 54 KB | 2.7 M | Speech Commands v0.02 test set |
| Person detection | MobileNet, 96 × 96 | 333 KB | 7.5 M | COCO val2017 photos |
| Image classification | ResNet-8 | 98 KB | 12.5 M | CIFAR-10 test set |

## Step 1: prepare the inputs the way the reference does

A model is only as good as its preprocessing. The `data/` scripts reproduce the MLPerf Tiny reference preprocessing in NumPy and librosa:

- MFCCs for keyword spotting;
- log-mel frames for the wake word and the anomaly detector;
- 96 × 96 photos for person detection, labelled as Visual Wake Words labels COCO: a person covering at least 0.5% of the photo.

Each script also runs the .tflite model in LiteRT on the PC. The outputs it saves are the reference that both chips must match.

```sh
pip install -r requirements.txt
setup/fetch.sh
python data/make_inputs.py
python data/audio_kws_sww.py kws && python data/audio_kws_sww.py sww
python data/ad_toycar_subset.py
python data/vww_coco.py data && python data/vww_coco.py ref
python data/split_inputs.py
```

## Step 2: the microcontroller

`mcu/gen_sketches.py` turns each model into an Arduino sketch. The model, a set of test inputs and their reference outputs become C arrays in `data.h`. The sketch runs every input, compares each output with the reference, then times 100 inferences.

```sh
python mcu/gen_sketches.py sketches
./build_run.sh sketches kws -O3        # on the Ventuno Q's Linux side, as root
```

Three things we hit on the Ventuno Q:

- **Build in static mode** (`--board-options link_mode=static`). In the default mode, sketches with a model inside never started, and the board gave no error.
- **Add an `__errno` stub.** The softmax layer's `expf` needs it, and the Zephyr loader does not export it. Two lines fix the link:

  ```c
  #undef __errno
  int *__errno(void) { static int e; return &e; }
  ```

- **Read the results over the debug port if the serial monitor stays empty.** `build_run.sh` reads them from RAM over SWD with OpenOCD, without halting the CPU, so the timing is undisturbed.

Arduino builds with `-Os` by default. Building with `-O3` cut every time by 21 to 30%, with the same outputs.

## Step 3: the NPU

On a Linux PC, the Torq compiler turns each .tflite into TOSA, fixes the batch size to 1, and compiles for the NPU:

```sh
tosa-converter-for-tflite models/kws.tflite --text -o build/kws.mlir
sed "s/tensor<?x/tensor<1x/g" build/kws.mlir > build/kws_b1.mlir
torq-compile build/kws_b1.mlir --torq-hw=SL2610 -o build/kws.vmfb
```

On the board, `npu/run_board.py` runs the compiled model over the saved inputs and times 500 calls. It also reads the NPU's own busy time from its driver.

Four of the five models compiled as delivered, with every layer on the NPU.

## Step 4: the wake word needed three rewrites

The microcontroller ran the wake-word model as delivered. The NPU's compiler did not accept it. To find out why, we cut the graph after each layer and ran every piece on the board. That found three problems, each fixed by an exact rewrite of the graph:

[image: docs/img/029-4-rewrite.png]

1. **Turn it sideways.** The model stores its audio as a column one pixel wide. The compiler accepts it, but the NPU hangs. Laid out as a row, the same bytes run.
2. **Split the wide kernel.** The hardware rejects a kernel 10 steps wide. Our first fix padded it to 11 with a zero weight. It compiled and passed random test inputs, but disagreed with the reference on 25 of 282 steps of the real recording. Single-layer tests (`npu/isolate/`) showed that the compiler handles kernels up to 7 wide correctly. So the final version computes the layer as two 5-wide halves, the second reading the input five steps later.
3. **Rewrite the last layer.** A kernel covering all 15 remaining time steps crashes the compiler. The same sum, written as a 1 × 1 convolution over 1,920 channels, compiles.

The lesson: a model that compiles is not yet a model that works. Test it on real data.

## Results

[image: docs/img/029-2-time.png]

| Job | NPU, per call | Microcontroller | NPU faster per call | Matched, NPU | Matched, microcontroller |
|---|---:|---:|---:|---:|---:|
| Anomaly detection | 0.56 ms | 3.7 ms | 7× | 34,000 / 34,000, exact | 680 / 680, within 5 steps |
| Wake word | 0.68 ms | 10.7 ms | 16× | 282 / 282 | 281 / 282 |
| Keyword spotting | 0.57 ms | 38 ms | 67× | 4,890 / 4,890 | 299 / 300 |
| Person detection | 0.70 ms | 120 ms | 171× | 500 / 500 | 100 / 100 |
| Image classification | 0.59 ms | 167 ms | 282× | 1,000 / 1,000 | 49 / 50 |

The microcontroller was tested on smaller sets, because each set had to fit in a sketch.

The microcontroller's three disagreements were all close calls, tipped by the two runtimes rounding intermediate results differently.

What the results show:

- **The microcontroller's time is easy to estimate.** Across these five models it does 63 to 77 million multiply-adds per second. Divide a model's multiply-adds by 70 million and you have its time on this chip, within about 10%.
- **The NPU's call time barely moves.** Each call takes about 0.6 ms, but the NPU itself works only 0.10 to 0.24 ms of it; the rest is the runtime around it.

## Does it fit on the microcontroller?

[image: docs/img/029-3-fit.png]

Flash is not the problem: the largest sketch uses under half of its 1 MB. RAM is. Person detection, the only model working on 96 × 96 images, needs a 99 KB arena: 77% of the 128 KB a sketch gets. A camera model at a higher resolution would not fit, whatever its speed.

## When a microcontroller is enough

- **Sound, vibration and other sensor signals:** models of up to a few million multiply-adds run in milliseconds to tens of milliseconds, with no accelerator and no Linux.
- **Images, if a few frames a second will do** and the activations fit in RAM: person detection at 96 × 96 runs about eight times a second.
- **The NPU** is for images at video rate and anything larger. The price is the toolchain: the model has to suit the compiler, and has to be checked on real data once it compiles.

The full write-up, with a section per model, is on our blog: https://kernwerk.org/blog/small-chips/

# Code

GitHub repository: https://github.com/kern-werk/mlperf-tiny-mcu-vs-npu

# Credits

- MLPerf Tiny reference models and preprocessing: MLCommons (Apache 2.0)
- Speech Commands v0.02: Google (CC BY 4.0)
- ToyADMOS ToyCar: the DCASE 2020 challenge
- CIFAR-10
- COCO val2017 photos: Flickr, CC BY 2.0
