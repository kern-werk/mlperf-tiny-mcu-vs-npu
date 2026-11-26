# MLPerf Tiny on a microcontroller and a 1 TOPS NPU

The code and data behind the post [What small chips can do](https://kernwerk.org/blog/small-chips/).

We ran the five MLPerf Tiny reference models on the two smallest chips in our lab, on real data:

- **The STM32H5 microcontroller of an Arduino Ventuno Q:** a Cortex-M33 at 240 MHz, with no accelerator. The models ran with TensorFlow Lite Micro and CMSIS-NN, as Arduino sketches.
- **The Synaptics SL2619:** a Linux processor with a 1 TOPS Torq NPU, from the SL2610 family. The models were compiled with Synaptics' Torq compiler 2.3.0.

Every output was checked against the TensorFlow Lite (LiteRT) reference on a PC.

![Time per inference](docs/img/029-2-time.png)

| Job | Multiply-adds | NPU, per call | NPU busy | Microcontroller (-O3) | Matched the reference, NPU | Matched the reference, microcontroller |
|---|---:|---:|---:|---:|---:|---:|
| Anomaly detection | 0.26 M | 0.56 ms | 0.10 ms | 3.7 ms | 34,000 of 34,000 windows, exact | 680 of 680, within 5 steps |
| Wake word | 0.83 M | 0.68 ms | 0.24 ms | 10.7 ms | 282 of 282 steps | 281 of 282 |
| Keyword spotting | 2.7 M | 0.57 ms | 0.10 ms | 38 ms | 4,890 of 4,890 clips | 299 of 300 |
| Person detection | 7.5 M | 0.70 ms | 0.18 ms | 120 ms | 500 of 500 photos | 100 of 100 |
| Image classification | 12.5 M | 0.59 ms | 0.13 ms | 167 ms | 1,000 of 1,000 photos | 49 of 50 |

How the numbers were measured:

- **NPU, per call:** one call through the Synaptics runtime from Python, the median of 500.
- **NPU busy:** the time the NPU itself works, read from its driver.
- **Microcontroller:** the median of 100 runs.
- **Matched:** the chip gave the same answer as the reference, which is not the same as the right answer.

The wake word only runs on the NPU after three rewrites of its graph, described [below](#the-wake-word-on-the-npu).

## What is here

```
setup/fetch.sh            download the five reference models and the datasets
requirements.txt          Python packages for the host side

data/                     test inputs, prepared the way the MLPerf Tiny reference code prepares them
  make_inputs.py            50 random inputs per model, and the first 1,000 CIFAR-10 test photos
  audio_kws_sww.py          Speech Commands clips (keyword spotting); the benchmark's 10 s wake-word recording
  ad_toycar_auc.py          every ToyCar test run through the anomaly detector: AUC per toy car
  ad_toycar_subset.py       100 ToyCar runs (50 normal, 50 anomalous) for the chips
  vww_coco.py               500 COCO val2017 photos, labelled the way Visual Wake Words labels them
  vww_show.py               the 16 freely licensed COCO photos shown in the post
  split_inputs.py           batch and split the sets for the boards

npu/                      Synaptics SL2619, Torq NPU
  compile.sh                .tflite -> TOSA -> batch 1 -> torq-compile -> .vmfb
  sww/                      the wake-word rewrites (see below)
  isolate/                  single-layer tests used to find which kernels the NPU computes correctly
  placement.sh              check that no layer was left on a CPU core
  run_board.py              on the board: run a model over saved inputs, save outputs, time it
  run_all.sh                on the board: every model and every input set, with fixed governors

mcu/                      Arduino Ventuno Q, STM32H5
  gen_sketches.py           one sketch per model and input set: model, inputs and reference outputs as C arrays
  build_run.sh              build (-Os or -O3), flash, read the results over SWD
  example_sketch/           one generated sketch, without its data.h

analysis/
  compare.py                NPU outputs against the reference
  pack_figures.py           pack the real-data results for the figures

figures/                  the post's figures, from results/
results/                  the measured results the figures and the post use
docs/img/                 the figures, as SVG and PNG
```

## Reproduce

**1. On the host** (Linux or macOS, Python 3.12):

```sh
pip install -r requirements.txt
setup/fetch.sh                      # models/ and downloads/ (COCO alone is about 1 GB)
python data/make_inputs.py
python data/audio_kws_sww.py kws && python data/audio_kws_sww.py sww
python data/ad_toycar_auc.py && python data/ad_toycar_subset.py
python data/vww_coco.py data && python data/vww_coco.py ref && python data/vww_show.py
python data/split_inputs.py
```

**2. Compile for the NPU**, on an x86-64 Linux host, in a separate virtual environment:

```sh
pip install "torq-compiler[onnx,tflite]==2.3.0" "torq-runtime==2.3.0"
npu/compile.sh                      # kws ic ad vww
npu/compile.sh sww || true          # fails as delivered; makes build/sww_b1.mlir
npu/sww/rewrite.sh                  # build/sww.vmfb
npu/placement.sh build/*_b1.mlir build/sww_npu.mlir
```

**3. Run on the SL2619 board.** Copy `build/*.vmfb`, `io/` and `npu/run_board.py` to the board. Then run, as root:

```sh
TORQ_PY=<the board image's Torq Python runtime> ./run_all.sh
```

Copy `out/` back and run `python analysis/compare.py`.

**4. Run on the Ventuno Q microcontroller.** Generate the sketches on the host:

```sh
python mcu/gen_sketches.py sketches
```

Copy `sketches/` and `mcu/build_run.sh` to the Ventuno Q's Linux side. Then, as root, run each model, for example:

```sh
./build_run.sh sketches kws -O3
```

**5. Figures:** `python analysis/pack_figures.py` packs the real-data results. Then:

```sh
cd figures && python make_figures.py    # writes docs/img/
```

The files in `results/` are the ones the post used. Running `figures/make_figures.py` on them reproduces the published figures byte for byte.

## The wake word on the NPU

The microcontroller ran the wake-word model as delivered. Torq 2.3.0 did not. To find out why, we cut the graph after each layer (`npu/sww/cut.py`), then compiled and ran every prefix on the board. That found three problems:

| Problem | Symptom | Rewrite, exact |
|---|---|---|
| Activations stored as a column, 1 × H × 1 × C | compiles, every NPU job times out | `sideways.py`: 1 × 1 × H × C. The reshapes are free, the bytes are the same |
| A depthwise kernel 10 wide | rejected: "No HW support" | `k10conv.py`: two 5-wide halves, the second reading the input 5 steps later, side by side as 256 channels |
| The last kernel spans all 15 time steps | compiler assertion | `hw2.py`: flatten to 1,920 channels, then a 1 × 1 convolution with block-diagonal weights |

![The three rewrites](docs/img/029-4-rewrite.png)

The first fix for the 10-wide kernel padded it to 11 wide with a zero weight (`rewrite.sh k11`). It compiled and passed random test inputs. On the real recording it disagreed with the reference on 25 of 282 steps: Torq computes 9- and 11-wide kernels as if they were centred. `npu/isolate/` holds the single-layer tests that showed this: kernels up to 7 wide are computed correctly. The final version uses only convolutions, because Torq also crashed on slice and concat in this graph.

## Notes for Arduino users

These come from the Ventuno Q, with the Arduino Zephyr core 0.56.3 and the Chirale_TensorFlowLite 2.0.0 library:

- **Build in static mode** (`--board-options link_mode=static`). In the default dynamic mode, sketches with a model inside never started, and the board gave no error.
- **Add an `__errno` stub** (`errno_stub.c`). The softmax layer's `expf` needs it, and the Zephyr loader does not export it.
- **The serial monitor showed nothing** from these sketches. `build_run.sh` reads the results from RAM over SWD instead, which also leaves the timing undisturbed.
- **Speed:** across these five models the microcontroller does 63 to 77 million multiply-adds per second. A model's time on this chip is close to its multiply-adds divided by 70 million.

## Data and licences

The code in this repository is under the Apache License 2.0, the same licence as [MLPerf Tiny](https://github.com/mlcommons/tiny), whose reference models and preprocessing it uses.

No dataset is redistributed here; `setup/fetch.sh` downloads them from their sources:

- Speech Commands v0.02 (Google, CC BY 4.0)
- the MLPerf Tiny wake-word test recording (MLCommons, Apache 2.0)
- ToyADMOS ToyCar, from the DCASE 2020 challenge
- CIFAR-10
- COCO val2017

`results/real_fig.json` contains the 16 COCO photos shown in the post, at 96 × 96 pixels. They are Flickr photos under CC BY 2.0; the post credits each one.

Questions, or a model to test on these boards: [maxime@kernwerk.org](mailto:maxime@kernwerk.org).
