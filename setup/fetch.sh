#!/bin/sh
# Download the MLPerf Tiny reference models and the datasets the post used. Run from the repository root.
#   models/            the five int8 .tflite reference models (MLCommons, Apache 2.0)
#   downloads/tiny/    the MLPerf Tiny repository (its wake-word test recording and reference code)
#   downloads/...      CIFAR-10, Speech Commands v0.02 test set, ToyADMOS ToyCar (DCASE 2020), COCO val2017
# The datasets are large (COCO val2017 is about 1 GB) and keep their own licences; none is redistributed here.
set -e
mkdir -p models downloads io build out
cd downloads
[ -d tiny ] || git clone --depth 1 https://github.com/mlcommons/tiny.git tiny
T=tiny/benchmark/training
cp $T/keyword_spotting/trained_models/kws_ref_model.tflite ../models/kws.tflite
cp $T/image_classification/trained_models/pretrainedResnet_quant.tflite ../models/ic.tflite
cp $T/anomaly_detection/trained_models/ad01_int8.tflite ../models/ad.tflite
cp $T/visual_wake_words/trained_models/vww_96_int8.tflite ../models/vww.tflite
cp $T/streaming_wakeword/trained_models/str_ww_ref_model.tflite ../models/sww.tflite
# CIFAR-10 (python version), test batch only
[ -f cifar.tgz ] || curl -L -o cifar.tgz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar xzf cifar.tgz cifar-10-batches-py/test_batch cifar-10-batches-py/batches.meta
# Speech Commands v0.02 test set (Google, CC BY 4.0): one folder per label, as the kws reference uses it
if [ ! -d speech_commands_test ]; then
  curl -L -o sc_test.tgz http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz
  mkdir speech_commands_test && tar xzf sc_test.tgz -C speech_commands_test
fi
# ToyADMOS ToyCar, DCASE 2020 task 2 development data (Zenodo record 3678171)
[ -f toycar.zip ] || curl -L -o toycar.zip "https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip?download=1"
# COCO val2017 images and annotations
if [ ! -d coco/val2017 ]; then
  mkdir -p coco && cd coco
  curl -L -O http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip
  curl -L -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip
  cd ..
fi
echo "done: models/ and downloads/"
