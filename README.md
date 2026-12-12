# EP-Enhancer

This project trains EP-Enhancer jointly with a YOLOv8 detector for underwater object detection. The repository includes the project's Ultralytics 8.4.13 source tree and the EP-Enhancer model configuration. Run the commands below from the project root to train a checkpoint, evaluate it and predict on new images.

## Install

Use a Python 3.12 virtual environment for this public release. The joint-training regression test passed on CPU with Python 3.12.3, PyTorch 2.5.1, and torchvision 0.20.1. Install the dependencies in that environment.

```sh
python -m pip install -r requirements.txt
```

For CUDA, use a matching GPU build of PyTorch and torchvision. The CPU commands below also work with the CPU builds.

## Train from scratch

Prepare YOLO-format labels and the train, validation and test splits. Copy `data_duo.example.yaml` to your dataset root and adjust its paths and class names to match your annotation files. Each `names` entry must describe the numeric ID actually used in those files.

```sh
python train.py --data /path/to/DUO/data_duo.yaml --device 0
```

Training initializes both the detector and enhancer from scratch. The default training image size is 640, the batch size is 4 and the epoch limit is 300. Use `--device cpu --no-amp` for CPU training. The trainer prints the run directory and saves the best checkpoint as `weights/best.pt` inside it.

## Evaluate and predict

Use the checkpoint from your training run in both commands. Replace `runs/train/exp` with the run directory printed during training and `underwater.jpg` with a local image, video or directory.

```sh
python val.py --data /path/to/DUO/data_duo.yaml --weights runs/train/exp/weights/best.pt --split test --device cpu
python predict.py --weights runs/train/exp/weights/best.pt --source underwater.jpg --device cpu
```

Predictions are saved under `runs/predict/`. If the evaluation labels assign different IDs to the same class names used for training, pass `--align-classes-by-name` to `val.py` to map those IDs by name.

## Implementation

The model is defined in `ultralytics/nn/modules/ep_enhancer.py` and registered as `EpEnhancer` in `ultralytics/cfg/models/v8/yolov8_EP.yaml`. It blends the original RGB image with the physics-guided restoration before detection. The detection head receives concatenated feature maps at strides 8, 16 and 32. During joint training, transmission consistency contributes with weight 0.2 every fourth batch and feature alignment with weight 0.05 every eighth batch. Each scheduled term is added once to the summed detection loss.

Run the regression checks with the standard Python test runner.

```sh
python -m unittest discover -s tests -v
```

## Acknowledgments

EP-Enhancer builds on the image-formation inversion and transmission consistency objective of Liu et al. Parts of the encoder and transmission decoder adapt their implementation. EP-Enhancer adds edge-guided transmission estimation, learned background-light estimation and feature alignment. The upstream MIT notice accompanies this project in `THIRD_PARTY_NOTICES.txt`. [Paper](https://doi.org/10.1016/j.patcog.2024.110435) · [UnitModule source](https://github.com/LEFTeyex/UnitModule)

The bundled framework retains its Ultralytics source headers and license text in `ultralytics/LICENSE`. [Ultralytics](https://github.com/ultralytics/ultralytics)
