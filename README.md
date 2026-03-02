# From Training to Deployment: A Practical Strawberry Disease Recognition System Based on OpenMMLab
[English](README.md) | [中文](README_zh.md)

Hello everyone, today I'd like to share a complete computer vision project—building a high-precision, deployable strawberry disease recognition system based on the OpenMMLab ecosystem. This project covers the entire process: data preparation, model training, model compression (pruning), model conversion (TensorRT), and deployment on an edge device (Jetson Nano). I hope this blog post can provide some inspiration for friends who are learning OpenMMLab or working on agricultural AI implementation.

## Introduction

In precision agriculture, quickly and accurately identifying crop diseases is crucial for ensuring yield. Strawberries, as a high-value cash crop, have a wide variety of diseases (the dataset contains 77 categories) and suffer from severe sample imbalance. This requires our model to not only "accurately recognize" common diseases but also "capture" rare ones, while simultaneously being able to run in real-time on resource-constrained edge devices (such as a Jetson Nano mounted on a robot dog).

OpenMMLab provides a complete toolchain: MMPretrain for training, MMRazor for compression, and MMDeploy for deployment. This article will build and optimize a strawberry disease recognition system step by step based on these three core libraries.

## System Architecture Design

The entire system follows a clear multi-stage process, as shown in the diagram below:

![Figure 1 System Blueprint](img/Fig1_en.png)

**Figure 1 System Blueprint**

**Process Description**:

1.  **Data Acquisition and Preparation**: Download the strawberry disease dataset from Kaggle and split it into training/validation/test sets according to the standard format.
2.  **Data Preprocessing and Augmentation**: Define a pipeline including strategies like MixUp, CutMix, and RandAugment to improve model generalization.
3.  **Model Training**: Train the ConvNeXt V2 baseline model using MMPretrain on a local NVIDIA GeForce RTX 4070.
4.  **Performance Evaluation**: Calculate accuracy, macro average precision/recall/F1-score on the test set.
5.  **Model Pruning**: Use MMRazor to perform L1-norm channel pruning on the trained model to reduce its size.
6.  **Model Conversion**: Convert the pruned model into a TensorRT engine via MMDeploy for efficient inference on the Jetson Nano.

### Dataset Selection and Analysis

We selected the **"Strawberry Disease Classification"** dataset from Kaggle. This dataset contains over 9000 images covering 77 categories, including common ones like "Leaf Scorch" and "Healthy," as well as categories with very few samples like "Anthracnose" (34 images) and "Flower Mites" (29 images). **Severe class imbalance** is one of the main challenges of this project, for which we introduced strategies like label smoothing and MixUp/CutMix during training.

The dataset preparation script can be found in the code section below; it divides the original images into `train/val/test` sets according to a 7:2:1 ratio, preserving the class subdirectory structure.

### Vision Network Selection: ConvNeXt V2

After comprehensive evaluation, we chose **ConvNeXt V2** as the backbone network. It is an upgraded version of ConvNeXt, incorporating Transformer design ideas into a pure convolution architecture, and further enhancing performance through self-supervised learning (FCMAE) and Global Response Normalization (GRN). Compared to a Swin Transformer of similar size, ConvNeXt V2 offers faster inference speed and higher accuracy.

![Figure 2 ConvNeXt Performance and Architecture](img/Fig2.svg)

**Figure 2 ConvNeXt Performance and Model Architecture**

![Figure 3 ConvNeXt V1 vs V2](img/Fig3.svg)

**Figure 3 Model Architecture (ConvNeXt V1 vs. ConvNeXt V2)**

We selected the `convnext-v2-base` variant, loaded ImageNet-21k pre-trained weights, and adjusted its classification head for 77 classes.

## Model Training and Optimization Strategies

### Data Preprocessing and Augmentation

In the MMPretrain configuration file, we defined the following pipeline:

-   **Normalization**: Normalize images using ImageNet's mean/std (since we load ImageNet pre-trained weights).
-   **RandomResizedCrop**: Randomly crop and resize to 224×224.
-   **RandomFlip**: Random horizontal flip.
-   **MixUp & CutMix**: Combine both with alpha=0.2 to effectively mitigate overfitting and class imbalance.
-   **RandAugment**: Automatic augmentation strategy.
-   **RandomErasing**: Randomly erase image regions to improve robustness to occlusion.

This combination of augmentation strategies helps the model learn robust features even for classes with few samples.

### System Configuration and Hyperparameter Optimization

The configuration file `convnext-v2-base_32xb32_sd.py` (see below) includes the following key settings:

-   **Transfer Learning**: Freeze the first two stages of the backbone, training only the later parts and the classification head.
-   **Optimizer**: AdamW with an initial learning rate of 5e-3 (slightly higher than default to accelerate convergence).
-   **Learning Rate Schedule**: Linear warmup for the first 20 epochs, followed by cosine annealing to 1e-5.
-   **Loss Function**: Label smoothed cross-entropy loss (label_smooth_val=0.1).
-   **Training Epochs**: 100 epochs, with validation every 1 epoch.
-   **EMA**: Use Exponential Moving Average to stabilize the model.

Due to local GPU memory limitations, the batch size was adjusted from the default 64 to 32. To speed up data loading, `num_workers` was set to 8 (sufficient CPU cores available).

### Model Performance Comparison

We compared ConvNeXt V2, ConvNeXt, and Swin Transformer (all with ~88M parameters) on the test set, with results as follows:

**Table 1 Model Performance**

| Model             | Params(M) | Flops(G) | Acc(%)    | Precision(%) | Recall(%) | F1(%)     | Time(s/iter) |
| :---------------- | :-------- | :------- | :-------- | :------------ | :-------- | :-------- | :----------- |
| ConvNeXt V2       | 88.72     | 15.38    | **92.96** | **87.83**     | **85.40** | **84.98** | 0.9308       |
| ConvNeXt          | 88.59     | 15.36    | 92.24     | 87.19         | 84.61     | 84.39     | 0.8716       |
| Swin-Transformer  | 87.77     | 15.14    | 88.16     | 81.29         | 78.14     | 77.71     | 4.0897       |

It can be seen that ConvNeXt V2 leads in all metrics and has a much faster inference speed than Swin, confirming the correctness of the model selection. The training curves for accuracy, F1-score, and loss are shown below:

![Figure 4 Accuracy Change](img/Fig4.png)

**Figure 4 Accuracy Change Graph**

![Figure 5 F1 Score Change](img/Fig5.png)

**Figure 5 F1 Score Change Graph**

![Figure 6 Training Loss Change](img/Fig6.png)

**Figure 6 Training Loss Value Change Graph**

Example predictions from the final model:

![Figure 7 Prediction Results](img/Fig7.png)

**Figure 7 ConvNeXt V2 Prediction Result Graph**

## Model Compression and Performance Evaluation

To deploy the model on a Jetson Nano, compression and conversion are necessary. Here we use **L1-norm channel pruning** from MMRazor, followed by conversion to a TensorRT engine using MMDeploy.

### L1-Norm Pruning

L1-norm pruning is based on the heuristic that "the smaller the sum of absolute weight values, the less important the convolution kernel," and removes unimportant channels. We performed pruning at a 50% ratio on the trained model (i.e., removing 50% of the channels), followed by fine-tuning for 10 epochs. The pruning configuration is detailed in `prune_convnext-v2-base_sd.py` below.

The performance comparison before and after pruning is as follows:

**Table 2 Model Inference Performance Changes Before and After Pruning**

| Model               | Acc(%) | Precision(%) | Recall(%) | F1(%) | Time(s/iter) | Speedup |
| :------------------ | :----- | :----------- | :-------- | :---- | :----------- | :------ |
| ConvNeXt V2         | 92.96  | 87.83        | 85.40     | 84.98 | 0.9308       | 1.0x    |
| ConvNeXt V2 pruned  | 91.43  | 86.23        | 82.43     | 81.84 | **0.5739**   | **1.6x**|

Accuracy drops by only 1.53 percentage points, while inference speed increases by 60% – a worthwhile trade-off.

### Converting to TensorRT using MMDeploy

Convert the pruned PyTorch model to ONNX, and then further to a TensorRT engine (.engine). We tested the performance of different backends on the Jetson Nano:

**Table 3 Model Inference Performance Changes Before and After Conversion**

| Model                 | Acc(%) | Precision(%) | Recall(%) | F1(%) | Time(s/iter) | Speedup   |
| :-------------------- | :----- | :----------- | :-------- | :---- | :----------- | :-------- |
| ConvNeXt V2 (PyTorch) | 92.96  | 87.83        | 85.40     | 84.98 | 0.9308       | 1.0x      |
| ConvNeXt V2 pruned    | 91.43  | 86.23        | 82.43     | 81.84 | 0.5739       | 1.6x      |
| ONNX                  | 91.43  | 86.27        | 82.42     | 81.87 | **0.0698**   | **13.3x** |
| TensorRT engine       | 91.42  | 86.23        | 82.43     | 81.83 | **0.0249**   | **37.3x** |

The TensorRT engine achieves a 37.3x speedup compared to the original PyTorch model, with a latency as low as 9.33ms/frame and a throughput of 109 FPS, fully meeting real-time processing requirements.

**Table 4 Latency and Throughput of Different Backend Models**

| Model            | Avg Latency (ms/frame) | Throughput (FPS) |
| :--------------- | :--------------------- | :--------------- |
| ONNX             | 22.72                  | 44               |
| TensorRT engine  | **9.33**               | **109**          |

## Actual Deployment

### Hardware Selection

-   **Core Computing Platform**: NVIDIA Jetson Nano Developer Kit (Maxwell architecture GPU, 128 cores, 4GB RAM), low power consumption, suitable for edge AI.
-   **Mobility Mechanism**: Quadruped robot dog for easy movement in farmland.

### Software Environment

Install NVIDIA JetPack on the Jetson Nano, configure the Python environment, compile and install mmcv, mmengine, and mmdeploy, and install the TensorRT Python API. For specific steps, refer to the official OpenMMLab documentation.

### Challenges and Solutions

1.  **Thermal Management**: The Jetson Nano generates significant heat under full load, which can lead to throttling. We added a PWM-controlled fan for active cooling to ensure stable performance.
2.  **Insufficient Power Supply**: In high-power mode, simultaneously powering peripherals like cameras and fans might cause system reboots. A stable power supply of 5V/4A or higher is required.
3.  **Domain Shift**: Lighting and backgrounds in actual farmlands may differ from the training data, potentially degrading model performance. Solutions include periodically collecting new data for fine-tuning or using lightweight model ensemble strategies.

## Code Implementation

Below are the core scripts and configuration files used in this project for your reference.

### Data Preparation Script `data_preparation.sh`
```bash
#!/bin/bash
pip install kaggle
# Download dataset
kaggle datasets download -d nizier193/strawberry-disease-classification -p./data --unzip
python split_dataset.py
echo "Dataset preparation complete."
```

### Dataset Splitting Script `split_dataset.py`
```python
import os
import shutil
import random
from tqdm import tqdm
import argparse

def split_dataset(base_dir, source_folder='union_dataset', dest_folder='strawberry_dataset', split_ratio=(0.7, 0.2, 0.1)):
    source_path = os.path.join(base_dir, source_folder)
    dest_path = os.path.join(base_dir, dest_folder)
    if not os.path.isdir(source_path):
        print(f"Error: Source directory '{source_path}' does not exist.")
        return

    os.makedirs(dest_path, exist_ok=True)
    train_dir = os.path.join(dest_path, 'train')
    val_dir = os.path.join(dest_path, 'val')
    test_dir = os.path.join(dest_path, 'test')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    class_names = [d for d in os.listdir(source_path) if os.path.isdir(os.path.join(source_path, d))]
    print(f"Found {len(class_names)} classes in '{source_path}'.")

    for class_name in class_names:
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

    for class_name in tqdm(class_names, desc="Processing"):
        class_source_dir = os.path.join(source_path, class_name)
        images = [f for f in os.listdir(class_source_dir) if os.path.isfile(os.path.join(class_source_dir, f))]
        random.shuffle(images)
        total = len(images)
        train_end = int(total * split_ratio[0])
        val_end = train_end + int(total * split_ratio[1])
        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        for img in train_images:
            shutil.copy2(os.path.join(class_source_dir, img), os.path.join(train_dir, class_name, img))
        for img in val_images:
            shutil.copy2(os.path.join(class_source_dir, img), os.path.join(val_dir, class_name, img))
        for img in test_images:
            shutil.copy2(os.path.join(class_source_dir, img), os.path.join(test_dir, class_name, img))

    print("Dataset split complete!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='data')
    parser.add_argument('--source', type=str, default='union_dataset')
    parser.add_argument('--dest', type=str, default='strawberry_dataset')
    args = parser.parse_args()
    split_dataset(base_dir=args.base_dir, source_folder=args.source, dest_folder=args.dest)
```

### MMPretrain Model Configuration File `convnext-v2-base_32xb32_sd.py`
```python
_base_ = [
    '../_base_/models/convnext_v2/base.py',
    '../_base_/datasets/imagenet_bs64_swin_224.py',
    '../_base_/schedules/imagenet_bs1024_adamw_swin.py',
    '../_base_/default_runtime.py',
]

model = dict(
    data_preprocessor=dict(
        num_classes=77,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True,
    ),
    backbone=dict(
        frozen_stages=2,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='checkpoints/convnext_v2/convnext-v2-base_fcmae-in21k-pre_3rdparty_in1k_20230104-c48d16a5.pth',
            prefix='backbone',
        )),
    head=dict(
        num_classes=77,
        loss=dict(type='LabelSmoothLoss', label_smooth_val=0.1, num_classes=77),
    ),
    train_cfg=dict(augments=[
        dict(type='Mixup', alpha=0.2),
        dict(type='CutMix', alpha=0.2),
    ]),
)

data_root = 'data/strawberry_dataset'
train_dataloader = dict(
    num_workers=4,
    batch_size=32,
    dataset=dict(type='CustomDataset', data_root=data_root, data_prefix='train'))
val_dataloader = dict(
    num_workers=4,
    batch_size=32,
    dataset=dict(type='CustomDataset', data_root=data_root, data_prefix='val'))
test_dataloader = dict(
    batch_size=32,
    num_workers=4,
    dataset=dict(type='CustomDataset', data_root=data_root, data_prefix='test'))
val_evaluator = [
    dict(type='Accuracy', topk=(1, 5)),
    dict(type='SingleLabelMetric', average='macro', items=['precision', 'recall', 'f1-score'])
]
test_evaluator = val_evaluator

optim_wrapper = dict(optimizer=dict(lr=5e-3))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-3, by_epoch=True, end=20, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=1e-5, by_epoch=True, begin=20)
]
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
custom_hooks = [dict(type='EMAHook', momentum=1e-4, priority='ABOVE_NORMAL')]
```

### MMRazor Pruning Configuration File `prune_convnext-v2-base_sd.py`
```python
_base_ = 'path/to/mmpretrain/configs/convnext_v2/convnext-v2-base_32xb32_sd.py'
custom_imports = dict(imports=['mmpretrain.models'], allow_failed_imports=False)
load_from = 'path/to/mmpretrain/work_dirs/convnext-v2-base_32xb32_sd/best_accuracy_top1_epoch_63.pth'

algorithm = dict(
    type='ChannelPruning',
    pruner=dict(
        type='L1NormPruner',
        pruning_schedule=dict(
            type='LinearPruningSchedule',
            start_ratio=0.0,
            end_ratio=0.5,
            start_epoch=0,
            end_epoch=10
        )    
    ),
    target_pruning_ratio=0.5,
    finetuner=dict(
        type='DefaultFinetuner',
        epochs=10,
        optimizer=dict(type='AdamW', lr=1e-5, weight_decay=0.05),
        lr_scheduler=dict(type='CosineAnnealingLR', T_max=10, eta_min=0.0)
    ),
    pruning_begin_epoch=0,
    pruning_end_epoch=10,
    early_stopping=dict(patience=3, min_delta=0.001)
)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, save_best='auto'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='VisualizationHook', enable=False),
)
```

### Script for Converting to TensorRT Engine using MMDeploy
```bash
python3 tools/deploy.py \
    configs/mmpretrain/classification_tensorrt_dynamic-224x224-224x224.py \
    path/to/mmrazor/configs/prune_convnext-v2-base_sd.py \
    path/to/mmrazor/work_dirs/pruned_convnext-v2-base_sd/epoch_20.pth \
    path/to/mmpretrain/data/strawberry_dataset/val/aphid/aphid_13.jpg \
    --work-dir work_dir/tensorrt_dynamic \
    --device cuda:0
```

### Script for Testing with the TensorRT Engine
```bash
python3 tools/test.py \
    configs/mmpretrain/classification_tensorrt_dynamic-224x224-224x224.py \
    path/to/mmrazor/configs/prune_convnext-v2-base_sd.py \
    --model work_dir/tensorrt_dynamic/end2end.engine \
    --show-dir work_dir/tensorrt_dynamic/outpu \
    --device cuda:0 \
    --speed-test \
    --work-dir work_dir/tensorrt_dynamic \
    --log2file work_dir/tensorrt_dynamic/output/eval.log
```

## Summary and Outlook

This article detailed the complete process of building a strawberry disease recognition system based on OpenMMLab. Through ConvNeXt V2 and advanced training strategies, we achieved 92.96% accuracy on a 77-class dataset. Using L1-norm pruning, we increased model speed by 1.6x with minimal accuracy loss. Finally, through TensorRT conversion, we achieved real-time inference at 109 FPS on a Jetson Nano. The entire process fully demonstrates the power and convenience of the OpenMMLab toolchain.

Of course, many challenges remain for practical deployment, such as domain drift due to lighting changes, heat dissipation, and power supply for edge devices. In the future, introducing online learning or federated learning could allow the model to continuously evolve after deployment. I hope this blog post provides some reference for your similar projects, and you are welcome to discuss in the comments section.

## References

1.  MMPretrain Contributors. [MMPretrain: OpenMMLab's Pre-training Toolbox and Benchmark](https://github.com/open-mmlab/mmpretrain)
2.  MMRazor Contributors. [MMRazor: Model Compression Toolbox](https://github.com/open-mmlab/mmrazor)
3.  MMDeploy Contributors. [MMDeploy: OpenMMLab Model Deployment Framework](https://github.com/open-mmlab/mmdeploy)
4.  Strawberry Disease Classification Dataset. [Kaggle](https://www.kaggle.com/datasets/nizier193/strawberry-disease-classification)
5.  Woo S, Debnath S, Hu R, et al. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. arXiv 2023.
6.  Liu Z, Mao H, Wu C Y, et al. A ConvNet for the 2020s. arXiv 2022.
7.  Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. arXiv 2021.
8.  NVIDIA Jetson Nano. [Product Page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-nano/product-development/)

---

**Author: surpolo**  
**Date: July 2025**  
**Please indicate the source for reprinting.**
