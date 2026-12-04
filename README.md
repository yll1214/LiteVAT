# LiteVAT

**Reliability-Guided Inference and Latency-Aware Control for Language-Guided Aerial Tracking**

[Project page](https://yll1214.github.io/LiteVAT/) · [Paper (PDF)](docs/assets/LiteVAT.pdf) · [Code](https://github.com/yll1214/LiteVAT)

LiteVAT is a language-guided object tracking framework for monocular RGB vision on unmanned aerial vehicles. The method adjusts the amount of feed-forward network (FFN) computation at runtime according to the tracking confidence and the margin between the target and its strongest competitor, estimates the target bearing and scale from historical observations and their capture timestamps, and keeps updating motion commands through asynchronous perception and control.

![Figure 2: Overview of LiteVAT](assets/litevat-figure-2.png)

*Figure 2. Overview of LiteVAT, covering reliability-guided FFN inference, latency-aware state prediction, and asynchronous perception and control.*

This directory contains the offline evaluation code of LiteTrack together with the target state estimation and control implementation of LiteVAT. The paper covers public benchmarks, simulation, and real-world flights. The reproduction steps below apply to the offline tracking part of this directory.

## Installation

Create and activate a Conda environment at the repository root. Offline evaluation requires a CUDA-enabled PyTorch environment.

```bash
conda create -n LiteTrack python=3.9
conda activate LiteTrack
pip install -r requirements.txt
```

## Data and Checkpoints

Place the datasets under `data/` following the structure below, and update the paths in [`lib/test/evaluation/local.py`](lib/test/evaluation/local.py) to match your local layout. The evaluation path for TNL2K should point to `tnl2k/test/`. MGIT can be placed in `data/mgit/`, with `data/` and `attribute/` at its root.

```
${LiteTrack_ROOT}
 -- data
     -- lasot
         |-- airplane
         |-- basketball
         |-- bear
         ...
     -- lasotext
         |-- atv
         |-- badminton
         |-- cosplay
         ...
     -- got10k
         |-- test
         |-- train
         |-- val
     -- coco
         |-- annotations
         |-- train2017
     -- trackingnet
         |-- TRAIN_0
         |-- TRAIN_1
         ...
         |-- TRAIN_11
         |-- TEST
     -- otb99
         |-- OTB_query_test
         |-- OTB_query_train
         |-- OTB_videos
     -- refcocog
         |-- refcocog
         |-- split # download this folder from VLTVG (https://github.com/yangli18/VLTVG/blob/master/docs/get_started.md)
         |-- train2014 # coco 2014
         |-- val2014 # coco 2014
     -- tnl2k
         |-- test
         |-- train
```

Put the MAE pretrained weights and the BERT vocabulary under the `pretrain/` path specified by the experiment YAML. By default the LiteTrack checkpoint is read from `结果/result-1B/LiteTrack_ep0300.pth.tar`; it can also be placed at the repository root. [MAE](https://github.com/facebookresearch/mae) · [BERT](https://drive.google.com/drive/folders/1UZTrGcL3YlxvNpHi0wKsO_sKsTYuYnFo?usp=sharing)

## Offline Evaluation

| Initialization | Configuration |
| --- | --- |
| Natural language only | `baseline_base_nl_margin` |
| Initial box and natural language | `baseline_base_margin` |

## NL Mode

### OTB99

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_nl_margin \
  --dataset_name otb99 --runid 1 --exp_id nl_margin_otb99 \
  --debug 0 --threads 0 --num_gpus 1
```

### LaSOT

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_nl_margin \
  --dataset_name lasot --runid 1 --exp_id nl_margin_lasot \
  --debug 0 --threads 0 --num_gpus 1
```

### TNL2K

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_nl_margin \
  --dataset_name tnl2k --runid 1 --exp_id nl_margin_tnl2k \
  --debug 0 --threads 0 --num_gpus 1
```

### MGIT

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_nl_margin \
  --dataset_name mgit --runid 1 --exp_id nl_margin_mgit \
  --debug 0 --threads 0 --num_gpus 1
```

## NL+BBOX Mode

### OTB99

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_margin \
  --dataset_name otb99 --runid 1 --exp_id nlbbox_margin_otb99 \
  --debug 0 --threads 0 --num_gpus 1
```

### LaSOT

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_margin \
  --dataset_name lasot --runid 1 --exp_id nlbbox_margin_lasot \
  --debug 0 --threads 0 --num_gpus 1
```

### TNL2K

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_margin \
  --dataset_name tnl2k --runid 1 --exp_id nlbbox_margin_tnl2k \
  --debug 0 --threads 0 --num_gpus 1
```

### MGIT

```bash
CUDA_VISIBLE_DEVICES=0 python tracking/test.py \
  --tracker_name LiteTrack --tracker_param baseline_base_margin \
  --dataset_name mgit --runid 1 --exp_id nlbbox_margin_mgit \
  --debug 0 --threads 0 --num_gpus 1
```

## Simulation and Real-World Code

`navigation` implements target bearing and scale estimation, observation reliability constraints, latency compensation, and asynchronous control. The current entry point [`navigation/runner.py`](navigation/runner.py) additionally depends on ROS 2 and PX4 messages.

## Contact

For research or code questions, please contact Lingling Yang (yanglingling1214@163.com).

## Acknowledgements

We thank the JointNLT and UVLTrack teams for their open-source implementations. The code refers to the ViT implementation in timm and the BERT implementation in pytorch_pretrained_bert. [timm](https://github.com/huggingface/pytorch-image-models) · [pytorch_pretrained_bert](https://github.com/Meelfy/pytorch_pretrained_BERT)
