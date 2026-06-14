# sec1_CIFAR10 实验说明

## 1. Baseline 配置

当前基线方法配置如下：

- Model: `myCNNModel`
- `cfg=[32, 64, 128, 256]`
- `res=True`
- `dropout=0.8`
- activation: `ReLU`
- optimizer: `SGD(lr=0.01, momentum=0.0, weight_decay=0.0)`
- scheduler: `MultiStepLR(milestones=[50,70,120,200,500,1000,2500,3000], gamma=0.1)`
- loss: `CrossEntropyLoss`
- `batch_size=128`
- `num_workers=0`
- `num_epochs=100`
- `patience=5`
- data augmentation: `RandomCrop`, `RandomHorizontalFlip`, `RandomErasing`
- normalization: `BatchNorm`

## 2. 运行方式

先激活环境：

```bash
source /Users/wy/Documents/神经网络与深度学习/.venv/bin/activate
```

脚本使用环境变量透传实验配置。实验目录会保存到：

```bash
Project-2/sec1_CIFAR10/saved_models/<NNDL_EXPERIMENT_ID>/
```


## 3. 支持的环境变量

### 通用训练参数

- `NNDL_EXPERIMENT_ID`
- `NNDL_BATCH_SIZE`
- `NNDL_NUM_EPOCHS`
- `NNDL_NUM_WORKERS`
- `NNDL_PATIENCE`
- `NNDL_LR`

### 模型参数

- `NNDL_CFG`
  例：`32,64,128,256`
- `NNDL_RES`
  例：`true`
- `NNDL_DROPOUT`
  例：`0.8`
- `NNDL_ACTIVATION`
  可选值：
  - `relu`
  - `leaky_relu`
  - `elu`

### Loss 参数

- `NNDL_LOSS`
  可选值：
  - `cross_entropy`
  - `label_smoothing`
- `NNDL_LABEL_SMOOTHING`
  例：`0.1`

### Optimizer 参数

- `NNDL_OPTIMIZER`
  可选值：
  - `sgd`
  - `adam`
  - `adamw`
  - `rmsprop`
- `NNDL_WEIGHT_DECAY`
- `NNDL_MOMENTUM`

### Scheduler 参数

- `NNDL_SCHEDULER`
  当前支持：
  - `multistep`
- `NNDL_SCHEDULER_MILESTONES`
  例：`50,70,120,200,500,1000,2500,3000`
- `NNDL_SCHEDULER_GAMMA`

## 4. Baseline 启动命令

```bash
NNDL_EXPERIMENT_ID=Baseline \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

## 5. 实验命令

以下命令与实验报告中的实验编号对齐。

### 5.1 Filters / Neurons 对比

#### Exp-N1

就是Baseline

#### Exp-N2

```bash
NNDL_EXPERIMENT_ID=Exp-N2 \
NNDL_CFG=64,128,256,512 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

#### Exp-N3

```bash
NNDL_EXPERIMENT_ID=Exp-N3 \
NNDL_CFG=128,256,512,512 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

### 5.2 Loss 对比

#### Exp-L1

与baseline一致
```

#### Exp-L2

```bash
NNDL_EXPERIMENT_ID=Exp-L2 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=label_smoothing \
NNDL_LABEL_SMOOTHING=0.1 \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

### 5.3 Activation 对比

#### Exp-A1

与baseline一样

#### Exp-A2

```bash
NNDL_EXPERIMENT_ID=Exp-A2 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=leaky_relu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

#### Exp-A3

```bash
NNDL_EXPERIMENT_ID=Exp-A3 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=elu \
NNDL_OPTIMIZER=sgd \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.0 \
NNDL_WEIGHT_DECAY=0.0 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

### 5.4 Optimizer 对比

#### Exp-O1

与baseline一致


#### Exp-O2

```bash
NNDL_EXPERIMENT_ID=Exp-O2 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=adam \
NNDL_LR=0.01 \
NNDL_WEIGHT_DECAY=5e-3 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

#### Exp-O3

```bash
NNDL_EXPERIMENT_ID=Exp-O3 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=adamw \
NNDL_LR=0.01 \
NNDL_WEIGHT_DECAY=5e-3 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

#### Exp-O4

```bash
NNDL_EXPERIMENT_ID=Exp-O4 \
NNDL_CFG=32,64,128,256 \
NNDL_RES=true \
NNDL_DROPOUT=0.8 \
NNDL_ACTIVATION=relu \
NNDL_OPTIMIZER=rmsprop \
NNDL_LR=0.01 \
NNDL_MOMENTUM=0.9 \
NNDL_WEIGHT_DECAY=5e-4 \
NNDL_SCHEDULER=multistep \
NNDL_SCHEDULER_MILESTONES=50,70,120,200,500,1000,2500,3000 \
NNDL_SCHEDULER_GAMMA=0.1 \
NNDL_LOSS=cross_entropy \
NNDL_BATCH_SIZE=128 \
NNDL_NUM_WORKERS=0 \
NNDL_NUM_EPOCHS=100 \
NNDL_PATIENCE=5 \
python Project-2/sec1_CIFAR10/demo_cnn.py
```

## 6. 当前每次实验输出

每次实验会保存到 `saved_models/<experiment_id>/`，包含：

- `best_model.pt`
- `history.pt`
- `loss_curve.png`
- `acc_curve.png`
- `experiment_config.json`
