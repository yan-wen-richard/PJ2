# VGG-BatchNorm 实验说明

本目录用于完成 Project-2 第二部分的 VGG-A / VGG-A with BatchNorm 对比实验。当前实验使用 `Project-2/sec1_CIFAR10/data` 中已经下载好的 CIFAR-10 数据，训练产物保存在 `Project-2/sec2_VGG_BatchNorm/saved_models`。

## 1. 训练启动命令

下面这条命令会依次训练 `VGG-A without BN` 和 `VGG-A with BN`，并对每个模型分别跑 `1e-3, 1e-4, 5e-4` 三个 learning rates；每个模型、每个 learning rate 的结果会自动保存到对应子目录。

```bash
/Users/wy/Documents/神经网络与深度学习/.venv/bin/python Project-2/sec2_VGG_BatchNorm/vgg_train.py \
  --epochs 100 \
  --train-items 5000 \
  --val-items 1000 \
  --batch-size 256 \
  --learning-rates 1e-3,1e-4,5e-4 \
  --save-dir Project-2/sec2_VGG_BatchNorm/saved_models
```

对应输出目录：

```text
Project-2/sec2_VGG_BatchNorm/saved_models/VGG-A without BN/
Project-2/sec2_VGG_BatchNorm/saved_models/VGG-A with BN/
```

每个模型目录下按 learning rate 继续分目录，例如：

```text
saved_models/VGG-A without BN/lr_1e-03/
saved_models/VGG-A without BN/lr_1e-04/
saved_models/VGG-A without BN/lr_5e-04/
saved_models/VGG-A with BN/lr_1e-03/
saved_models/VGG-A with BN/lr_1e-04/
saved_models/VGG-A with BN/lr_5e-04/
```

每个 `lr_xxx` 子目录包含：

- `best_model.pt`
- `loss.npy`
- `train_loss.npy`
- `val_loss.npy`
- `acc.npy`
- `maxgraddist.npy`
- `experiment_config.json`
- `metrics_summary.json`

## 2. Loss Landscape 生图命令

训练完成后，可以直接读取已经保存的 `loss.npy`，使用 `VGG_Loss_Landscape.py` 生成 PDF 要求的 loss landscape / loss envelope 图，不需要重新训练模型。

```bash
/Users/wy/Documents/神经网络与深度学习/.venv/bin/python Project-2/sec2_VGG_BatchNorm/VGG_Loss_Landscape.py \
  --from-saved-losses \
  --saved-models-dir Project-2/sec2_VGG_BatchNorm/saved_models \
  --learning-rates 1e-3 1e-4 5e-4
```

该命令会读取：

```text
saved_models/VGG-A without BN/lr_*/loss.npy
saved_models/VGG-A with BN/lr_*/loss.npy
```

然后对同一个 training step 上不同 learning rate 的 loss 取：

```text
min_curve[t] = min(loss_lr[t])
max_curve[t] = max(loss_lr[t])
```

最后使用 `matplotlib.pyplot.fill_between` 填充 `min_curve` 和 `max_curve` 之间的区域。

生成的图像位置：

```text
Project-2/sec2_VGG_BatchNorm/saved_models/comparison/loss_landscape.png
```

对应的统计 summary：

```text
Project-2/sec2_VGG_BatchNorm/saved_models/comparison/loss_landscape_summary.json
```

## 3. 当前 Loss Landscape 图

当前生成的 loss landscape 图使用的 learning rates 是：

```text
1e-3, 1e-4, 5e-4
```

每条 loss 曲线包含：

```text
100 epochs x 20 batches = 2000 training steps
```

图中：

- 红色曲线和红色阴影表示 `VGG-A without BN`
- 蓝色曲线和蓝色阴影表示 `VGG-A with BN`
- 实线表示不同 learning rates 下的 mean loss
- 阴影区域表示不同 learning rates 下的 loss band，也就是 `min_curve` 到 `max_curve`


