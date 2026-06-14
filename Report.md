# Project 2 实验报告

姓名：文言  
学号：21307130037  
课程：神经网络与深度学习  
Github: https://github.com/yan-wen-richard/PJ2  
模型权重：https://modelscope.cn/models/mozhuwwww/PJ2/files

## 实验设计

### 1. Baseline 配置

Baseline 采用当前 `myCNNModel`，并尽量固定训练策略，使后续所有对比实验都在同一基础上进行控制变量分析。

| 项目 | 配置 |
| --- | --- |
| Model | `myCNNModel` |
| `cfg` | `[32, 64, 128, 256]` |
| Residual connection | `res=True` |
| Dropout | `dropout=0.8` |
| Activation | `ReLU()` 作为默认基线激活函数 |
| Optimizer | `SGD(lr=0.01, momentum=0.0, weight_decay=0.0)` |
| Scheduler | `MultiStepLR(milestones=[50, 70, 120, 200, 500, 1000, 2500, 3000], gamma=0.1)` |
| Loss | `nn.CrossEntropyLoss()` |
| Batch size | `128` |
| Num workers | `0` |
| Num epochs | `100` |
| Patience | `5` |
| Data augmentation | `RandomCrop`, `RandomHorizontalFlip`, `RandomErasing` |
| Normalization | 保留 `BatchNorm` 作为基线设置 |

说明：

- 这里将 `cfg=[32, 64, 128, 256]` 作为基线宽度配置，便于在 CPU 环境中控制训练时间。
- 所有后续对比实验默认保持除目标变量外的其他设置不变。

### 2. 对比实验设计

#### 2.1 Filters / Neurons 对比

该组实验用于分析卷积层通道数变化对模型容量、训练效率和分类性能的影响。这里的 `cfg` 对应每个卷积阶段的输出通道数，也即卷积 filters 的数量。


| 实验编号 | 配置 | 参数量 `model_parameters` | Best validation accuracy | Final test accuracy | 单 epoch 训练时间 | Best epoch | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Exp-N1 | `cfg=[32, 64, 128, 256]` |  1184426 | 0.8174 | 0.8154 | 28.68s |  39 |  |
| Exp-N2 | `cfg=[64, 128, 256, 512]` | 4709706 |  0.7932 | 0.7886 | 73.28s | 25  |  |
| Exp-N3 | `cfg=[128, 256, 512, 512]` |  9322122| 0.8202 | 0.8162 | 103.39s | 25 |  |

分析：随着 `cfg` 增大，模型参数量和单 epoch 训练时间都会增加，但最终测试性能并不总是随神经元个数增多而持续提升。

#### 2.2 Loss Functions 对比

该组实验用于比较标准交叉熵与带 `label smoothing` 的交叉熵在泛化能力上的差异。

- `CrossEntropyLoss` 采用 one-hot 硬标签；
- `LabelSmoothingCrossEntropy` 在目标分布中加入平滑项，可视为一种 loss-level regularization。


| 实验编号 | 配置 | Best validation accuracy | Final test accuracy | 单 epoch 训练时间 | Best epoch | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Exp-L1 | `nn.CrossEntropyLoss()` |  0.8174 | 0.8154 | 28.68s |  39 |  |
| Exp-L2 | `LabelSmoothingCrossEntropy(smoothing=0.1)` |0.77  | 0.7782 |  40.42| 32 |  |

在本对比实验中，引入 label smoothing 后测试性能反而下降，并且收敛提前出现，说明在当前设置下额外正则化并未带来更好的泛化表现。


#### 2.3 Activation 对比

该组实验用于比较不同激活函数对非线性表达能力、梯度传播稳定性和收敛速度的影响。

| 实验编号 | 变量 | 配置 |
| --- | --- | --- |
| Exp-A1 | ReLU | `nn.ReLU()` |
| Exp-A2 | LeakyReLU | `nn.LeakyReLU(negative_slope=0.01)` |
| Exp-A3 | ELU | `nn.ELU(alpha=1.0)` |

说明：

- `ReLU` 结构简单、计算高效，是标准基线；
- `LeakyReLU` 可缓解“dying ReLU”问题；
- `ELU` 通过负区间平滑响应改善激活分布，但计算成本略高。


| 实验编号 | 配置 | Best validation accuracy | Final test accuracy | 单 epoch 训练时间 | Best epoch | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Exp-A1 | `nn.ReLU()` |  0.8174 | 0.8154 | 28.68s |  39 |  |
| Exp-A2 | `nn.LeakyReLU(negative_slope=0.01)` | 0.7704 |  0.774 | 58.39 | 23 |  |
| Exp-A3 | `nn.ELU(alpha=1.0)` |  0.7542| 0.7442 | 62.74|20  |  |

可以看到，使用更复杂的激活函数后，单 epoch 训练速度会明显变慢。

#### 2.4 Optimizer 对比

该组实验用于比较不同优化器在 CIFAR-10 训练中的收敛速度和泛化性能。


| 实验编号 | 配置 | Best validation accuracy | Final test accuracy | 单 epoch 训练时间 | Best epoch | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Exp-O1 | `SGD(lr=0.01, momentum=0.0, weight_decay=0.0)` |  0.8174 | 0.8154 | 28.68s |  39 |  |
| Exp-O2 | `Adam(lr=lr, weight_decay=5e-3)` | 0.5178 | 0.5104 | 71.18 | 17 |  |
| Exp-O3 | `AdamW(lr=lr, weight_decay=5e-3)` | 0.8534 | 0.8444 | 40.95 |40  |  |
| Exp-O4 | `RMSprop(lr=lr, momentum=0.9, weight_decay=5e-4)` |  0.1564 | 0.158 |  12.04|11  |  |

可以看到，在CIFAR10比较简单的数据集上，最原始的，不含momentum和 weight decay的SGD算法也有不错表现；更先进的AdamW会有更佳表现。

### 3. 实验组织原则

为了保证实验结论具有可解释性，建议采用严格的控制变量方式：

1. 做 `Filters/Neurons` 对比时，仅改变 `cfg`，其余配置固定为 baseline。
2. 做 `Loss` 对比时，仅改变 loss function，保持模型宽度、优化器、激活函数不变。
3. 做 `Activation` 对比时，仅改变 activation，保持 loss、optimizer、`cfg` 不变。
4. 做 `Optimizer` 对比时，仅改变 optimizer，保持模型结构与 loss 不变。

### 4. 可视化讨论

#### 4.1 Visualization of Filters

本节对训练后的模型进行可视化分析。

`visual_insights.ipynb` 中的可视化函数如下：

| 函数 | 可视化目标 | 说明 |
| --- | --- | --- |
| `visualize_first_layer_filters(model, n_rows=4, n_cols=8, conv_layer=0)` | 第一层卷积核 filters | 展示指定 `convBlock` 中第一层 `Conv2d` 的卷积核权重。对于 Baseline，第一层卷积核形状为 `(32, 3, 3, 3)`，可直接按 RGB 小图展示 32 个 filters。 |
| `visualize_by_input_channel(model, conv_block_idx=0, conv_in_block=1, n_cols=8)` | 按输入通道拆分卷积核 | 对某个 `convBlock` 中的 `conv1` 或 `conv2`，固定一个输入通道，展示该输入通道对应的所有输出 filters 的二维权重分布。适合分析后续卷积层中每个 feature channel 的作用。 |
| `visualize_feature_maps_all_in_one(model, x, layer_indices=range(8), max_maps=16)` | 中间层 feature maps | 对给定输入图片 `x`，用 forward hook 抓取不同层的输出激活图，观察图像经过不同卷积块和池化层后的特征响应。 |
| `show_grad_cam_overlays(model, x, target_class=label, layer_names=layer_names, orig_img=orig_img)` | Grad-CAM 类别激活热力图 | 对指定类别做反向传播，根据梯度加权 feature maps，生成热力图并叠加到原图上，用于解释模型分类时关注的图像区域。 |

- 第一层卷积核可视化：展示模型最底层卷积核学到的局部模式。第一层输入仍然是 RGB 图像，因此每个 filter 可以被显示为一个很小的彩色图块。该图可以帮助判断模型是否学到了边缘、颜色组合、纹理等低级视觉特征。
  ![alt text](image-1.png)
  这是Baseline模型第 1 个 convBlock 里的第 1 个 Conv2d的32个卷积核。
  可以观测到每个卷积核学习到的色彩分布和侧重都有所不同，展示了对不同图像内容的关注度。
- `visualize_by_input_channel` 分析更深层的卷积核。深层卷积核的输入通道已经不再是 RGB，而是上一层产生的 feature channels，因此不能直接显示成普通彩色图像。该函数通过固定输入通道、展示所有输出 filters 在该通道上的权重片，帮助观察不同 feature channels 如何参与后续特征组合。
  ![alt text](image-2.png)
- `visualize_feature_maps_all_in_one` 展示给定输入图像在网络中传播时的实际激活结果。与 filter visualization 不同，它不是看参数本身，而是看某张图片经过模型后在各层产生了哪些响应。浅层 feature maps 通常更接近边缘、颜色和纹理，深层 feature maps 则更偏向抽象的局部语义结构。
  ![alt text](image-3.png)
- `show_grad_cam_overlays` 通过 Grad-CAM 生成目标类别对应的热力图，并叠加到原始图片上，从而观察模型在进行分类决策时主要关注图片中的哪些区域。如果模型分类合理，热力图通常应集中在目标物体附近，而不是背景区域。
  ![alt text](image-4.png)



#### 实验发现：验证集准确率通常会略高于测试集准确率。

主要原因有两个。第一，验证集虽然不直接参与参数更新，但其反馈会在一定程度上影响模型选择和训练过程。第二，早停机制通常会在验证集表现最好的那个 epoch 保存模型，因此最终报告的验证集指标往往优于测试集指标。

---

## 实验二：VGG-A with Batch Normalization

本实验对应项目要求中的 `2.2 VGG-A with and without BN` 和 `2.3 How does BN help optimization?`，目标是比较原始 `VGG_A` 与加入 Batch Normalization 的 `VGG_A_BatchNorm` 在训练表现、验证准确率和 loss landscape 上的差异。

### 2.2 VGG-A with and without BN

#### 实验设置

`VGG_A` 是原始 VGG-A 结构，基本卷积块为：

```text
Conv2d -> ReLU -> MaxPool
```

`VGG_A_BatchNorm` 在每个卷积层后、`ReLU` 前加入 `BatchNorm2d`，基本卷积块变为：

```text
Conv2d -> BatchNorm2d -> ReLU -> MaxPool
```

完整 VGG-A 在 CPU 上训练较慢，因此按照实验说明使用 partial dataset。训练集取 CIFAR-10 的 5000 张图片，验证集取 1000 张图片。

| 项目 | 配置 |
| --- | --- |
| Baseline model | `VGG_A` |
| BN model | `VGG_A_BatchNorm` |
| Dataset | CIFAR-10，本地路径 `Project-2/sec1_CIFAR10/data` |
| Train / validation items | 5000 / 1000 |
| Optimizer | `Adam` |
| Loss | `nn.CrossEntropyLoss()` |
| Batch size | 256 |
| Epochs | 100 |
| Learning rates | `[1e-3, 1e-4, 5e-4]` |
| Random seed | 2020 |
| Device | CPU |
| 输出目录 | `Project-2/sec2_VGG_BatchNorm/saved_models` |

#### 训练命令与产物

本节实验通过以下命令启动：

```bash
/Users/wy/Documents/神经网络与深度学习/.venv/bin/python Project-2/sec2_VGG_BatchNorm/vgg_train.py \
  --epochs 100 \
  --train-items 5000 \
  --val-items 1000 \
  --batch-size 256 \
  --learning-rates 1e-3,1e-4,5e-4 \
  --save-dir Project-2/sec2_VGG_BatchNorm/saved_models
```

每个模型和每个 learning rate 都有独立目录，例如：

```text
saved_models/VGG-A without BN/lr_1e-03/
saved_models/VGG-A with BN/lr_1e-03/
```

每个目录中保存 `best_model.pt`、`loss.npy`、`train_loss.npy`、`val_loss.npy`、`acc.npy`、`maxgraddist.npy`、`experiment_config.json` 和 `metrics_summary.json`。

#### 训练结果

| Model | Learning rate | Parameters | Best validation accuracy | Best epoch | Final validation accuracy | Final train loss | Final validation loss | Avg epoch time | Max grad diff / distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGG-A without BN | `1e-3` | 9,750,922 | 57.7% | 76 | 53.9% | 0.020746 | 3.360245 | 2.40s | 5.769581 |
| VGG-A without BN | `1e-4` | 9,750,922 | 57.8% | 47 | 57.1% | 0.000483 | 4.048061 | 2.18s | 9.527212 |
| VGG-A without BN | `5e-4` | 9,750,922 | 57.9% | 76 | 57.2% | 0.002434 | 3.511417 | 2.07s | 6.649615 |
| VGG-A with BN | `1e-3` | 9,756,426 | 65.0% | 76 | 62.7% | 0.017942 | 2.294106 | 2.39s | 13.949717 |
| VGG-A with BN | `1e-4` | 9,756,426 | 56.9% | 93 | 56.4% | 0.000007 | 2.349362 | 2.34s | 7.499474 |
| VGG-A with BN | `5e-4` | 9,756,426 | 64.7% | 83 | 64.6% | 0.000008 | 2.354259 | 2.38s | 11.901883 |

训练 loss 曲线如下：

![VGG-BN training loss](sec2_VGG_BatchNorm/saved_models/comparison/train_loss_curves.png)

验证准确率曲线如下：

![VGG-BN validation accuracy](sec2_VGG_BatchNorm/saved_models/comparison/val_accuracy_curves.png)

#### 结果分析

从验证准确率看，加入 BN 后在 `1e-3` 和 `5e-4` 两个 learning rates 下有明显提升。`lr=1e-3` 时，VGG-A 的 best validation accuracy 为 57.7%，VGG-A+BN 达到 65.0%；`lr=5e-4` 时，VGG-A 为 57.9%，VGG-A+BN 达到 64.7%。这说明 BN 对 VGG-A 的优化过程有帮助，使模型在相同训练集规模和 epoch 数下达到更好的验证表现。

从参数量看，BN 只让参数量从 9,750,922 增加到 9,756,426，额外增加 5,504 个参数。这个增量来自每个 BN 通道的可学习 `gamma` 和 `beta`，相对于整个模型很小。因此，性能提升主要不是来自模型容量显著增加，而是来自 BN 对中间激活分布和优化过程的改善。

进一步总结本节实验，可以得到以下结论：

1. 加入 BN 后网络结构多了 `BatchNorm2d` 层，但参数量只从 9,750,922 增加到 9,756,426，额外参数非常少。
2. 在 `1e-3` 和 `5e-4` 这两个 learning rates 下，VGG-A+BN 的验证准确率明显高于 VGG-A，说明 BN 在当前设置下提升了模型可优化性。
3. BN 模型在训练过程中通常能更快把训练 loss 降低到接近 0，同时验证准确率达到更高水平。
4. BN 模型的最佳 epoch 往往不比 baseline 更早，说明 BN 并不是简单地让模型“更快结束训练”，而是让模型在更长的训练过程中持续保持有效优化。

### 2.3 How does BN help optimization?

BN 的作用不只是作为一个普通网络层加入模型。它会对每个 mini-batch 中同一通道的激活进行标准化，再通过可学习参数 `gamma` 和 `beta` 做仿射变换。对于卷积网络，`BatchNorm2d(C)` 会在每个 channel 上统计 batch 维度和空间维度的均值与方差。

本实验中 `VGG_A_BatchNorm` 的基本实现为：

```python
nn.Conv2d(...),
nn.BatchNorm2d(out_channels),
nn.ReLU(True)
```

直观上，BN 使每层输入分布更加稳定，减少了深层网络训练过程中激活分布剧烈变化带来的优化困难。从实验结果看，BN 在合适 learning rate 下提升了验证准确率，并使训练 loss 更快下降。

为了进一步观察优化过程，本实验不仅记录了 step-level training loss，还从现有结果中额外生成了三个分析图：`loss std per epoch`、`validation accuracy band` 和 `max gradient difference over distance` 柱状图。这些图对应 notebook `plot_metrics.ipynb` 里已有的分析思路，但这里直接基于正式 100 epoch 实验保存的 `loss.npy`、`acc.npy` 和 `maxgraddist.npy` 重新生成。

#### Loss Stability

对于每个 epoch，本实验计算该 epoch 内所有 batch loss 的标准差，作为该 epoch 内部训练波动的度量。值越小，说明同一 epoch 内 loss 波动越小，优化更稳定。

![Loss Stability](sec2_VGG_BatchNorm/saved_models/comparison/loss_std_fill_between.png)

对应统计如下：

| Model | Mean of loss-std curve | Peak loss-std | Final mean loss-std |
| --- | --- | --- | --- |
| VGG-A without BN | 0.030392 | 0.103425 | 0.008513 |
| VGG-A with BN | 0.017256 | 0.494725 | 0.003531 |

可以看到，BN 的平均 loss-std 更低，最终 epoch 的平均波动也更低，说明在绝大多数训练阶段，BN 模型的 batch-level loss 更稳定。需要注意的是，BN 在训练最早期出现了一个很高的瞬时峰值，因此它的 peak loss-std 更大；但这更像是起始阶段的短暂调整，而不是整体训练更不稳定。

#### Validation Accuracy Band

为了观察不同 learning rates 对验证准确率的影响范围，将三个 learning rates 下的验证准确率按 epoch 取均值、最小值和最大值，得到 accuracy band。

![Validation Accuracy Band](sec2_VGG_BatchNorm/saved_models/comparison/val_accuracy_band.png)

对应统计如下：

| Model | Best peak accuracy | Peak of mean accuracy curve | Final mean accuracy |
| --- | --- | --- | --- |
| VGG-A without BN | 57.9% | 57.33% | 56.07% |
| VGG-A with BN | 65.0% | 61.90% | 61.23% |

这个图比单条 accuracy 曲线更能说明 BN 对 learning rate 选择的整体影响。VGG-A+BN 的平均 accuracy 曲线整体高于 VGG-A，并且在大多数 epoch 上都保持更高的 upper bound，说明在多个 learning rates 上 BN 都带来了比较一致的准确率收益。

#### Maximum Gradient Difference over Distance

我们还统计了 `max_grad_diff_over_distance`，即按 epoch 比较最后一层分类器梯度变化时，最大梯度差与 epoch 间隔的比值。该指标用于衡量梯度变化幅度。

![Max Gradient Difference](sec2_VGG_BatchNorm/saved_models/comparison/max_grad_diff_bar.png)

对应数值如下：

| Learning rate | VGG-A without BN | VGG-A with BN |
| --- | --- | --- |
| `1e-3` | 5.77 | 13.95 |
| `1e-4` | 9.53 | 7.50 |
| `5e-4` | 6.65 | 11.90 |

该指标显示，BN 明显改变了梯度动态：在 `1e-3` 和 `5e-4` 下，BN 的梯度差更大；而在 `1e-4` 下，BN 反而更小。这说明 BN 对优化的影响不是单方向的“让所有梯度都更小”，而是重塑了优化轨迹。结合验证准确率可以看到，在 `1e-3` 和 `5e-4` 下，虽然 BN 的梯度变化更大，但模型验证表现也更好，说明这种变化更可能是有效的参数更新，而不是单纯的优化震荡。

### 2.3.1 Loss Landscape

根据实验说明，loss landscape 采用一个简化实现：对同一模型使用多个 learning rates 进行训练，保存每个 training step 的 loss，然后在同一个 step 上取不同 learning rates 的最大 loss 和最小 loss，分别形成 `max_curve` 和 `min_curve`。最后使用 `matplotlib.pyplot.fill_between` 填充两条曲线之间的区域。

具体计算方式为：

```text
min_curve[t] = min(loss_lr[t])
max_curve[t] = max(loss_lr[t])
```

其中 `t` 表示 training step，`loss_lr[t]` 表示某个 learning rate 在第 `t` 步的训练 loss。本实验每个 learning rate 保存了：

```text
100 epochs x 20 batches = 2000 training steps
```

Loss landscape 图通过以下命令从已保存的 `loss.npy` 生成：

```bash
/Users/wy/Documents/神经网络与深度学习/.venv/bin/python Project-2/sec2_VGG_BatchNorm/VGG_Loss_Landscape.py \
  --from-saved-losses \
  --saved-models-dir Project-2/sec2_VGG_BatchNorm/saved_models \
  --learning-rates 1e-3 1e-4 5e-4
```

生成的图像如下：

![VGG-BN loss landscape](sec2_VGG_BatchNorm/saved_models/comparison/loss_landscape.png)

对应统计结果如下：

| Model | Step count | Mean band width | Max band width | Final band width | Final mean loss |
| --- | --- | --- | --- | --- | --- |
| VGG-A without BN | 2000 | 0.279238 | 1.171097 | 0.002740 | 0.001701 |
| VGG-A with BN | 2000 | 0.132137 | 1.578866 | 0.005513 | 0.001846 |

从图中可以看到，VGG-A+BN 的 mean loss 在早期下降更快，说明 BN 使模型在训练初期更容易优化。BN 的平均 loss band width 为 0.132137，小于不加 BN 的 0.279238，说明在本实验所选的三个 learning rates 下，BN 的整体训练 loss 对 learning rate 的平均敏感性更低。

综合以上结果，BN 在当前 partial CIFAR-10 设置下提升了 VGG-A 的验证准确率，改善了 early-stage loss 下降速度，并在平均意义上降低了同一 epoch 内 batch loss 的波动。与此同时，BN 也重塑了不同 learning rates 下的梯度变化模式，说明它对优化的帮助不仅体现在“收敛更快”，还体现在“优化轨迹发生了更有利的重参数化变化”。
