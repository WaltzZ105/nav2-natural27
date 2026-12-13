# NAV2 Natural27

在 R2R 和 RxR 的 30,752 个英文训练 episode 上，以 Qwen3.5-4B 学习 27 个离散落点的热度及每个落点的四步动作。数据沿官方专家实走轨迹，每四个动作采一帧，共 648,572 帧。[固定数据版本](https://huggingface.co/datasets/WaltzZ105/nav2-expert-chunk4-20261211/tree/9c80e5b25ff947c2c5d045b9e9c85a4468c07a37) · [上一版训练代码](https://github.com/WaltzZ105/nav2-expert-chunk4/tree/9f3a0129617f8a9ba99b4b84e748fd42e7de79a2)

## 准备数据

在 Hugging Face 数据集页接受使用条款，登录 HF CLI。将标签包和共享 RGB 包解压到同一目录。已有校验过的 RGB 解包目录可以直接复用。

```bash
export NAV2_DATA="$PWD/downloads"
hf download WaltzZ105/nav2-expert-chunk4-20261211 \
  nav2-expert-chunk4.tar nav2-natural27.tar.gz validate27.py SHA256SUMS SHA256SUMS.natural27 \
  --repo-type dataset --revision 9c80e5b25ff947c2c5d045b9e9c85a4468c07a37 --local-dir "$NAV2_DATA"
(cd "$NAV2_DATA" && sha256sum -c SHA256SUMS && sha256sum -c SHA256SUMS.natural27 && \
  tar -xf nav2-expert-chunk4.tar && tar -xzf nav2-natural27.tar.gz)
```

## 双卡训练

需要 Linux、两张 CUDA GPU 和本地 Qwen3.5-4B 权重。按驱动安装 PyTorch（历史 H100 环境使用 2.6.0+cu124）和匹配的 torchvision。在仓库根目录执行下列命令。

```bash
python -m pip install -r training/requirements.txt
export NAV2_MODEL=/path/to/Qwen3.5-4B
export NAV2_RUN="$PWD/runs/natural27"
bash training/train.sh
```

启动时按固定发布清单校验训练标签及 12,134 个 RGB 分片，然后直接按偏移读取 JPEG。首次训练请使用新的运行目录。中断恢复使用同一目录、同一数据和模型。显存不足时启动器降低微批，保留原有效 batch 和更新顺序。

| 训练项 | 设置 |
|---|---|
| 输入 | 前视 RGB、英文指令、最多 16 个历史专家动作 |
| 模型 | Qwen3.5-4B，无 memory；语言层 40 处 LoRA，rank 8、alpha 16 |
| 更新 | 一个 epoch，双卡 DDP，988 次参数更新 |
| 四个长度段的全局 batch | 1024 / 512 / 512 / 256，尾批按实际帧数 |
| 优化器 | AdamW，峰值学习率 6e-5，30 步预热后余弦衰减，权重衰减 0.01，梯度裁剪 1 |
| 热图 | 每帧输出 27 个 logits，全部落点参与 BCE，正项权重 10；按 27 个点取平均 |
| 动作 | 每点输出四步，每步预测 F、L、R、S；有效动作参与交叉熵，首个 STOP 后的填充以及无标签位置记为 -100 |

点的顺序以发布包的 `grid.npy` 和 `points27.json` 为准。一个动作序列对应一个理论落点，同一落点可以有多种走法。训练读取发布版已经筛选的稀疏动作标签。共有 1,945,333 条带监督的动作串，其中 174,171 条含 STOP。133 帧只有热图监督，仍参与训练。

第 1 步、每 20 步及最后一步保存本地恢复检查点；第 1 步、每 200 步及最后一步另写发布检查点。训练日志在 `$NAV2_RUN/logs`，完成凭据为 `$NAV2_RUN/published/COMPLETE.json`。发布训练检查点与运行 Habitat 闭环评测是两个操作，此入口仅执行训练。

代码与数据使用条件见 [NOTICE.md](NOTICE.md)。
