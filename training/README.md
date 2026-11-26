# 给自己的 Microduck 训练动作

先选起点。**现在就想动手**，可以下载 Pollen 的训练包，在上游仿真里建立基线。**想直接接着 DuckUp 的飞特版练**，需要 s54 或 s111 的候选包和匹配的 HD1910 环境；这两份权重尚未开放下载。

## 从公开的 Pollen 模型起步

1. 在装有 NVIDIA GPU 的 Linux 主机上按 `microduck_rl` 的说明准备训练环境。打开对应 bundle 的 `README.md` 和 `bundle.json`，里面列出了任务、源码提交、原始训练命令、权重和教师依赖。[训练工程](https://github.com/pollen-robotics/microduck_rl) · [训练包使用说明](https://github.com/pollen-robotics/microduck_rl/blob/develop/docs/training_checkpoints.md)
2. 按选定 bundle 的 `code.commit` 检出源码，并应用该包的 `uncommitted.diff`。VelStand 的原始提交为 `3750776761ecfaa5671b36972087cafba45b8527`；SitStand 的为 `77ffadf439d6c91128fb6da2be7da6a3a46e326e`。复现官方 VelStand 的行为克隆项时，还需准备其 bundle 声明的 StandUp 教师和 Velocity2 锚点。
3. 用原 checkpoint 在原任务内先回放站立、移动或坐站，保留对照。然后用该 bundle 给出的同任务 resume 入口跑一次小规模更新。下面是支持 `--init-checkpoint` 的上游训练入口示例，两个任务选其一。第一次先核对加载的迭代、实际环境数和输出目录。

```sh
# 行走和转向
uv run train Mjlab-VelStand-Rough-Backlash-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velstand/0045i2si_2749 \
  --env.scene.num-envs 64 --agent.max-iterations 5

# 坐下和起身
uv run train Mjlab-SitStand-Flat-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/microduck_sitstand/vfhxgrum_2250 \
  --env.scene.num-envs 64 --agent.max-iterations 5
```

这一步检查权重、任务、采样和更新能否接通。要复现 DuckUp 的飞特适配，还要对齐执行器及训练改动：我们用 HD1910 M6 参数、输出侧编码器、齿隙和执行器延迟，并分别调整了转向奖励与坐姿示范。官方配置针对其原机器人。两条命令本次仅与上游 bundle 说明核对，尚未在干净机器上做端到端复现。

## 从 DuckUp 候选包起步

**1. 选包。** `s54` 是步态，`s111` 是坐站。解压后应有 `final.pt`、`policy.onnx`、`env.yaml`、`agent.yaml`、`checkpoint.py` 和 `catalog.json`。PT 保存训练网络和归一化，ONNX 供部署推理。不要把一个任务的 critic 加载到另一个任务。

**2. 在 CPU 上验证。** 使用 Python 3.12，安装 `torch`、`numpy`、`onnxruntime`。进入解压后包含上述文件的目录运行：

```sh
python checkpoint.py s54 final.pt policy.onnx
# 坐站包使用 python checkpoint.py s111 final.pt policy.onnx
```

脚本校验两份权重的 SHA-256，用 32 组输入比对 PT 与 ONNX 并检查梯度。历史 CPU 结果中，s54 最大绝对误差为 4.77×10⁻⁷，s111 为 7.15×10⁻⁷。

**3. 加载到训练 runner。** 先准备已有的 HD1910 匹配任务，核对 14 个主动关节的顺序、动作缩放、上一动作、编码器、控制频率（50 Hz）和 61 维 actor 观测。s54 的 critic 是 76 维，s111 是 74 维。按 `env.yaml` 和 `agent.yaml` 配置环境，将资产占位路径替换为实际文件。复刻原辅助损失还需要匹配的奖励代码、教师和锚点。候选包不含完整任务环境。

在项目已经创建好 `runner` 的位置加入以下两行。导入路径指向候选包内的 `checkpoint.py`，或本仓的 `models/` 目录：

```python
from checkpoint import warm_start
warm_start(runner, "s54", "/path/to/s54/final.pt")
```

加载器严格恢复 actor、critic 及归一化参数，并用新优化器开始更新。它只识别模型卡列出的两份 DuckUp 哈希。[加载器实现](../models/checkpoint.py) · [预期哈希与接口](../models/catalog.json)

**4. 看是否值得长训。** 例如要改 s54 的侧移，冻结原 checkpoint，在相同初态分别给新旧策略左右侧移指令。记录实际横向速度、偏航和跌倒，同时复测前进与停车。改 s111 则从站姿和坐姿各开始一次，检查真实坐下、起身和末段站稳。小规模更新先验证训练管线，再用未参与选择的种子比较行为；把候选另存，保留原权重。

[模型来源和仿真表现](../README.md) · [模型卡](../models/README.md)
