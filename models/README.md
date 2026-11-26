# 两个可继续训练的起点

| | VelStand s54 | SitStand s111 |
| --- | --- | --- |
| 用途 | 站稳、行走、转向 | 坐下、站起 |
| 冻结训练点 | yaw_turn_only，seed 54，iteration 400 | edge40_bc，seed 111，iteration 399 |
| 观测 → 输出 | actor 61 → 14；critic 76 → 1 | actor 61 → 14；critic 74 → 1 |
| 候选包名 | duck-base-s54-training.zip | duck-base-s111-training.zip |
| 实机经验 | 已用于开发鸭走路和转向 | 开发鸭完成坐站，之后可继续走 |
| 已知边界 | 压力测试仍有走速不足、IMU 偏置下倾斜；动作可靠性依场景而异 | 长时与坐姿互动仍有失败，复用改装机时须重新核验 |

### 里面有什么？

两个本地候选包均含原始 `final.pt`、板上所用 `policy.onnx`、环境与算法配置、SHA-256 和 CPU 验证脚本。PT 含 actor、critic、归一化和优化器，s111 另含坐姿行为克隆优化器状态。两份训练均有上游权重或教师来源。当前先公开结构与校验入口，候选包在发布条款确认后提供下载。完整摘要见 [catalog.json](catalog.json)。

### 有包后在 CPU 上先验一次

Python 3.12，安装 `torch`、`onnxruntime`、`numpy`。解压后进入对应子目录。代码先校验已知哈希，再以 `weights_only=True` 加载。在训练观测均值附近生成 32 组输入，逐项比较 actor 与部署 ONNX 的输出，反向检查 actor 和 critic 的梯度。此过程不保存新权重。

```sh
python checkpoint.py s54 final.pt policy.onnx
# 在 s111 包目录中运行
python checkpoint.py s111 final.pt policy.onnx
```

本次 CPU 对照中，s54 最大绝对误差为 4.77 × 10⁻⁷，s111 为 7.15 × 10⁻⁷；两份网络的梯度均有限且非零。

### 接到已有 HD1910 训练环境

训练基线使用 Python 3.12、mjlab 1.3、50 Hz 控制和 14 个策略关节。冻结实验从 Microduck 训练源码提交 `3750776761ecfaa5671b36972087cafba45b8527` 派生，并使用飞特执行器和任务修改。压缩包里的 YAML 是实验配置记录；其中的 `${DUCK_ASSETS}` 是可移植占位符，须替换成自己的实际文件。原实验还依赖教师或锚点权重、自定义奖励与训练代码。

已有匹配任务的研究者可以新建 runner，再用 [checkpoint.py](checkpoint.py) 中的 `warm_start(runner, name, path)` 严格加载 actor 和 critic，保留归一化，从新的优化器状态开始。先核对关节顺序、动作倍率、观测排列与执行器延迟。s54 和 s111 的 critic 不同，嘴部舵机独立于 14 维策略动作。先跑一个小规模仿真 smoke，比对改前改后，再决定是否扩训练。本次验证只覆盖 CPU 加载、梯度和导出一致性；全新机器从仓库启动 PPO 的复现仍待完成。

[模型打包与切换工具](profiles/) · [来源范围](../THIRD_PARTY.md)

维护者可用 `pack.py MODEL CANDIDATE_DIR CONFIG_DIR OUTPUT.zip` 从冻结输入重建候选包。脚本核对 checkpoint、ONNX 和原始两份 YAML 的摘要，运行 CPU 对照，转换本机训练路径，并写入逐文件校验清单。它只创建新的 ZIP。
