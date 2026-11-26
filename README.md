# DuckUp · Microduck 动作模型与训练

想让鸭子走得更直，从 **VelStand s54** 开始；想改善坐下和起身，从 **SitStand s111** 开始。这是我们在飞特 HD1910 上适配、在开发鸭上用过、并已整理成可续训包的两套策略。仓库提供来源、模型校验工具和训练步骤。两份 DuckUp 权重待分发许可确认，现阶段可以从下文链接的 Pollen 训练包起步。

| VelStand s54 · 向前走 | SitStand s111 · 坐姿起身 |
| --- | --- |
| ![s54 在 HD1910 仿真中向前迈步](docs/media/s54-forward.gif) | ![s111 在执行器延迟 40 毫秒的仿真中从坐姿起身](docs/media/s111-rise.gif) |

*两段均截自冻结候选的 MuJoCo 评测录像。左侧相机跟随鸭子，速度以仿真轨迹计；右侧是单个环境的一次起身。* [素材来源](THIRD_PARTY.md)

## 这两套模型从哪里来？

| | VelStand s54 | SitStand s111 |
| --- | --- | --- |
| 上游起点 | Pollen VelStand，运行 `0045i2si` 的第 2749 轮 | Pollen SitStand，运行 `vfhxgrum` 的第 2250 轮 |
| 我们怎样训练 | 将官方策略迁移到 HD1910 执行器仿真，均衡前后、侧移、转向命令。由中间模型 `balanced_axes-s46` 继续 PPO 微调：平移和原地转向由奖励学习，保留倒地恢复教师和站立约束。最后一轮对照仅在纯转向命令下增加平滑角速度跟踪奖励。 | 先从官方权重做 PPO 微调，坐下时用冻结的官方策略示范动作，保留了 `neutral_bc-s102`。再从 s102 在固定 40 ms 延迟下训练，坐姿继续用示范约束，起身由 PPO 学习。 |
| 最终保留 | `yaw_turn_only`，种子 54，第 400 轮快照。每个训练种子跑 800 次更新，在预设快照中选择。 | `edge40_bc`，种子 111，400 次更新，末次编号 399。最后一批每次更新采集 512 个环境 × 24 步。 |
| 看到了什么 | 冻结仿真静态通过 8/8 组、动态通过 6/8 组。低摩擦右转仍可能过快，侧移速度偏低。 | 开发鸭完成坐下、起身，再交还步态策略继续走。仿真长延迟条件下仍有起身失败。 |

s54 和 s111 的数字是训练种子。两者都以 50 Hz 输出 14 个关节目标，嘴部舵机另行控制。上游训练包给出原始权重、源码提交和配套补丁；本仓模型卡列出 DuckUp 最终权重的哈希和接口。[Pollen VelStand 训练包](https://huggingface.co/pollen-robotics/microduck-training/tree/64d28ce092253c509b51031ec7ccb53790a00d0d/bundles/velstand/0045i2si_2749) · [Pollen SitStand 训练包](https://huggingface.co/pollen-robotics/microduck-training/tree/64d28ce092253c509b51031ec7ccb53790a00d0d/bundles/microduck_sitstand/vfhxgrum_2250) · [DuckUp 模型卡](models/README.md)

## 鸭子还有哪些动作模型？

在开发鸭采集统一动作参考时，按部署槽和 ONNX 哈希核对到了 **六套独立策略**。这六套的来源和可用训练资产各不相同。

| 动作 | 模型来源 | 可用于训练的材料 |
| --- | --- | --- |
| 站稳、走停、侧移、转向 | 自家微调 VelStand s54；同一策略在仿真也有倒地恢复记录 | 已整理 DuckUp PT、ONNX、训练配置 |
| 坐下、起身 | 自家微调 SitStand s111 | 已整理 DuckUp PT、ONNX、训练配置 |
| 低头探地 | 复用 kissqy GroundPick | 已验证部署 ONNX，任务是嘴尖接近地面再起身 |
| 左脚踢球 | 复用 kissqy kick_left | 已核对独立 ONNX |
| 右脚踢球 | 复用 kissqy kick_right | 在 FT6 R17 的右踢导出包中另核到 `checkpoint.pt`、环境和算法配置，可向上游取得 |
| 前滚翻 | 复用 kissqy roulade | 已验证部署 ONNX，对应头部接地的前滚翻 |

右踢 checkpoint 位于固件里 `models/67ad09d82f4865d222a7ae06f250cf9f/export-data.zip`。其余三个复用动作在本次核查中仅确认部署权重；仓库里的 s54/s111 加载器只接受对应哈希。[kissqy 项目与发布说明](https://github.com/kissqy/Microduck-kissqy)

**另外做过的研究**

- **同任务的其他 checkpoint。** 行走留有中间基线 s46 和其他训练种子；坐站还有 s102、s112、s113 及后续实验候选。例如第 16 批的 `control_bc-s182` 在三组新确认种子上都未满足完整门槛。这些权重用于对照和定位退化，当前选作续训起点的是 s54 与 s111。
- **双脚小跳。** 从 s54 派生的早期神经策略短训在 20 次发令中均未真正离地。后来保留 s54、加入蓄力、蹬伸与落地反馈，冻结组合控制器在两组各 20 次名义仿真中全部离地并落地，双足峰值净空中位约 20 mm。这一结果尚未实机验证。
- **交互转身与头部跟随。** 从 s54 派生了三个 PPO 候选。开发集 24 次均未完成身体对正，因此继续采用原步态配合观察、停头、转身的控制逻辑。
- **SuperMimic。** 这是从零训练的多动作策略研究线，与上述两套微调模型独立。阶段性真机表现和后续发布计划见[复现预告](https://github.com/chris-embodied/DuckUp/blob/main/docs/supermimic.md)。

歪头、叫声、表情等按钮还会调用头颈指令、声音和动作编排。手机上的按钮数量不能直接换算成模型数量。

## 想自己训练，从哪开始？

| 你手里的材料 | 第一步 |
| --- | --- |
| 想从公开权重起步 | 选上面的 Pollen 训练包，按 `bundle.json` 对齐代码、补丁和教师，先在原任务复现动作，再做飞特适配。[公开基线步骤](training/README.md#从公开的-pollen-模型起步) |
| 已有 DuckUp 候选包和匹配的 HD1910 环境 | 在 CPU 核对 PT 与 ONNX，将 actor、critic 和归一化参数载入新 runner，再做一次小规模仿真对照。[DuckUp 续训步骤](training/README.md#从-duckup-候选包起步) |

[Microduck 升级站](https://github.com/chris-embodied/DuckUp) · [来源与许可](THIRD_PARTY.md)
