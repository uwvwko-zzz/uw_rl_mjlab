# Dog27 空翻训练基线

在项目根目录使用 mjlab 环境运行。以下命令从指定模型初始化 Actor 和 Critic。若要接着同一次训练恢复优化器和迭代数，使用对应任务的 `--agent.resume`，不要同时指定 `--init-checkpoint`。

## 后空翻

`Dog27-Backflip-Arc` 从零训练。归档 `logs/dog_27/backflip/model_450.pt` 中冻结的翻转网络和观测归一化统计量逐项等于 Arc 4500。Arc-Idle 训练待机分支。

```bash
python scripts/train.py Dog27-Backflip-Arc-Idle --env.scene.num-envs 4096 \
  --init-checkpoint logs/rsl_rl/dog27_backflip_arc/2026-12-13_14-42-06/model_4500.pt
```

## 侧空翻

下表根据保存的各阶段第 0 轮 Actor 权重与前序检查点的距离推断。第 0 轮权重已经更新过，无法单凭距离证明实际使用的初始化文件。目录相对于 `logs/rsl_rl/dog27_side_flip/`。

| 训练任务 | 初始化来源 |
|---|---|
| Dog27-SideFlip | 从零训练，髋和小腿 33 N·m |
| Dog27-SideFlip-Stable | `dog27_side_flip_33nm/2026-12-07_16-20-20/model_2300.pt` |
| Dog27-SideFlip-EarlyHeading | `dog27_side_flip_33nm_stable/2026-12-07_21-10-12/model_900.pt` |
| Dog27-SideFlip-Aligned | `dog27_side_flip_33nm_early_heading/2026-12-07_21-38-04/model_700.pt` |
| Dog27-SideFlip-DefaultIdle | `dog27_side_flip_33nm_aligned/2026-12-07_22-21-43/model_999.pt` |

从保向模型微调零指令站姿可运行

```bash
python scripts/train.py Dog27-SideFlip-DefaultIdle --env.scene.num-envs 4096 --agent.max-iterations 200 \
  --init-checkpoint logs/rsl_rl/dog27_side_flip/dog27_side_flip_33nm_aligned/2026-12-07_22-21-43/model_999.pt
```

## 归档模型回放

```bash
python sim2sim/dog27/backflip_ppo_demo.py
python sim2sim/dog27/side_flip_gui.py
```

两个脚本分别默认加载 `logs/dog_27/backflip/model_450.pt` 和 `logs/dog_27/side_flip/model_199.pt`。指定其他模型使用 `--checkpoint`。后空翻按权重键选择网络，侧空翻按实验目录选择配置，目录无法识别时使用 DefaultIdle。
