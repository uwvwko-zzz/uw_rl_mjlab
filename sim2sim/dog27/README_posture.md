# Dog27 站立 / 趴下 ONNX 演示

在项目根目录运行（使用已有 mjlab 环境，推理为 ONNX Runtime CPU）：

```bash
/home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/dog27/posture_sim2sim.py
```

浏览器自动打开 `http://127.0.0.1:8769`。按钮或数字键 **1** 站立、**2** 趴下，切换用时 2 秒，不瞬移关节。W/S 前后、A/D 横移、Q/E 转向，松开停止。趴下及切换期间屏蔽横移，前后限速 ±0.4 m/s，转向限速 ±0.6 rad/s。仅提供平地。

```bash
# 自动循环演示两种形态和移动
/home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/dog27/posture_sim2sim.py --demo
# 无 GUI 验证完整切换
/home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/dog27/posture_sim2sim.py --headless --demo --duration 24
# 指定其他同任务 ONNX
/home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/dog27/posture_sim2sim.py --policy /path/to/policy.onnx
```

下载模型位于 `artifacts/dog27_flat_posture_5400/`：`model_5400.pt` 用于恢复训练，`policy.onnx` 用于本脚本。来源为远程 `dog27_flat_posture/2026-11-06_21-31-59_posture8192_zero_command`，PT 与 ONNX 的 actor 权重经逐项核对一致。

复用 `player.py` 的机器人构建、平地、物理步进、直流电机力矩包络与 GUI；专用部分对齐本任务 285 维观测、FL/FR/RL/RR 动作顺序（观测仍为 FR/FL/RR/RL）、逐项五帧历史、姿态指令、残差 ±0.6 rad 和 0.98 软限位。原普通任务入口不变。
