# AllTest6 平地行走 demo

模型来源：`/home/uwvwko/桌面/all_test6/humanoid`。修正后的 URDF 在 `urdf/humanoid.urdf`，训练用 MJCF 在 `xmls/humanoid.xml`。原始目录未改动。

29 个可控关节，总质量约 44.79 kg。左小腿惯性修正依据见 IMPORT_NOTES.md；需要精确物理参数时应重新从 CAD 导出。PD/armature 为仿真起始配置。

在安装了本项目及 mjlab==1.6.0 的 NVIDIA GPU 环境中，从项目根目录运行：

```bash
PYTHONPATH=. python scripts/train.py AllTest6-ZeroPostureScaled-Flat --env.scene.num-envs=1024
PYTHONPATH=. python scripts/play.py AllTest6-ZeroPostureScaled-Flat --checkpoint-file=logs/rsl_rl/all_test6_zero_posture_scaled/<run>/model_<iteration>.pt
```

V9 沿用 G1 平地速度课程。全零指令下使用独立的速度、姿态和跌倒代价。训练时每 8–12 秒施加一次水平推扰，回放时关闭推扰。
