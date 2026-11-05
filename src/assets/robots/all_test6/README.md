# AllTest6 平地行走 demo

模型来源：`/home/uwvwko/桌面/all_test6/humanoid`。修正后的 URDF 在 `urdf/humanoid.urdf`，训练用 MJCF 在 `xmls/humanoid.xml`。原始目录未改动。

29 个可控关节，总质量约 44.79 kg。左小腿惯性修正依据见 IMPORT_NOTES.md；需要精确物理参数时应重新从 CAD 导出。PD/armature 为仿真起始配置。

在安装了本项目及 mjlab==1.6.0 的 NVIDIA GPU 环境中，从项目根目录运行：

```bash
python scripts/train.py AllTest6-Flat --env.scene.num-envs=1024
python scripts/play.py AllTest6-Flat --checkpoint_file=logs/rsl_rl/all_test6_velocity/<run>/model_<iteration>.pt
```

任务为平地 0–0.5 m/s 向前速度跟踪，侧向和转向指令为零，训练时开启水平速度扰动（XY 各 ±0.2 m/s，每 8–12 秒一次）和躯干质心随机化（XYZ 各 ±1 cm，启动时采样），关闭课程学习；回放模式保留质心随机化、不施加推扰。全身关节均有位置控制，上半身由默认姿态奖励约束。

验证：任务注册、机器人 MJCF 和执行器编译通过；原生 MuJoCo 短步进检查通过。当前执行环境无法访问 CUDA，GPU 并行环境和 PPO 训练尚未验证。CPU 环境初始化进程退出 137。
