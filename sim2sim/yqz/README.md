# YQZ-000 GUI sim2sim

从项目根目录启动（也可从任意目录使用 play.sh 的绝对路径）：

```bash
bash sim2sim/yqz/play.sh
```

默认打开浏览器 GUI：<http://127.0.0.1:8767>，使用平地和
`artifacts/yqz_000_rough_20261029/policy.onnx`。需要项目的 `.venv-tpout` 环境。
这是单机器人 MuJoCo + ONNX CPU 推理，不创建 mjlab 训练环境。
物理频率 200 Hz、策略频率 50 Hz，GUI 默认 30 FPS。

```bash
# 台阶地图；也可在 GUI 中切换地图
bash sim2sim/yqz/play.sh --map stairs
# 指定策略和 GUI 端口
bash sim2sim/yqz/play.sh --policy /path/to/policy.onnx --gui-port 8768
# 不自动打开浏览器
bash sim2sim/yqz/play.sh --no-open-browser
# 短程无窗口回放
bash sim2sim/yqz/play.sh --no-gui --headless --duration 5 --vx 0.5
```

GUI 使用 W/S 前后、A/D 横移、Q/E 转向；地图选择、重置、推力及电机参数在面板中。
GUI 命令由面板/键盘控制，初始为零；`--vx/--vy/--yaw` 在无 GUI 模式下作为速度指令。
关闭终端进程（Ctrl+C）结束播放。地图复用现有 TPOUT GUI 的地图资源，
并非训练地形的逐点复现；策略始终只使用本体观测，不读取地图。

## 与训练的接口

- 单帧观测 55 维：角速度 3、重力 3、速度指令 3、相位 2、腿位置偏差 12、腿速度 12、轮速 4、上一动作 16。
- 每一观测项分别按时间从旧到新堆叠 5 帧，再拼接成 275 维；归一化已包含在 ONNX 内。
- 观测关节顺序：FR、FL、RR、RL；每条腿 hip、thigh、calf。轮速保留原关节坐标符号。
- **动作顺序与观测顺序不同**：mjlab 1.6 的 joint action 按 URDF 自然顺序解析，因此动作的腿/轮顺序为 FL、FR、RL、RR。
  播放器通过相同的 Entity 解析函数获取实际顺序，而不把观测顺序当作动作顺序。
- 前 12 个动作为腿位置目标（默认姿态 + 0.35 × 动作）；后 4 个为轮速，左轮乘 -30、右轮乘 +30。
- 腿 PD 为 80/2，hip/thigh 扭矩上限 60 Nm、calf 120 Nm；轮速度增益 0.5、扭矩上限 17 Nm。
- 使用训练机器人配置的质量、惯量、armature 和碰撞体；读取 `meshes_visual`，保留原始资源。

模型和组合地图缓存在 `sim2sim/yqz/generated/`。
