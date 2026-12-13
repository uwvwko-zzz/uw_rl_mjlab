# Dog27 GUI sim2sim

平地站立／收腿低姿态切换使用独立训练任务 `Dog27-Flat-Posture`，训练和切换回放入口见
[双姿态任务说明](../../src/tasks/velocity/config/dog27/posture/README_posture.md)。
该任务生成 285 维输入的新策略，使用任务的 Viser 播放器切换姿态。

```bash
bash sim2sim/dog27/play.sh
```

**默认使用恢复 YQZ 奖励和课程基线后训练的最终第 10000 轮策略（2026-11-01 02:38 保存）。hip 保留 Dog27 原限位，thigh/calf 使用 YQZ 限位；保留 Dog27 电机参数和随机化。该版本撤销了上一轮专项抬轮奖励，尚未通过独立的 20 cm 越障验收。旧 `dog27_rough_20261030` 策略构型不匹配，播放器会拒绝加载。使用 `--stand` 可仅查看站姿。**

默认浏览器地址 http://127.0.0.1:8768 ，加载
`artifacts/dog27_yqz_baseline_dr_final_20261101/policy.onnx`。
从任意目录均可通过 play.sh 的绝对路径启动。Ctrl+C 停止。

W/S 前后、A/D 横移、Q/E 转向；面板支持地图切换、重置、推力和实时参数调整。
默认完整加载 14 张地图：flat、rc26_track、race_track、stairs、cross_stairs、cross_slope、google_barkour、gap_jump、hurdles、suspended_steps、perlin_rough、dynamic_obstacles、all_terrain、rc27_obstacle。
`rc27_obstacle` 在浏览器菜单显示为“2027 障碍赛场地”，机器人从场地中央起点出发，朝向 +X。
地图来自 [27rc-dog-race](https://github.com/uwvwko-zzz/27rc-dog-race) 的 `maps/obstacle_course_2027.xml`（V2.0），原文件保存在本目录 `maps/` 下，运行时无需联网。保留上游障碍尺寸、轮胎孔洞、材质和接触参数；场地布局为训练建模版本。
支持 `--terrain-xml /path/to/scene.xml` 添加自定义地图。

```bash
bash sim2sim/dog27/play.sh --map stairs
bash sim2sim/dog27/play.sh --map all_terrain
bash sim2sim/dog27/play.sh --map rc27_obstacle
bash sim2sim/dog27/play.sh --policy /path/to/policy.onnx --gui-port 8769
```

轻量设置：单机器人、MuJoCo CPU 物理、ONNX CPU 单线程推理；不导入 mjlab、Torch、Warp，
不创建 CUDA 仿真环境。默认 960×720、30 FPS，图像渲染仍使用 OpenGL。
默认显示完整地图菜单，包含 YQZ/TPOUT 的地图集合和 2027 障碍赛。
脚本复用 `.venv-tpout` 的依赖，可用 `DOG27_PYTHON` 指定其他兼容解释器。

```bash
# 无窗口短程回放（默认 GUI 必须显式关闭）
bash sim2sim/dog27/play.sh --no-gui --headless --duration 5 --vx 0.5
# 更低渲染帧率
bash sim2sim/dog27/play.sh --gui-fps 10
```

## 模型接口

直接读取项目中的 Dog27 URDF（含最新分段碰撞体），保留质量、惯量、关节轴和限位。
16 个 motor actuator 在 CPU 逐物理步计算 PD 和与 mjlab `dc_motor_clip` 相同的线性扭矩-转速饱和。
thigh：60 Nm、200 rpm；hip/calf/wheel：17 Nm、410 rpm。腿 PD=80/2，轮速度增益=2，armature=0.01。
轮速度目标限幅 ±42.9351 rad/s；左右轮动作符号与训练一致。

Actor 单帧 55 维、逐项堆叠 5 帧得到 275 维，归一化包含在 ONNX 中。
观测关节顺序 FR/FL/RR/RL；动作自然 URDF 顺序 FL/FR/RL/RR。策略 50 Hz，物理 200 Hz。
相位周期 0.6 秒。GUI 指令来自面板和键盘，初始为零；无 GUI 模式采用 --vx/--vy/--yaw。

已进行本机短程 sim2sim 回放：0.5 m/s 指令下 2 秒前进约 1 m，GUI 启动正常。
当前模型零指令仍有缓慢前移，不能把回放启动成功理解为已完成运动质量验收。
地图是 GUI 预置地图，不是训练地形的逐点复现。
