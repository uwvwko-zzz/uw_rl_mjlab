# W1W：HIMLoco PT 转 ONNX 与 MuJoCo GUI

对应服务器 `192.168.31.168` 上的 HIMLoco W1W，输入为 **58维×6帧=348维**，输出16维。
转换包含 estimator encoder 和 actor，保留速度估计及归一化的16维latent；不导出critic。
转换不依赖 Isaac Gym、训练工程或其旧版 rsl_rl。
本目录是独立实现，不引用 Go2W/TPOUT 的播放器、参数或地图代码。

## PT 转 ONNX

在项目根目录运行：

```bash
python sim2sim/w1w/pt_to_onnx.py \
  --checkpoint logs/w1w/server168_landed_stair_course_10000/model_10000.pt \
  --output logs/w1w/server168_landed_stair_course_10000/policy_10000.onnx
```

可用 `--pt`、`--onnx` 替代上述两个参数。不指定输出时生成与PT同名的ONNX。
自动读取PT旁边的 `config_snapshot/env_cfg.json` 和 `train_cfg.json`，也支持 `--config /path/to/env_cfg.json`。
没有训练配置快照时，使用随脚本保存的 `training_config.json`；控制接口与该配置不一致时会拒绝转换。
目前支持这一套58×6的HIMLoco W1W接口，不支持mjlab的275维检查点。

导出后自动检查ONNX并对照PyTorch推理结果（包含多种幅度和batch=3），生成 `.export.json`。
模型内记录来源PT、训练轮数、SHA256、观测与控制约定；GUI加载时校验接口签名。

## GUI 验证

```bash
python sim2sim/w1w/sim2sim.py \
  --policy logs/w1w/server168_landed_stair_course_10000/policy_10000.onnx
```

默认打开浏览器GUI `http://127.0.0.1:8765`；W/S前后、A/D侧移、Q/E转向，松开移动键停车。
如果指定端口已被占用，会自动改用空闲端口；实际地址以终端输出为准，浏览器也会打开实际地址。
面板提供地图、重置、推扰、目标高度、PD、力矩倍率、马达强度与手动延迟。
支持平地、楼梯、斜坡、崎岖、全地形组合等地图，使用 `--map all_terrain` 选择组合地形。
验证地图与训练地形课程并不相同，GUI运行不代表已经通过所有训练课程。

其他选项：

```bash
# 改端口，不自动打开浏览器
python sim2sim/w1w/sim2sim.py --policy /path/to/policy.onnx --gui-port 8768 --no-open-browser

# 无窗口验证20秒仿真时间
python sim2sim/w1w/sim2sim.py --policy /path/to/policy.onnx --headless --duration 20 --vx .5

# 查看默认构型（无策略，仅模型检查）
python sim2sim/w1w/sim2sim.py --stand

# 接口、顺序、力矩和URDF检查
python -m unittest sim2sim.w1w.test_interface -v
```

运行依赖：`torch`（仅转换）、`onnx`、`onnxruntime`、`numpy`、`mujoco`、`runtime_control`。
本机已验证的Python是 `/home/uwvwko/桌面/mjlab/.venv/bin/python`。
如当前环境缺包，可用该Python替代命令中的 `python`。

## 与训练一致的接口

- 关节/动作顺序：FL、FR、RL、RR，每条腿依次hip、thigh、calf、wheel；右前轮名为 `ft_foot_joint`。
- 每帧：速度命令3、机身角速度3、重力投影3、关节位置16（轮子位置置0）、关节速度16、上次动作16、高度命令1。
- 历史按整帧从新到旧排列，重置清空；高度范围0.40–0.62 m，默认高度命令0.45 m。
- 腿部显式PD：Kp=80、Kd=2，目标角=default+0.25×动作；轮速目标=1.5×方向符号×动作，速度增益1.5。
- 动作裁剪±100、力矩限幅按训练URDF；每0.005秒计算力矩，每4个物理步更新策略。
- 无停车动作覆盖、额外平滑或朝向控制；GUI延迟默认0，仅用户调节时生效。

机器人只从 `src/assets/robots/w1w/urdf/` 和 `meshes/` 加载，不在sim2sim内复制模型资源，
也不修改供mjlab训练使用的W1W参数。场景XML和面板状态输出到 `sim2sim/w1w/generated/`，可重新生成。

已下载的测试PT来自：
`/home/z/w1w-himloco-20261017/himloco_wu/logs/w1w_rough/Oct18_16-59-13_landed_stair_course_from_zero/model_10000.pt`。
来源信息与原始训练配置位于 `logs/w1w/server168_landed_stair_course_10000/`。
