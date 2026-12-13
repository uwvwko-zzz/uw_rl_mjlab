# TPOUT GUI sim2sim

TPOUT 已接入本仓库的 `src/assets/robots/tpout`、`src/tasks/velocity/config/tpout` 和 `sim2sim/tpout`。默认使用浏览器 GUI，默认平地。

在安装了 mjlab 1.6、ONNX Runtime 和 GUI 依赖的环境中，从项目根目录运行。训练入口见[任务说明](../../src/tasks/velocity/config/tpout/README.md)。

```bash
python sim2sim/tpout/sim2sim.py --policy logs/tpout/descent_curriculum_10000/policy_10000.onnx
python sim2sim/tpout/sim2sim.py --policy logs/tpout/descent_curriculum_7500/policy_7500.onnx
python sim2sim/tpout/sim2sim.py --map perlin_rough
python sim2sim/tpout/sim2sim.py --policy /path/to/policy.onnx --map stairs
python sim2sim/tpout/sim2sim.py --stand
python sim2sim/tpout/sim2sim.py --no-gui --headless --duration 5
```

浏览器地址 `http://127.0.0.1:8765`，可通过 `--gui-port` 修改。W/S 前后，A/D 横移，Q/E 转向；面板支持地图切换、重置、推扰、PD/力矩设置、马达强度和延迟。`--no-open-browser` 禁止自动打开浏览器。

模型、默认角度和执行器从 TPOUT 配置自动构建。Actor 每项观测分别堆叠 5 帧，再按项拼接为 275 维；观测关节顺序与动作关节顺序分别解析，轮动作使用原始轴方向符号。策略含归一化，回放不重复归一化。物理步长 0.005 s，策略步长 0.02 s，相位周期 0.6 s。

默认搜索 `logs/rsl_rl/tpout_descent_curriculum_velocity/` 和 `logs/tpout/` 下的策略，按修改时间选取。对照时请显式指定 `--policy`。

输出和地图缓存放在 `sim2sim/tpout/generated/`，不创建 artifacts。GUI 中的预置地图与训练地形生成器不是同一套地形，台阶和斜坡尺寸不自动等于课程上限。

依赖为本地 mjlab 环境以及 mujoco-runtime-control、onnxruntime。不启动训练，也不启动 mjlab GPU 并行环境。

## 全地形挑战地图

```bash
python sim2sim/tpout/sim2sim.py --map all_terrain
```

也可在 GUI 地图菜单选择“全地形挑战”。从起点沿 +X 前进，依次经过：

| X 范围（m） | 区域 |
|---|---|
| 3～9 | 高 20 cm、深 30 cm 的台阶，上下各 8 级 |
| 11～18 | 25° 上坡和下坡 |
| 20～26 | 15° 横坡，入口出口渐变 |
| 28～35 | 随机崎岖地面，峰谷差约 10 cm |
| 37～43 | 波浪，峰谷差约 20 cm，4 个波形 |
| 45～52 | 交错踏石，顶部高 12 cm，底部低于平地 15 cm |
| 54～59 | 高 15/20 cm 的障碍条 |
| 60～60.4 | 宽 40 cm、深 25 cm 的沟槽 |

整张地图为 68×8 m，区域之间有平地缓冲段。地图用于挑战验证，不修改训练地形；沟槽和踏石不在当前训练配置中。高度场的台阶和沟槽边缘以 5 cm 网格近似，边缘会有插值斜面。
