# Dog27 仿真演示

[**打开 Dog27 在线演示**](https://uwvwko-zzz.github.io/learn/playground/)

可在浏览器中用 W/S 前后移动、A/D 横移、Q/E 转向，按 R 重置。以下命令用于本地仿真。

在仓库根目录激活项目 Python 环境。先用下面的命令验证全地形模型，再打开浏览器控制面板。

```bash
bash sim2sim/dog27/play.sh --no-gui --headless --duration 5 --vx 0.5
bash sim2sim/dog27/play.sh
```

启动脚本默认使用当前环境的 `python`，可用 `DOG27_PYTHON` 指定解释器。默认浏览器端口为 8768。普通移动默认使用 `logs/dog_27/terrain/3800-policy.onnx`，模型输入为 265 维。请用与任务匹配的权重。

## 演示入口

下面的路径相对于本目录。运行 `python sim2sim/dog27/目录/脚本.py --help` 可查看参数。ONNX 入口使用 MuJoCo 和 ONNX Runtime，MJLab 的 PT 回放需要安装训练环境。默认模型位于 `logs/dog_27/`，两项 Teacher 单独提供权重。

| 任务 | 入口 | 参数或操作 |
| --- | --- | --- |
| 全地形 | `locomotion/sim2sim.py` | `--policy` 切换 ONNX |
| [RC27](rc_27/README.md) | `rc_27/sim2sim.py` | [模型与按键映射](rc_27/config/dog27.yaml) |
| [姿态](posture/README.md) | `posture/posture_sim2sim.py` | 1 站立，2 趴下 |
| [立定跳远](jump/README.md) | `jump/jump_sim2sim.py` | J 触发 |
| 自恢复 | `recovery/recovery_sim2sim.py` | 加 `--gui` 打开面板，可用 `--onnx` |
| 双足 | `biped/biped_gui.py` | 必填 `--checkpoint`，B 切换 |
| 打招呼 | `greeting/greeting_gui.py` | H 触发 |
| 后空翻 | `backflip/backflip_ppo_demo.py` | H 触发 |
| 侧空翻 | `side_flip/side_flip_gui.py` | H 触发 |
| 侧滚翻 | `side_roll/side_roll_gui.py` | H 触发 |
| 盲爬高台 | `platform_blind/platform_blind_gui.py` | `--height-cm 70` |
| 沟壑 Teacher | `gap_platform/gap_teacher_gui.py` | 自备 PT，`--checkpoint`、`--width-cm` |
| 高台 Teacher | `gap_platform/platform_teacher_gui.py` | 自备 PT，`--checkpoint`、`--height-cm` |
| 视觉联合 Student | `gap_platform/gap_platform_student_gui.py` | MJLab PT 回放 |
| 视觉联合 Student | `gap_platform/gap_platform_sim2sim.py` | ONNX，`--terrain gap` 或 `--terrain platform` |
| 视觉梅花桩 | `stones/stones_sim2sim.py` | `--difficulty` 取 0 到 1 |
| RC 梅花桩 | `stones/rc_stones_student_sim2sim.py` | 四帧深度模型，限制前进速度 |
| AME 梅花桩 | `ame/stones_ame_gui.py` | `--level 7`，默认 `logs/dog_27/ame/model_5000.pt`，缺少权重时用 `--checkpoint` |

```bash
python sim2sim/dog27/biped/biped_gui.py --checkpoint logs/dog_27/biped/model_2800_upright_forward_steady.pt
python sim2sim/dog27/gap_platform/gap_platform_sim2sim.py --terrain platform --size-cm 70
python sim2sim/dog27/backflip/backflip_ppo_demo.py
```

共享播放器、键盘控制、单次动作和深度相机在 `common/`。静态地图在 `maps/`，运行时生成的 XML 写入 `generated/` 或 `rc_27/generated/`。导出、评估和录像见[辅助工具](../../scripts/dog_27/README.md)。

## 全地形控制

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
