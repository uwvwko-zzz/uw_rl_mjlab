# Dog27 训练辅助工具

在项目根目录激活 MJLab 环境后运行。常规 PPO 训练使用 [scripts/train.py](../train.py)，回放入口见 [Dog27 仿真演示](../../sim2sim/dog27/README.md)。

| 目录 | 脚本 | 用途 |
| --- | --- | --- |
| export | `export_gap_platform_onnx.py` | 导出视觉联合 Student |
| export | `export_jump_onnx.py` | 导出跳跃模型及动作协议 |
| export | `export_posture_onnx.py` | 导出姿态控制模型 |
| export | `export_recovery_onnx.py` | 导出并校验自恢复模型 |
| evaluation | `eval_jump.py` | 按高度和距离批量评估，可用 `--watch` 监控训练目录 |
| evaluation | `eval_side_flip_stability.py` | 检查长时间零指令、翻转、位移和航向 |
| evaluation | `evaluate_stairs.py` | 使用全地形策略生成台阶场景 XML 和评估报告 JSON |
| evaluation | `record_stairs.py` | 读取报告及同名 XML，以 0.5 m/s 重新回放，输出 MP4 和预览图 |
| trajectory | `optimize_biped_trajectory.py` | 双足轨迹优化 |
| trajectory | `search_backflip_tuck.py` | 离线搜索收腿姿态，运行即开始计算 |
| training | `train_jump_from_onnx.py` | 用 ONNX 初始化跳跃 Actor，重新建立 Critic 和优化器 |

## 使用示例

导出时将输出写到单独的路径，以保留已有模型。

```bash
python scripts/dog_27/export/export_posture_onnx.py /path/to/model.pt -o /path/to/posture.onnx
python scripts/dog_27/evaluation/eval_jump.py /path/to/model.pt --attempts 5
python scripts/dog_27/evaluation/eval_side_flip_stability.py logs/dog_27/side_flip/model_199.pt
```

楼梯录像需要保留同目录里的 XML 和 JSON。报告中记录本机模型路径，换机器后请重新生成。

```bash
python scripts/dog_27/evaluation/evaluate_stairs.py --steps 10 --width 1.2 --output outputs/stairs.json
MUJOCO_GL=egl python scripts/dog_27/evaluation/record_stairs.py outputs/stairs.json
```
