# AllTest6 浏览器 GUI 验证

基于服务器 192.168.31.188 的 `scripts/all_test6_gui.py` 和 `all_test6_sim2sim.py`，使用原生 CPU MuJoCo + ONNX Runtime，不启动训练。

从项目根目录运行（依赖环境示例）：

```bash
MUJOCO_GL=egl /home/uwvwko/桌面/mjlab/.venv/bin/python sim2sim/all_test6/gui.py
```

浏览器地址：`http://127.0.0.1:8766`。

```bash
python sim2sim/all_test6/gui.py --policy /path/to/policy.onnx --mode original
python sim2sim/all_test6/gui.py --mode simplified --port 8766 --fps 30
```

W/S 前后、A/D 横移、Q/E 转向、P 暂停；面板支持重置、外力扰动、Kp/Kd 倍率、力矩上限倍率、动作幅度倍率、马达强度和延迟。只提供平地，其他地形需要后续添加。

默认策略为 `logs/all_test6/server_188_policy_9300/policy.onnx`，下载自服务器验证目录；98 维 Actor 输入、29 维动作。读取 ONNX 元数据获取关节顺序、默认姿态和动作缩放，严格核对执行器顺序。物理周期 0.005 s，策略周期 0.02 s，步态相位周期 0.6 s。

`original` 保留原始碰撞网格的凸包，并缓存凸包以减少内存消耗；`simplified` 使用服务器简化碰撞体。两种模式均使用简化显示网格，排除同侧小腿与脚的内部碰撞，匹配服务器验证实现。默认不添加训练时随机化，GUI 可手动施加扰动。

所有缓存和面板状态输出写到 `sim2sim/all_test6/generated/`，不会创建 artifacts。关闭页面后如进程仍运行，可 Ctrl+C 退出。

依赖：mujoco、onnxruntime、numpy、trimesh，以及提供 `runtime_control` 的 mujoco-gui。该依赖在本地 mjlab 虚拟环境已有安装。
