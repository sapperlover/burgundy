# 配置

开局参数可由 Python API 或随机对局脚本传入。AI 训练与评测支持 `--config <path>` 读取 JSON 对象作为默认值，显式 CLI 参数覆盖同名字段。`"meta"` 是可选的说明对象（必须是 JSON object，读取时忽略），其余未知键会明确报错。配置冻结在运行目录的 manifest、checkpoint 与评测 manifest 中。见 [AI 训练指南](../docs/guides/ai_training_zh-CN.md)。

使用 native 搜索前需构建 C++17 扩展，并在训练或评测命令中传 `--search-backend native`；未编译会直接报 `ImportError`，不会回退 Python：

```bash
PYTHONPATH=src python setup.py build_ext --inplace
```

## 初始预设 `presets/`

| 文件 | 定位 |
| --- | --- |
| `local_smoke.json` | 本机快速工程冒烟：`mcts`、64x2、8 局、32 次模拟、`native`、`cache_mib=512`、`training_workers=0` |
| `mcts_128x2_local.json` | 本机单卡起步训练：128x2、128 次模拟、`native`、`cache_mib=1024`、`training_workers=2` |
| `mcts_128x2_cloud_4090d.json` | 云端 4090 D 第一阶段在线自迭代：2000 局/轮、256 并发、`cache_mib=4096`、`training_workers=4` |
| `mcts_256x4_offline_scale.json` | 大池从零离线扩模：256x4、`history_games=0`、`cache_mib=12288`、`training_workers=4` |
| `eval_dev.json` | 日常开发监控评测：500 pair、64 次模拟、DEV 种子段 |
| `eval_final.json` | 独立未见种子终审评测：2000 pair、双方 128 次模拟、FINAL 种子段 |

种子段分离约定：训练从 `seed=0` 起（建议使用 `0..99999`），DEV 从 `100000` 起（`100000..499999`），FINAL 从 `500000` 起。训练与调参不消耗 DEV/FINAL 种子，终审只在 FINAL 段运行一次。

`cache_mib` 控制紧凑对局 LRU 的字节预算；`training_workers` 控制训练批次预取子进程数（0 为进程内串行）。两者属于执行参数，可在 `--resume` 时调整而不触发训练配置冲突。
