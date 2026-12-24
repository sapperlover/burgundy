# 勃艮第双人研究引擎

独立编写的本地无界面 Python 参考实现，以 **BGA 第 27 赛季双人竞技场的初版玩法**为对照。双方每局使用同一张版图，并可各自选择起始城堡格。当前内置完整十图池：初版 1–9 号布局，以及按 BGA 内部 2 号（2019 年新增的 2 号图）录入的项目 10 号布局。AI 提供启发式基线、PPO 和 MCTS 自对弈训练。

首次进入仓库先读 [AGENTS.md](AGENTS.md)，再按 [文档导航](docs/index.md) 定位。规则依据与实现约定见 [规则规范](docs/rules_zh-CN.md)，代码入口见 [引擎契约](docs/specs/engine_contract_zh-CN.md)。

## 使用

Python 3.11+。参考引擎和启发式只依赖标准库，模型训练使用可选的 PyTorch 依赖。从仓库根目录执行：

```bash
python -m pip install -e '.[test]'
python -m pytest
PYTHONPATH=src python scripts/random_selfplay.py --games 4 --seed 0
PYTHONPATH=src python scripts/random_selfplay.py --games 4 --seed 0 --random-board
PYTHONPATH=src python scripts/random_selfplay.py --games 1 --seed 0 --replay runtime/example.json
```

[使用指南](docs/guides/usage_zh-CN.md) 说明策略接口、状态存档、未来随机重采样和回放。完整流程验收以 1 号版图为主；完整 1–10 号图池均录入并做数据结构检查，10 号图补充完整竞技场开局对局测试，未逐图做完整规则人工验收。验收事实见 [验证记录](docs/reports/engine_validation_zh-CN.md)。

[AI 训练指南](docs/guides/ai_training_zh-CN.md) 提供 PPO、MCTS、离线训练和阶段恢复的命令。默认运行逐局归档、固定留出、配对评测和跨局批量推理。

## 原生 C++17 扩展与配置预设

`burgundy._native` 使用 C++17 实现状态/动作编码与波次批量 MCTS。从仓库根目录构建：

```bash
PYTHONPATH=src python setup.py build_ext --inplace
```

训练与评测可用 `--search-backend native` 启用 native 搜索（默认 `python`）；未编译会直接报 `ImportError`，不会静默回退。两类命令也支持 `--config configs/presets/<name>.json` 加载 JSON 默认值，显式 CLI 参数覆盖同名字段，`"meta"` 仅作说明。仓库提供 6 份初始预设：`local_smoke`、`mcts_128x2_local`、`mcts_128x2_cloud_4090d`、`mcts_256x4_offline_scale`、`eval_dev`、`eval_final`。种子段分离使用：训练从 `seed=0` 起，DEV 从 `100000` 起，FINAL 从 `500000` 起；详见 [配置说明](configs/README.md)。

## 仓库结构

| 位置 | 内容 |
| --- | --- |
| `src/burgundy/` | 引擎、规则、数据访问及训练适配 |
| `src/burgundy/ai/` | 启发式、模型编码、搜索、自对弈训练及配对评测 |
| `src/burgundy/data/` | 规范组件与版图事实，不含美术 |
| `tests/` | 数据、规则、记录与适配测试 |
| `docs/rules_zh-CN.md`、`docs/specs/` | 规则依据、接口与数据契约 |
| `docs/guides/`、`docs/reports/` | 使用说明、限定范围的验证证据 |
| `docs/references/` | 原始规则 PDF、现存 BGA 参考文件及原许可证；不参与运行与打包 |
| `scripts/`、`configs/` | 小型运行入口、配置说明与初始预设 |
| `artifacts/` | 紧凑、可复核的研究结论与产物索引 |
| `runtime/`、`runs/` | 本地回放、运行数据和训练 checkpoint，忽略版本管理 |

现有 BGA 文件已集中保留到 `docs/references/bga/`。新引擎不导入或调用 BGA 实现，不使用其中美术素材，不复刻规则书原文。
