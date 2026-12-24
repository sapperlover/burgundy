# AI 基线、训练与评测

命令从仓库根目录运行。开局默认从当前内置版图随机抽一张供双方使用，并让双方秘密选择起始城堡。加入 `--board 1` 可固定版图。

## C++17 原生扩展与搜索后端

`burgundy._native` 使用 C++17 提供状态/动作编码与波次批量 MCTS。首次使用或源码变化后从仓库根目录构建：

```bash
PYTHONPATH=src python setup.py build_ext --inplace
```

需要本机支持 C++17 的编译器。未编译时导入 `burgundy.native` 或请求 native 后端会直接抛出 `ImportError`，不会静默退回 Python。

`train.py` 与 `evaluate.py` 都支持 `--search-backend python|native`，默认 `python`。`mcts` 采集在 `native` 后端跳过无用的 Python `encode()`，每步只记录 322 字节公开态并直接由 C++ 搜索编码；`python` 后端仍调用 `encode()`。`evaluate.py` 会把 `search_backend` 写入 `identity["budget"]["search_backend"]` 和汇总结果，因此 `python` 与 `native` 评测不会复用彼此的目录或身份。native 波次在 CPU 上复用预分配 packed 缓冲，在 CUDA 上使用单块可复用 pinned packed CPU 缓冲并做一次 `non_blocking=True` H2D。

## 配置加载与初始预设

`train.py` 与 `evaluate.py` 均支持 `--config <path>` 读取 JSON 对象作为默认值。可选的 `"meta"` 仅作人类说明，必须是对象并在读取时忽略；其余键必须属于对应命令的合法选项，未知键会明确报错。显式 CLI 参数覆盖 `--config` 中的同名字段，例如配置里的浮点 `fpu_reduction` 可被 `--fpu-reduction none` 覆盖为 `None`。

```bash
PYTHONPATH=src python -m burgundy.ai.train \
  --config configs/presets/local_smoke.json --output runs/smoke.pt
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --config configs/presets/eval_dev.json \
  --challenger runs/mcts.pt --opponent runs/mcts.pt
```

种子段分离约定：训练从 `seed=0` 起（建议使用 `0..99999`），DEV 评测从 `100000` 起（`100000..499999`），FINAL 终审从 `500000` 起。训练与调参不消耗 DEV/FINAL 种子，终审只在 FINAL 段运行。

| 预设 | 定位 |
| --- | --- |
| `configs/presets/local_smoke.json` | 本机快速工程冒烟：64x2、8 局、32 次模拟、native 后端、`cache_mib=512`、`training_workers=0` |
| `configs/presets/mcts_128x2_local.json` | 本机单卡起步训练：128x2、256 局/轮、128 次模拟、native 后端、`cache_mib=1024`、`training_workers=2` |
| `configs/presets/mcts_128x2_cloud_4090d.json` | 云端 4090 D 第一阶段在线自迭代：128x2、2000 局/轮、256 并发、`cache_mib=4096`、`training_workers=4` |
| `configs/presets/mcts_256x4_offline_scale.json` | 大池从零离线扩模：256x4、20000 局采样上限、`history_games=0`、`cache_mib=12288`、`training_workers=4` |
| `configs/presets/eval_dev.json` | 日常开发监控：500 pair、64 次模拟、`seed=100000` |
| `configs/presets/eval_final.json` | 独立未见种子终审：2000 pair、双方 128 次模拟、`seed=500000` |

## 启发式评测

```bash
PYTHONPATH=src python -m burgundy.ai.evaluate --pairs 4
```

默认比较启发式与随机策略。每个种子运行两局，交换双方策略的座位。评测端把完整 pair 交给后台进程，正常结束时等待写入结果。写入进程收到首个完整 pair 时提交，后续默认攒够 8 个 pair 或在完整 pair 边界达到 20 秒时提交一组，可用 `--commit-pairs` 和 `--commit-seconds` 调节。相同配置和输出目录重跑时只补缺失 pair。默认目录在 `runtime/evaluations/`，也可用 `--output-dir` 指定。汇总包括胜率、分差、整 pair bootstrap 区间和按版图统计。启发式基于公开状态评估合法候选，适用于无 PyTorch 的环境。

## 训练

在使用模型的环境安装可选依赖 `python -m pip install -e '.[ai]'`。

```bash
PYTHONPATH=src python -m burgundy.ai.train --algorithm ppo \
  --iterations 5 --games 4 --output runs/ppo.pt
PYTHONPATH=src python -m burgundy.ai.train --algorithm mcts \
  --iterations 5 --games 4 --simulations 32 --output runs/mcts.pt
PYTHONPATH=src python -m burgundy.ai.train --algorithm mcts --search-backend native \
  --iterations 5 --games 4 --simulations 32 --output runs/mcts-native.pt
```

- PPO 先用当前模型采完整局，再更新裁剪策略损失、价值损失和熵奖励。GAE 在行动座位变化时转换收益视角，连续行动延续同一视角。
- MCTS 使用模型先验与价值做 PUCT，默认 `cpuct=1.0`、`fpu_reduction=0.3`（`--fpu-reduction none` 恢复未访问 Q=0）、`max_round_crossings=1`、`cpw_k=1.0`、`cpw_alpha=0.5`。搜索每次模拟独立重采样未来随机源；大轮界（含开局 0→1 和阶段切换）不建子节点，直接回传当前公开局面的模型价值；同轮确定性行动挂单一子节点。小轮界至多穿透 `max_round_crossings` 次，超出后截断；允许穿透时使用六个等权骰子层的块状拉丁超立方 CPW，每层权重 1/6 且层内等权。起始城堡搜索使用对手模型在公开局面上的动作分布。
- 搜索返回 `SearchResult`，包含根访问分布、`root_visits`、`root_value_sum` 与 `simulations`。采集按根访问分布采样，训练拟合访问分布和该行动座位的终局胜负；MCTS 样本以 `policy_weight`（非强制且执行模拟时为 1）加权策略交叉熵，并按有效权重和归一化。
- 一轮采集完成后更新模型。只有一个候选的决策仅参与价值训练。完成局记录包含种子、动作、候选指纹、行为模型、标签，以及 `simulations`、`policy_weight`、`root_value_sum`、`root_visits`。归档进程在收到首个完成局时提交，其后默认每 8 局或在终局边界达到 20 秒时批量提交，正常结束提交剩余局。
- 默认最多 4 局同批推进。就绪的 PPO 决策或不同搜索树的叶节点合批推理，最后不足一批的局立即继续。可用 `--active-games 1` 运行单局路径。默认使用 CPU，也可传 `--device cuda`。
- 搜索实现由 `--search-backend` 选择，`mcts` 采集和轮内搜索评测面板共用该配置；训练配置也可通过 `--config` 预设加载并用 CLI 覆盖。
- 训练与留出数据以 `CompactGame`/`CompactDataset` 紧凑保存：每步只保留 322 字节公开态、窄类型动作/候选数、标量标签和 MCTS 的 CSR 策略目标，不保留展开的 float32 状态/动作张量，也不为整池 `policy_targets` 补齐。完整对局通常约 60–85 KiB（相比旧约 5.5 MiB/局压缩约 80×）。
- `--cache-mib`（默认 2048，正整数）控制进程内紧凑对局 LRU 的字节预算；`--training-workers`（默认 0，非负整数）启用 `spawn` 常驻子进程，通过只读共享 Linux `memfd` 有界预取当前批次，0 表示进程内串行。两种模式在相同种子下保持模型权重、AdamW 状态、指标和断点恢复一致；CUDA 更新将当前批状态、候选、掩码和目标打包进单块可复用 pinned host 缓冲并做一次 `non_blocking=True` H2D。
- 模型宽度和编码器结构可用 `--width`（默认 128）、`--layers`（默认 2）、`--heads`（默认 4）调整；要求 `width % heads == 0`。这些参数冻结在运行清单与 checkpoint 配置中。
- 默认在运行开始时采集 1 局独立的固定留出，每轮记录策略 CE、MCTS 策略 KL 和按终局胜负计算的价值 MSE，同时保存最多 8 个固定决策的模型首选动作和价值。MCTS 默认另外复用最近最多 4 局的历史归档。PPO 更新使用本轮行为模型的轨迹。
- 每轮默认跑两个各 1 pair 的固定评测。直接出招面板对启发式，搜索面板比较同一模型使用 4 次模拟和直接出招。可用 `--eval-pairs`、`--eval-simulations`、`--holdout-games`、`--history-games` 调整，设为 0 可关闭对应项目。
- 搜索参数可用 `--cpuct`、`--fpu-reduction`（浮点数或 `none`）、`--max-round-crossings`、`--cpw-k`、`--cpw-alpha` 调整；训练采集与搜索评测面板使用同一组配置，默认值即 `SearchConfig()`。

```bash
PYTHONPATH=src python -m burgundy.ai.train --resume --iterations 5 --output runs/ppo.pt
```

以 `--output runs/ppo.pt` 为例，`runs/ppo.run/` 保存冻结配置、代码哈希、固定留出、逐轮归档、checkpoint、评测和 `metrics.jsonl`。输出指定的 `ppo.pt` 是最近完整轮的模型。恢复沿用运行配置并运行指定轮数，未完成轮计入该次数。

采集和评测重用已提交结果。首个优化器更新后把检查点快照交给后台进程，随后默认每 16 步或在更新边界达到 30 秒提交快照。恢复会读取最近提交的模型、AdamW 状态和训练位置，并重建原 minibatch 顺序。可在续跑时调节 `--checkpoint-every-steps`、`--checkpoint-every-seconds`、`--cache-mib` 和 `--training-workers`。若轮末模型已保存，恢复会接着验证和评测。意外退出可能丢失正在进行的对局以及最近一次可靠提交后的进度。

进度文件由独立进程写临时文件，完成文件和目录的同步后确认提交。更新轮内恢复点时，先持久化备用槽，再原子切换指针。正常计算使用有界队列，只有队列满才需要等待，阶段结束统一确认。写入失败会传回，恢复前会等待旧写入者退出。

已提交批次在读取时校验内容摘要和记录身份。归档 schema v2 会校验搜索元数据的不变量并拒绝旧 v1 归档；紧凑读取校验每步规范字段后，通过 native C++ 重放核对玩家、候选数和终局，不重建 `EncodedDecision`。离线完整核对仍可使用原 `load_game`。已完成采集的封存清单可检出档案文件缺失或变更。轮内检查点绑定父模型、数据、更新位置和搜索配置（`checkpoint_schema=2`），发布前校验模型及优化器数值。发现已提交数据损坏时会报错；逐 pair 评测 JSON 按原协议读取。

CUDA learner 在设备上累计数值检查结果，后台捕获的检查点包含异常标记，发现非有限值时拒绝发布，轮末也会报告异常。CPU 更新可在执行 AdamW 前直接检查。CPU 搜索仍需读取每波网络推理结果。

采集日志包含环境推进、编码、归档入队、归档等待、搜索或策略计算时间，以及推理批次和样本数；另附 `cache_bytes`、`cache_peak_bytes`、`cache_games`、`avg_bytes_per_game`、`cache_hits`、`cache_misses`。推理用时是策略计算用时的子项。带 `this_session` 的统计只覆盖本次进程完成的工作。阶段指标日志可独立缓冲，恢复依据是已提交的数据和检查点。

## 离线训练

从已完成的 MCTS 运行建立冻结数据清单，每轮从清单抽取最多 `--games` 局，沿用源运行的固定留出。后续增加源运行轮数时，既有离线运行继续使用自己的清单。

```bash
PYTHONPATH=src python -m burgundy.ai.train --offline-from runs/mcts.run \
  --iterations 5 --games 4 --output runs/offline.pt
```

使用 `--resume --output runs/offline.pt` 继续。离线运行从自己的初始化权重开始，可使用 `--width`、`--layers`、`--heads` 和 `--learning-rate` 设置模型结构、注意力头数和学习率。

## 评测 checkpoint

```bash
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --challenger runs/ppo.pt --opponent heuristic --pairs 4
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --challenger runs/mcts.pt --opponent runs/mcts.pt --simulations 32 --pairs 4
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --challenger runs/mcts.pt --opponent runs/mcts.pt --simulations 32 --pairs 4 \
  --search-backend native
```

第二条命令比较同一模型使用搜索和直接出招。可用 `--opponent-simulations` 为对手也开启搜索，`--search-backend` 选择搜索实现。评测种子由 `--seed` 指定，默认从 100000 开始；日常监控使用 DEV 种子段，终审使用 500000 起的 FINAL 种子段。`--cpuct`、`--fpu-reduction`（浮点数或 `none`）、`--max-round-crossings`、`--cpw-k`、`--cpw-alpha` 与 `search_backend` 写入 `identity["budget"]` 和汇总结果，其中 `fpu_reduction=None` 与 `0.0` 明确区分，因此不同搜索配方或后端不会误复用旧评测目录。

## 模型接口

`encode(observation, actions)` 只读取公开决策信息，并把玩家相关字段转换到行动者视角。`state` 是 56 个实体 Token 拼接的一维 `float32` 向量（`STATE_SIZE=6210`）：`0` 全局，`1..2` 己方/对手玩家，`3..39` 37 个共享空间格，`40..45` 6 个编号库，`46..49` 4 个黑库槽位，`50..55` 己方/对手各 3 个库存槽位。空间格使用规范 `(x, y)` 坐标和紧凑属性而非位置编号，公共库、黑库与库存中的板块按规范签名排序。`actions` 每行 `ACTION_FEATURE_SIZE=176`，包含动作字段、紧凑空间特征和关系特征，不读取候选行索引。秘密起始城堡、随机源和未公开袋内容保留在引擎。终局通过收益提供监督。

仓库、弃牌和库存按板块规则属性计数。阶段货物、奖励领取者和连锁效果保留顺序。当前规则集的连锁效果只有类型，效果数据为空。

`PolicyValueNet(width=128, *, layers=2, heads=4)` 用 5 个共享线性投影和 56 个角色 embedding 编码实体 Token，按 `catalog.BOARDS` 预计算 `[10, 56, 56]` 图关系矩阵，并用每层可学习关系偏置做 Pre-LN Transformer 自注意力。末端由 global、双方玩家、37 个空间均值与 6 个编号库均值读出价值；策略头用候选交叉注意力为每个候选打分。候选之间无交互，补齐的无效候选被屏蔽，空候选也可安全前向。价值输出是行动座位视角的有符号估计。搜索使用的完整状态副本留在模拟器内，模型始终读取公开编码。
