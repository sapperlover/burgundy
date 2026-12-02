# AI 基线、训练与评测

命令从仓库根目录运行。开局默认从当前内置版图随机抽一张供双方使用，并让双方秘密选择起始城堡。加入 `--board 1` 可固定版图。

## 启发式评测

```bash
PYTHONPATH=src python -m burgundy.ai.evaluate --pairs 4
```

默认比较启发式与随机策略。每个种子运行两局，交换双方策略的座位。每个完整 pair 单独落盘，以相同配置和输出目录重跑时会补齐缺失 pair。默认目录在 `runtime/evaluations/`，也可用 `--output-dir` 指定。汇总包括胜率、分差、整 pair bootstrap 区间和按版图统计。启发式基于公开状态评估合法候选，适用于无 PyTorch 的环境。

## 训练

在使用模型的环境安装可选依赖 `python -m pip install -e '.[ai]'`。

```bash
PYTHONPATH=src python -m burgundy.ai.train --algorithm ppo \
  --iterations 5 --games 4 --output runs/ppo.pt
PYTHONPATH=src python -m burgundy.ai.train --algorithm mcts \
  --iterations 5 --games 4 --simulations 32 --output runs/mcts.pt
```

- PPO 先用当前模型采完整局，再更新裁剪策略损失、价值损失和熵奖励。GAE 在行动座位变化时转换收益视角，连续行动延续同一视角。
- MCTS 使用模型先验与价值做 PUCT。搜索每次模拟独立重采样未来随机源，公开随机结果分支存储。起始城堡搜索使用对手模型在公开局面上的动作分布。采集按根访问分布采样，训练拟合访问分布和该行动座位的终局胜负。
- 一轮采集完成后更新模型。只有一个候选的决策仅参与价值训练。每局终局后原子保存种子、动作、候选指纹、行为模型和标签。恢复或离线读取时重放，核对候选和结果并重新编码。
- 默认最多 4 局同批推进。就绪的 PPO 决策或不同搜索树的叶节点合批推理，最后不足一批的局立即继续。可用 `--active-games 1` 运行单局路径。默认使用 CPU，也可传 `--device cuda`。
- 默认在运行开始时采集 1 局独立的固定留出，每轮记录策略 CE、MCTS 策略 KL 和按终局胜负计算的价值 MSE，同时保存最多 8 个固定决策的模型首选动作和价值。MCTS 默认另外复用最近最多 4 局的历史归档。PPO 更新使用本轮行为模型的轨迹。
- 每轮默认跑两个各 1 pair 的固定评测。直接出招面板对启发式，搜索面板比较同一模型使用 4 次模拟和直接出招。可用 `--eval-pairs`、`--eval-simulations`、`--holdout-games`、`--history-games` 调整，设为 0 可关闭对应项目。

```bash
PYTHONPATH=src python -m burgundy.ai.train --resume --iterations 5 --output runs/ppo.pt
```

以 `--output runs/ppo.pt` 为例，`runs/ppo.run/` 保存冻结配置、代码哈希、固定留出、逐轮归档、checkpoint、评测和 `metrics.jsonl`。输出指定的 `ppo.pt` 是最近完整轮的模型。恢复沿用运行配置并运行指定轮数，未完成轮计入该次数。已有自然终局的对局会重用。参数更新已保存时直接恢复留出验证和评测。更新阶段中断时会用同批已存对局重跑本轮更新。

采集日志包含环境推进、编码、归档读写、搜索或策略计算时间，以及推理批次和样本数。推理用时是策略计算用时的子项。带 `this_session` 的统计只覆盖本次进程完成的工作。

## 离线训练

从已完成的 MCTS 运行建立冻结数据清单，每轮从清单抽取最多 `--games` 局，沿用源运行的固定留出。后续增加源运行轮数时，既有离线运行继续使用自己的清单。

```bash
PYTHONPATH=src python -m burgundy.ai.train --offline-from runs/mcts.run \
  --iterations 5 --games 4 --output runs/offline.pt
```

使用 `--resume --output runs/offline.pt` 继续。离线运行从自己的初始化权重开始，可使用 `--width` 和 `--learning-rate` 设置模型和学习率。

## 评测 checkpoint

```bash
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --challenger runs/ppo.pt --opponent heuristic --pairs 4
PYTHONPATH=src python -m burgundy.ai.evaluate \
  --challenger runs/mcts.pt --opponent runs/mcts.pt --simulations 32 --pairs 4
```

第二条命令比较同一模型使用搜索和直接出招。可用 `--opponent-simulations` 为对手也开启搜索。评测种子由 `--seed` 指定，默认从 100000 开始。

## 模型接口

`encode(observation, actions)` 使用公开决策信息，并把玩家相关字段转换到行动者视角。特征包含双方庄园和库存、资源和货物、公共仓库、弃置板块和剩余数量、阶段和骰子、航运和连锁效果，以及各合法候选的动作字段。秘密起始城堡、随机源和未公开袋内容保留在引擎。终局通过收益提供监督。

仓库、弃牌和库存按板块规则属性计数。阶段货物、奖励领取者和连锁效果保留顺序。当前规则集的连锁效果只有类型，效果数据为空。

`PolicyValueNet` 用小型 MLP 编码局面，在局面向量条件下为每个候选共享打分。候选按批次补齐，策略损失和采样只看有效候选。价值输出是行动座位视角的有符号估计。搜索使用的完整状态副本留在模拟器内，模型始终读取公开编码。
