# AI 基线、训练与评测

命令从仓库根目录运行。开局默认从当前内置版图随机抽一张供双方使用，并让双方秘密选择起始城堡。加入 `--board 1` 可固定版图。

## 启发式评测

```bash
PYTHONPATH=src python -m burgundy.ai.evaluate --pairs 4
```

默认比较启发式与随机策略。每个种子运行两局，交换双方策略的座位。输出包括总胜率、分差以及逐局版图、分数和胜者。启发式基于公开状态评估合法候选，适用于无 PyTorch 的环境。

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
- 一轮采集完成后才更新模型。只有一个候选的决策参与价值训练。每轮输出一条 JSON，保存模型、优化器、配置和已完成轮数，检查规则、数据和编码版本。默认使用 CPU，也可传 `--device cuda`。

```bash
PYTHONPATH=src python -m burgundy.ai.train --resume --iterations 5 --output runs/ppo.pt
```

恢复沿用 checkpoint 配置并额外运行指定轮数，按已完成轮数继续分配对局种子。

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
