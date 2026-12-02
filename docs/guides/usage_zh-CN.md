# 使用 Python 参考引擎

Python 3.11+。运行时无需 NumPy、PyTorch 或 BGA 环境。开发测试安装 `python -m pip install -e '.[test]'`；也可直接 `PYTHONPATH=src` 运行。规则范围为 2011 基础版，仅双人。

## 最小策略循环

```python
from burgundy import BurgundyEnv

# 策略只能读取 request 中的公开观察与当前合法候选。
env = BurgundyEnv()
time_step = env.reset(seed=7, board_ids=None, choose_starting_castles=True)
while not time_step.terminated:
    request = time_step.request
    action = request.legal_actions[0]  # 仅为接口示例，不是有棋力的策略。
    time_step = env.step(action)
print(time_step.rewards)
```

`request.player` 是绝对座位编号 0/1。`request.observation` 是与引擎状态脱离的公开数据，`request.legal_actions` 是冻结动作值对象。连锁决策和同回合第二次骰子行动可能仍由同一玩家处理，不能假定每次 `step` 都交换玩家。双方骰子每轮同时公开，本轮顺序固定；下一轮才使用更新后的航运顺序。

`TimeStep.rewards` 始终按绝对座位返回，非终局为 `(0.0, 0.0)`，终局为胜负收益（胜 +1，负 -1）。不提供人为塑造的中间奖励。终局分数与决胜依据在结果对象和观察中保留。

AI 模型对当前合法候选按语义打分。候选索引只在当前请求内有效，相同状态的候选顺序稳定。`action_to_dict` 可保存语义动作。见 [AI 训练指南](ai_training_zh-CN.md)。

## 直接操作状态与搜索副本

```python
from burgundy import new_game, legal_actions, step, clone, resample_future

state = new_game(seed=7, board_ids=(1, 1), first_player=0)
branch = clone(state)
events = step(branch, legal_actions(branch)[0])
world = resample_future(state, seed=123)
```

`step` 原地修改传入状态并返回此次动作的事件；不会改变其他副本。默认信任引擎已经生成的候选，不重新枚举，不执行全局不变量扫描。处理外部手写动作时可用 `check_legal=True` 在入口检查一次。不要对同一可变状态并发执行动作。

`clone` 保留未来随机源，适合精确重现分支。`resample_future` 返回副本并更换未来随机源，保留已经公开的骰子、当前阶段货物、板块与既成历史。未揭示内容用无序袋表示，抽取在需要时发生。AI 的 [MCTS](ai_training_zh-CN.md#训练) 使用此接口为模拟抽样。

`board_ids=None` 根据 `seed` 从当前目录为双方抽一张，`board_ids=6` 或 `board_ids=(6, 6)` 固定版图。`choose_starting_castles=True` 时双方各自收到一次 `choose_starting_castle` 决策，看不到对方选格。首阶段公共库和骰子在两人提交后才揭示。对照实验可指定 `first_player`。复现固定开局时可以省略 `choose_starting_castles`，并用 `starting_castles` 指定双方的合法城堡格。初始城堡只占格，不触发免费行动或区域得分。

## 存档和恢复

`state_to_dict` / `state_from_dict` 保存与恢复完整状态，包括随机源、当前连锁和尚未抽取的袋。JSON 存档带 schema、规则身份和数据指纹；不对不同规则或旧格式静默转换。

完整状态仅供引擎、调试和回放。它与 replay 都含研究用完整信息，不能代替玩家观察传给策略。状态本身不保存不断增长的整局轨迹，搜索复制不会复制历史。

## 随机对局与回放

```bash
PYTHONPATH=src python scripts/random_selfplay.py --games 4 --seed 0
PYTHONPATH=src python scripts/random_selfplay.py --games 4 --seed 0 --random-board
PYTHONPATH=src python scripts/random_selfplay.py --games 1 --seed 0 --replay runtime/example.json
```

脚本的策略随机源与环境随机源独立。`--board 6` 固定双方用 6 号版图，`--random-board` 为每局抽一张双方共用的版图，输出中的 `board` 是实际编号。脚本也为双方各执行一次开局选格，计入输出中的 `decisions`。回放包含初始状态、开局元数据、规则身份、数据指纹、动作和自动随机/计分事件，以及最终状态。记录器独立于状态，只有需要时才启用。

```python
from burgundy.replay import load_replay, replay
state = replay(load_replay("runtime/example.json"))
```

离线 `replay` 验证动作合法性、事件以及最终状态；这些较重检查不属于默认游戏执行路径。示例是工程验证入口，不是训练程序或性能基准。

玩家观察中的双方已售类型计数用于汇总公开销售历史，等价于允许策略完美记忆；引擎不会提供尚未揭示的货物类型或未来随机结果。
