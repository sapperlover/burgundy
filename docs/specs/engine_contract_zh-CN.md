# Python 参考引擎契约（规则集 v4，schema 2）

范围为双人初版玩法及 BGA 竞技场开局。仅依赖 Python 标准库。公开入口见 `src/burgundy/__init__.py`。

## 模块边界

- catalog.py + data/*.json：独立整理的组件、版图事实；无游戏流程。
- model.py：状态与动作 DTO；rng.py：可移植 SplitMix64 随机源。
- rules.py：骰子费用、放置条件、计分等派生规则；engine.py：初始化、合法动作与转移。
- serialization.py、observation.py、replay.py、env.py：保存/恢复、策略观察、回放、训练环境适配。

## 规范数据接口（catalog.py）

`Tile(id: int, kind: str, subtype: str, count: int, black: bool)`，冻结 dataclass。kind 使用 building/animal/knowledge/castle/mine/ship。knowledge subtype 为字符串编号 1–26，动物 count 为数量，其余为 0。建筑名 warehouse/carpenter/church/market/boardinghouse/bank/cityhall/watchtower。

`Space(id: int, kind: str, number: int, region: int, neighbors: tuple[int,...])`。
`Board(id: int, spaces: tuple[Space,...])`。
`TILES: tuple[Tile,...]`，按 ID 索引（0–163）；`BOARDS: dict[int,Board]`（当前内置完整 1–10 号图池，含 2019 年 BGA 内部 2 号图）；`DEPOT_KINDS: dict[int,tuple[str,...]]`，双人各 depot 对应的背面颜色（beige/blue/yellow/dgreen/lgreen/grey），引擎显式映射到 kind；`BLACK_DRAW_COUNT=4`。
`KNOWLEDGE_BUILDINGS: dict[int,str]` 对应 16–23 终局建筑；`DATA_FINGERPRINT: str` 为规范 JSON SHA256。
项目 2 号对应 BGA 10 号，项目 10 号对应 BGA 2 号（2019 年新增的 2 号图）。竞技场随机池与版图编号的差异见 [规范数据](catalog_zh-CN.md)。

## 引擎接口

`new_game(seed=0, board_ids=(1,1), first_player=0, starting_castles=None, *, choose_starting_castles=False) -> GameState` 接受单个版图编号或两个相同的编号。不同编号或目录外的编号会触发 `ValueError`。`board_ids=None` 时，从已加载版图等概率抽一次，双方使用抽到的版图。选图使用独立随机流，可按种子复现。

竞技场路径可设 `board_ids=None, choose_starting_castles=True`。开局时 `phase=round=0`，双方依次收到同一版图上的 `Action("choose_starting_castle", space=...)` 候选。先提交的选择保存在私有状态中，双方提交前观察中领地为空，首阶段公共库和骰子也尚未揭示。第二次提交公开两份选择，完成补库和掷骰后进入首轮。观察和 `TimeStep.events` 在第一次提交后均不泄露所选格。

需要直接进入首轮时可使用默认的 `choose_starting_castles=False`。1 号图默认使用中心城堡，其他图采用确定的合法城堡格。也可在 `starting_castles` 中为双方指定格编号。格编号须在 0–36，且须为本局版图上的城堡格。指定格编号与逐方选择互斥。
`legal_actions(state) -> tuple[Action,...]` 稳定排序；`step(state, action, *, check_legal=False) -> tuple[Event,...]` 原地推进。训练路径使用引擎给出的候选，无需重复枚举。可选 check_legal 在外部边界做一次检查；不在每步扫描全局守恒。
`clone(state)` 返回独立副本。状态不含增长的历史日志。`step` 返回该次动作及自动结算/随机事件，回放单独持有。

动作是冻结 `Action` 值对象，字段为 kind/die/tile/space/depot/discard/goods/depots；未用数值字段为 -1，未用元组为空。take/buy 用 tile ID 定位，place 加 space，sell 的 goods 为单类型元组，collect 用 depots 与 goods；depot 保留字段目前不使用。完整字段记录通过 action_to_dict/action_from_dict 转换。主行动 take/place/sell/workers 使用 die=0/1，免费连锁使用 die=-1；buy 不耗骰子；end_turn 只在两个骰子已用且无连锁时出现。处理连锁使用 pending 栈，子效果完整结算后才返回主行动，初版不能在效果内购买。可选建筑效果可 skip；城堡额外行动仍可取工人，不能提前结束。
取板块到已满三格库存时，动作必须指定一块原库存板块 discard；新取得的板块不能被当作本次弃置物。无需单设库存槽位排列。
船舶 collect 动作包含选择的 depot(s) 与 goods types；必须取走所选 depot 中能容纳的货物，已有颜色强制全取，新增颜色选择应占满可用种类容量（至多三种）。知识 5 允许相邻两 depot（6 与 1 相邻），联合处理种类选择。三个类型槽已满且所有仓均无同类可装货，或公共库全空时，放船后直接产生空 collect 事件并结算；有可装货物时仍可选空仓。
骰子调整只枚举达到目标所需最少工人，环形距离；不枚举纯浪费工人的路径。相同骰子槽可分别表示。

## 状态与随机性

保存开局选择（`phase=round=0`，含私有的 `starting_castles`）或正常对局（`phase=1..5`、`round=1..5`），以及当前玩家、本轮冻结顺序与回合位置、双人骰子/已用标志、购买标志、连锁栈、货物 depots、公共板块、未抽取袋、弃置板块、玩家资源/库存/37 格领地/已售货、颜色奖励归属、航运位置与抵达先后、RNG、终局结果。
船舶改变下一轮顺序，不改本轮冻结顺序；同位置新到者在上。第五阶段矿山收入后终局计分；平分先比庄园空格数（覆盖更少者胜），再比终局航运顺序中较后者。
未来阶段货物可延迟从剩余 42 货物袋抽取（扣除双方初始 6 件与已揭示阶段货物），分布等价于开局预分 25 件再给初始货物。每阶段 5 件全部公开，不能泄露后续阶段和未来骰子。
未抽取板块/货物用无序袋，抽取时用可保存的 RNG；不持有可被搜索偷看的未来洗牌序列。`clone` 保留 RNG，另提供 `resample_future(state, seed)` 返回独立副本并更换未来随机源，供后续搜索抽样；不改已公开骰子、当前阶段货物及任何既成状态。

## 训练与记录边界

策略只接收脱离原对象的公开 observation 和合法候选，不拿 RNG、隐藏未来袋或可变状态引用。完整状态存档用于调试和恢复。记录保存规则 ID、schema、规范数据指纹、环境种子/开局参数、动作序列、随机事件和终局结果；策略随机源独立。
终局同时提供双方分数与胜负 payoff（胜 +1，负 -1，平 0）；不加入任意 shaped reward。引擎采用候选动作列表。AI 编码与 checkpoint 单独维护版本，见 [AI 训练指南](../guides/ai_training_zh-CN.md)。

## 现行 DTO 与公开观察

GameState/PlayerState 为可变 dataclass；Action/Event/Pending 为冻结 dataclass。GameState 的 last_events 只保留最后一次有限事件，不存整局历史。GameResult 保存 scores、occupied、winner（绝对座位）、payoffs；payoff(player) 返回该座位终局收益。两级决胜后双人基础版必有唯一胜者。

observe(state, player=None) 使用公开字段白名单，返回独立字典；默认 viewer 为当前玩家。保留绝对座位顺序，未来编码器可根据 viewer 转为自身视角。players 包含公开资源、领地、库存、货物及已售类型计数；已售类型摘要是公开销售历史的完美记忆汇总，不增加未来信息。静态板块/版图属性由 catalog 的稳定 ID 查找。

观察包含本轮双方骰子、冻结 round_order、实时 shipping_order、当前连锁 pending、当前阶段 round_goods（5 件均公开）、公共库、弃置板块和剩余袋数量；不包含袋内容、RNG 或 full-state 引用。公开 dict 与候选分离，新增私有状态字段不会自动进入观察。

BurgundyEnv.reset(...) / step(action) 返回 TimeStep(request, rewards, terminated, events)。request 包含 player/observation/legal_actions；终局 request=None。奖励按绝对座位排列；非终局为零、终局胜 +1 负 -1。record=True 时开启独立 ReplayRecorder，replay_trace() 导出截至当前步骤的独立回放快照。reset 的初始化随机事件保存在 state.last_events 与初始快照，TimeStep.events 为空。回放开局元数据中的 board_ids 记录双方实际使用的编号。

存档 envelope 为 schema_version/ruleset/data_fingerprint/state；当前 `ruleset=burgundy-2011-base-2p-v4`、`schema_version=2`，RNG 算法标识 splitmix64-v1。JSON 往返显式恢复整数映射键、元组和 dataclass。读取时检查格式身份，并要求两名玩家使用同一已知版图。旧规则集的存档和回放会被拒绝。回放包含初始完整快照、开局元数据、逐次动作与事件、最终完整快照；离线 replay 才执行合法性和事件重放核对。

round_goods 是当前阶段 5 件公开货物的分发计划，阶段内保留全表；前 round 件已经分发，守恒统计只把其余尚未分发项视为当前位置。dice 保留本轮原始掷骰值，dice_used 标记消费；调骰费用由目标动作计算并记录到事件，不改写已经消费的原骰值。
