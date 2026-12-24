# 2011 基础版规范数据（catalog）

范围为双人初版组件和当前内置的完整 1–10 号版图（1–9 为初版布局，10 为 2019 年新增的 BGA 内部 2 号图）。实现位于 `src/burgundy/catalog.py`，数据位于 `src/burgundy/data/tiles.json` 与 `src/burgundy/data/boards.json`。

## 接口

- `Tile(id, kind, subtype, count, black)`：冻结 dataclass。`kind` 为 `building/animal/knowledge/castle/mine/ship`。
  - 建筑：`subtype` 为 `warehouse/carpenter/church/market/boardinghouse/bank/cityhall/watchtower`，`count=0`。
  - 动物：`subtype` 为 `chicken/cow/pig/sheep`，`count` 为该板块上的动物数量。
  - 知识：`subtype` 为字符串编号 `"1"`–`"26"`，`count=0`。
  - 城堡、矿山、船只：`subtype=""`，`count=0`。
- `Space(id, kind, number, region, neighbors)`：冻结 dataclass。`number` 是放置该格所需的骰子点数（1–6）；`region` 是该格所属同色连通分区的整数标签；`neighbors` 为升序去重的相邻格 ID。
- `Board(id, spaces)`：冻结 dataclass，`spaces` 固定 37 格、ID 0–36。
- `TILES: tuple[Tile, ...]`：ID 0–163。
- `BOARDS: dict[int, Board]` 读取 `boards.json` 的整数编号，目前内置完整 1–10 号图池。
- `DEPOT_KINDS: dict[int, tuple[str, ...]]`：双人局 1–6 号库的两种抽取颜色。
- `BLACK_DRAW_COUNT = 4`：双人局黑库翻开数量。
- `KNOWLEDGE_BUILDINGS: dict[int, str]`：知识板块 16–23 对应的终局计分建筑。
- `DATA_FINGERPRINT: str`：规范化数据的 SHA256。
- `spaces_in_region(board, region)`：按 ID 升序返回一个 region 的格 ID；不改变上述契约。

## 组件数量

| 类别 | 总数 | 黑背 | 非黑 |
|---|---:|---:|---:|
| 建筑 | 56 | 16 | 40 |
| 动物 | 28 | 8 | 20 |
| 知识 | 26 | 6 | 20 |
| 城堡 | 16 | 2 | 14 |
| 矿山 | 12 | 2 | 10 |
| 船只 | 26 | 6 | 20 |
| 合计 | 164 | 40 | 124 |

- 8 种建筑各 7 张：5 张非黑背、2 张黑背。
- 4 种动物各 7 张：非黑背数量分布为 `2,2,3,3,4`，黑背为 `3,4`。
- 知识板块编号 1–26 各一张，黑背编号为 `7,12,14,15,24,25`。
- 14 张非黑背城堡包含初始城堡；catalog 保留全部 164 张，引擎初始化时取走两张普通（非黑背）城堡。
- `KNOWLEDGE_BUILDINGS` 固定为：16 warehouse、17 watchtower、18 carpenter、19 church、20 market、21 boardinghouse、22 bank、23 cityhall。

`tiles.json` 的数组顺序就是 `TILES` 的 0–163 顺序，按“建筑→动物→知识→城堡→矿山→船只”分组；这是本仓库的规范枚举顺序，不沿用 BGA 的板块 ID。

## 版图与邻接

10 张玩家版图均为 37 格斜轴六边形，行长度为 `4,5,6,7,6,5,4`。坐标按 `(x,y)` 存储，行号向下增大；下一行相对上一行左移半格。由此得到六向邻接偏移：

`(-1,0), (1,0), (0,-1), (-1,-1), (0,1), (1,1)`

`catalog.py` 从 `space_coords` 推导邻接并升序排列，数据文件不重复保存邻接。每张版图有 90 条无向邻接边；测试校验邻接对称、无自环、无越界，并校验 `region` 分区与同色连通分量完全一致。

BGA 的 `estateSpaces` 同时包含两个版本。映射如下：

| 项目版图 | BGA 内部版图 | 说明 |
|---:|---:|---|
| 1 | 1 | 旧版 1 |
| 2 | 10 | 旧版 2；不是 BGA 内部 2 |
| 3–9 | 3–9 | 旧版 3–9 |
| 10 | 2 | 2019 年新增的 2 号图；项目预留编号 10 |

依据是 BGA `twoSidedBoards` 的初版双面组合 `(1,10),(1,3),(1,4),(1,5),(6,7),(8,9)`。旧版 2 的校验特征为 17 个 region、首格为船（`ship`）。竞技场随机同图分支使用整个 BGA 版图目录，额外包含 BGA 内部 2，即 2019 年新增的 2 号图（19 个 region）。本项目将该布局录入为 10 号，版图文件现在包含完整 1–10 共 10 个条目；10 号图的校验特征为首格为 `knowledge`、19 个 region、城堡格为 3/15/18/36。

各版图同色连通分区数分别为：1→13、2→17、3→16、4→16、5→19、6→15、7→16、8→21、9→16、10→19。

### 骰面

BGA `material.inc.php` 对全部标准玩家版图使用同一套 `spaceDieValues`，按格 ID 0–36 为：

```
6, 5, 4, 3,
2, 1, 6, 5, 4,
5, 4, 3, 1, 2, 3,
6, 1, 2, 6, 5, 4, 1,
2, 5, 4, 3, 1, 2,
6, 1, 2, 5, 6,
3, 4, 1, 3
```

行分组与坐标行一致。规则书第 3 页版图 1 的骰面已抽样核对；本数据按 BGA 的“所有标准版图共用骰面”处理。

## 双人库配置

双人局每个编号库只使用标有 2 人的两个格位：

| 库 | 抽取颜色 |
|---:|---|
| 1 | beige, blue |
| 2 | yellow, dgreen |
| 3 | lgreen, beige |
| 4 | blue, beige |
| 5 | grey, yellow |
| 6 | beige, lgreen |

颜色与板块类别对应：beige=building、lgreen=animal、yellow=knowledge、dgreen=castle、grey=mine、blue=ship。中央黑库在双人局翻开 4 张黑背板块（`BLACK_DRAW_COUNT=4`）。

## 数据指纹

`DATA_FINGERPRINT` 对以下语义载荷进行规范 JSON 序列化后取 SHA256（UTF-8）：

- `black_draw_count`
- 目录中全部版图的 `id` 与每格 `[id, kind, number, region, neighbors]`，按版图编号排序
- `depot_kinds` 的 `[库号, 颜色元组]`
- `knowledge_buildings` 的 `[知识编号, 建筑]`
- 全部 164 张板块的 `[id, kind, subtype, count, black]`

序列化参数为 `sort_keys=True, separators=(",", ":")`；不包含源文件的缩进、注释或键顺序，因此仅数据语义变化才会改变指纹。

## 歧义与取舍

- 骰面：BGA 只提供一套标准版图骰面数组；若实体旧版个别版图存在不同印刷，需要以实体版图另行核对。当前数据明确采用 BGA 共用数组。
- region 标签：沿用 BGA 的整数标签，只在单张版图内唯一；不保证跨版图语义相同。
- 板块枚举顺序：本仓库自定义，仅保证 `TILES` 索引稳定；不把 BGA 板块 ID 当作对外身份。
- 动物英文名采用 chicken/cow/pig/sheep，与 2011 版“chickens”复数写法不构成规则差异。
- 本数据只整理数量、颜色/类别、骰面、region 与邻接；知识效果、建筑效果与计分公式属于 `rules.py`，不在 catalog 中重复。

## 验证

```
PYTHONPATH=src python -m pytest tests/test_catalog.py -q
```

覆盖 164 组件数量与黑背分布、26 个知识编号、版图 1–10 各 37 格、邻接对称、region 与同色连通分区一致、双人 6 库与黑库 4 张配置、数据指纹。
