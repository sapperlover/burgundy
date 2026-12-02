# 运行入口

`PYTHONPATH=src python scripts/random_selfplay.py --games 4 --seed 0` 使用独立策略随机源为双方选择起始城堡并完成有限对局。`--board 6` 固定双方的版图，`--random-board` 为每局抽一张双方共用的版图，`--replay runtime/example.json` 保存单局可验证回放。参数与训练接口见 `docs/guides/usage_zh-CN.md`。
