# 文档导航

只阅读与任务相关的入口；以下是现行文档，原始资料不是项目实现说明。

| 任务 | 先读 | 再看 |
| --- | --- | --- |
| 了解范围与执行约定 | [README](../README.md)、[AGENTS](../AGENTS.md) | [使用指南](guides/usage_zh-CN.md) |
| 修改规则与计分 | [规则规范](rules_zh-CN.md) | [规则核对](specs/rule_audit_zh-CN.md)、`src/burgundy/rules.py`、`engine.py` |
| 修改组件与版图 | [规范数据](specs/catalog_zh-CN.md) | `src/burgundy/catalog.py`、`data/` |
| 接入策略、搜索或训练 | [引擎契约](specs/engine_contract_zh-CN.md) | `observation.py`、`env.py`、`model.py` |
| 运行 AI 训练或评测 | [AI 训练指南](guides/ai_training_zh-CN.md) | `src/burgundy/ai/` |
| 保存、恢复与回放 | [使用指南](guides/usage_zh-CN.md) | `serialization.py`、`replay.py` |
| 判断当前验证范围 | [验证记录](reports/engine_validation_zh-CN.md) | 对应 `tests/` |
| 查原始规则 | [参考资料说明](references/README.md) | PDF 对应页、BGA 初版分支 |

