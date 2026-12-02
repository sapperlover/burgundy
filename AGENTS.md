# 仓库工作约定

- 中文沟通。从 README.md → docs/index.md 导航到相关文件，避免通读整个仓库。
- 范围：以 BGA 第 27 赛季双人竞技场为对照，采用初版玩法。双方每局使用同一张版图，竞技场开局各自选择起始城堡格。规则依据 docs/rules_zh-CN.md，版图范围与编号见 docs/specs/catalog_zh-CN.md，接口见 docs/specs/engine_contract_zh-CN.md。
- src/burgundy/ 是独立编写的 Python 参考引擎。docs/references/ 是只读参考资料，含原始 BGA 文件及其许可证；不依赖、搬用其实现或美术，不复刻原文。
- 数据事实与执行逻辑分离；游戏执行路径不做全局不变量扫描，不重复生成合法动作。仅在边界按需校验。正确性主要由测试承担。
- 常用验证：`python -m pytest`；从仓库直接运行脚本时设置 `PYTHONPATH=src`。仅执行受影响回归和有限完整对局，不启动训练、重型性能测试或大参数矩阵。
- 规则语义或存档/动作格式变化时更新 identity.py 的 ruleset/schema，数据语义变化会改变规范指纹；不静默续用旧记录。
- 变更接口、规则或数据时同步对应契约与测试；总览用于导航，不能代替实现或验证证据。
- 保留已有工作与用户进程；未经明确要求不提交、推送、删除原始资料。
- 委派使用 OpenCode 的 dispatch_codex，保存 runId 后通过 wait_run 等待交付。交接写明目录、修改边界、接口和最小验收；不持续检查常规进度。父 Agent 负责设计、语义审查与验收，子 Agent 负责实现、自测和常规异常处理。
