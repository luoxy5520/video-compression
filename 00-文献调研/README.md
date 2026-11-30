# 生成式视频压缩与 DiT 生成压缩协同加速调研

检索日期：2026-11-29（Asia/Shanghai）。本报告为单人、证据导向的范围调研，不宣称为穷尽式系统综述。保留原文快照、代码快照、结构化证据和绘图脚本；没有训练大型模型，没有修改已有实验。

先读 [结论](00_executive_summary.md)，再读 [E2 启示](12_experiment_2_implications.md)、[实验方案](13_future_experiment_design.md) 和 [研究优先级](14_research_gap_and_recommendation.md)。文献逐篇卡片见 [papers/reading_cards.md](papers/reading_cards.md)。

- 文献数据库：literature_matrix.csv；不同配置指标：metrics_long.csv；逐条证据：evidence_index.csv。
- 原文及代码：papers/；访问状态：source_manifest.json、code_source_manifest.json。
- 图：figures/；部分缺少可比原始曲线的要求图改为证据覆盖图，不生成虚构 RD 点。
- 复现：独立 Python 环境安装 requests beautifulsoup4 pypdf matplotlib；运行 scripts/fetch_sources.py、scripts/fetch_code.py、scripts/build_report.py、scripts/plot.py。

NR 表示本轮查阅材料未获得该数据，不等于作者从未测量。L1 论文报告；L2 官方代码实测（本轮无新增）；L3 本轮实际复现（无模型复现实验）；L4 公开数据再计算；L5 假设/理论；项目历史实测另用 LOCAL，避免冒称本轮 L3。官方源码检查不是 L2 性能实测。

论文全文、作者代码仅用于证据核验，保留原许可证和原文链接；根据用户2026-11-30明确授权，上传本次生成及下载的全部调研文件，包括原文、代码快照与本地E2证据；保留原始来源，第三方资料权利归原作者。

## 图表

[十张图与使用边界](figures/README.md)。

完整来源含21篇研究论文及1项方法技能记录；重点精读五项指定材料，其他为机制筛读，不宣称达到15–25篇同等精读深度。

技能方法来源：Kassis 等，Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents，2026，[arXiv:2609.00065](https://arxiv.org/abs/2609.00065)。作者元数据已从原始页面核验。

新增官方软件/部署/GenVC记录后数据库共25条：23篇研究论文、1项软件资料、1项技能方法来源。可直接阅读[完整调研报告](完整调研报告.md)。
