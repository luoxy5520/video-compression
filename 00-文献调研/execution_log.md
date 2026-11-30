# 执行记录

执行日期：2026-11-29，Asia/Shanghai。检索关键词、来源、纳排策略见01_search_log.md。单人范围调研，未实施双人独立筛选，未得到数据库全量检索数，不绘制伪PRISMA计数。

## 阅读与下载

原始任务从用户附件读取；只读列举现有项目Markdown，读取E2映射、科学总结、指标及部署JSON。下载24个arXiv ID，2个编号错误排除；22条元数据记录中含1条技能方法引用，因此研究论文21条。GNVC与GLVC的章节训练精读及5项指定资料的Q1–Q8见papers/reading_cards.md；其余筛读不是同等深度精读。

原文：GNVC v2全文/附录；GLVC v1 18页PDF；RT v2正文/附录；HEM正文；GLC/GVC-RT/ADE/硬件及缓存论文针对性检索。GLVC HTML 404、Web PDF过大，改本地下载后pypdf成功。OpenReview触发挑战页未绕过。GNVC CVPR补充PDF下载成功但文字导出出现surrogate编码错误；本轮以成功导出的arXiv v2为详细数值依据。

代码查阅：CompressAI v1.2.8 examples/train.py、entropy_models/entropy_models.py；Microsoft DCVC-family/DCVC-RT src/models/video_model.py、common_model.py、entropy_models.py、test_video.py；DCVC-HEM video_model.py。快照哈希见source_hashes.json。main链接可能变化，不能当固定commit；没有运行/编译作者codec。

## 命令与环境

- `pwd`、`rg --files`、`find .. -name AGENTS.md`、`rg E3`：检查文件与命名；未发现适用AGENTS.md。
- `git -C video-compression-e2 remote -v/status/log/ls-tree`：识别目标仓库，发现原有REPORT_zh.md未提交修改，未改动它。
- 系统只有`python3`，没有`python`、`pdftotext`和第三方Python库。
- `python3 -m venv /tmp/latent-survey-venv`；独立安装requests、beautifulsoup4、pypdf、matplotlib。初次受沙箱DNS限制，随后经升级网络权限完成；未修改模型环境。
- `scripts/fetch_sources.py`、`fetch_code.py`：抓取原始资料与元数据、访问失败记录。
- `scripts/build_report.py`：创建报告、数据库和BibTeX；`extract_evidence.py`：配置级指标、真实JSON均值和逐视频H264分布；`plot.py`：图表。
- 图形环境字体缓存不可写，Matplotlib自动使用临时目录，图表成功生成。使用英文轴标签，中文解释位于文档。

## 计算规则

真实bytes包括必要码流头；历史kbps=8B/(17/16)/1000。部署均值取JSON内5次样本算术平均，不跑模型，不标本轮L3。H264分布ratio=1−原始saving_fraction，汇总支持数、均值、中位、样本方差、最差与胜率；不外推。图6ms=1000/FPS标L4。其他论文不跨平台算加速、不数字化不可读RD点、不从参数推延时。

## 当前局限

没有模型复现实验、封存数据验证、统一跨论文RD原始点、DRAM/能耗实测；GNVC/GLVC作者完整代码不可得。基础记录有NR，不意味着全篇没有该指标。未达15–25篇同等深度精读；只对五项指定资料做详细卡片。没有获得精确PSNR损失0.1/0.5/1dB的统一收益曲线。引用中的论文结果属L1转录而非本轮实验。

本轮生成文件以file_manifest.json为准。整篇原文/第三方代码保留本地，不提交GitHub；仓库含来源与下载脚本以及自编报告/图/结构化提取值。所有旧实验源码、权重、码流保持原位。

## 尚待验证

标准硬编对照、完整Prompt→bytes、冷启动权重、decoder确定性、长视频误差、感知/运动/语义指标；各方向停止条件见13章。GitHub和本地交付状态见delivery_status.json。

后续补充：数据库增加CompressAI文档、Google VCU、GenVC原始官方记录，最终25条；其中23篇研究论文、1项软件资料和1项技能方法来源。88条配置级记录。图4已视觉检查，确认轴与图例、均值边界标注正确。

## 最终交付状态

独立稀疏克隆建立本地提交c682939（62个新增文件），目标远端默认分支codex/a2-final-handoff。push被自动审批拒绝，理由为本地实验结果/项目派生数据的具体外发授权尚未确认；未绕过，GitHub尚未发布。用户确认后才能继续推送。原实验checkout保持不变。

## 2026-11-30：完整文件上传授权

用户明确要求将本次调研生成的所有文件全部上传至luoxy5520/video-compression，允许新分支。本次新建codex/literature-survey-20261130，完整包含论文/代码快照、E2指标与部署计时，取消此前发布时的快照排除规则。旧审批阻塞为历史状态。仅上传调研目录，未添加原实验模型权重或其他未相关文件。

上传结果：2026-11-30通过GitHub官方SSH 443端口成功创建远端分支codex/literature-survey-20261130；124个文件全数跟踪，工作副本与调研源逐文件SHA256一致。首个完整文件提交e6eb0fb。22端口失败未改变上传内容。
