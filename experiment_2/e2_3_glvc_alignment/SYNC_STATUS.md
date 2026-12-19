# 同步状态（2026-12-03已恢复）

113Server连接及上一轮最终结果同步已恢复。已读取完整10k结果、核对25个正式模型和smoke的原始checkpoint哈希，恢复门禁通过。续跑中的新结果见RESUME_REPORT.md、resume_baseline_selection.md以及metrics/resume_summary.json。

为稳定增量同步，本轮使用单个复用的SSH控制连接。新训练均在远端nohup中执行，命令、权重、主/辅助优化器及RNG状态落盘；不依赖SSH会话存活。

## 以下是2026-12-02历史故障记录，已不代表当前同步状态

2026-12-02，Asia/Shanghai。

最后成功读取113Server的时间：22:21:55。远端 `metrics/finish_pipeline.json` 为 `complete_current_scope`（完成时间22:19:44），对应的SSH收尾进程正常退出0。

远端正式报告：
`/home/luoxiangyu/video-compression-e2/experiment_2/e2_3_glvc_alignment/REPORT_zh.md`

当前本地REPORT_zh.md、metrics与figures来自较早同步，是中间快照，**不是远端最终汇总**。此后多个SSH/SCP/rsync新连接均返回：`Connection closed by 10.20.0.113 port 20028`，退出255。未能取得远端最终报告内容；不能伪造其最终10k均值。

已执行的配置范围：A0–A6量化/结构控制，I3七个2k lambda点、G1五个2k lambda点、G1学习率对照、四个I3迁移对照、I3/G1各10k中期训练，合计25个正式配置、66,000个优化步骤；另有100步smoke及4×18固定符号对照。训练预算对照前2k状态精确一致。最后成功读到G1训练已完成10000步，耗时528.750秒。

收尾脚本依次执行：新增模型像素评价、每模型18视频的主/超符号及CDF精确审计、模块梯度诊断、RD汇总、图表、元数据归档、中文报告。流水线成功状态说明这些脚本均返回成功；最终门禁JSON的具体内容仍待重新同步确认。

已完整读取且不依赖最终10k汇总的结果：固定相同整数符号，上一片概率参考相对无历史模型平均总字节减少23.327%，95%视频级bootstrap区间17.243%–29.601%，18/18视频；递归EMA诊断没有优于上一片参考。它们不是GLVC神经Memory实验。Hyper输入一致性修复前结果单独保留，不应纳入最终解释。

完整E2.3尚未完成：神经GLVC Memory、HEM、VAE-aware训练、独立测试、长序列及体系结构profiling没有执行。当前基础门禁诊断不能冒充完整实验验收。

连接恢复后的同步命令（在当前工作目录执行）：

```sh
rsync -az --exclude artifacts --exclude checkpoints 113Server:/home/luoxiangyu/video-compression-e2/experiment_2/e2_3_glvc_alignment/ video-compression-e2/experiment_2/e2_3_glvc_alignment/
```

大型权重和真实码流保留在服务器artifacts。重新同步前可先读取远端metrics/gates.json和REPORT_zh.md确认状态。
