# E2.3 续跑执行记录

2026-12-03，Asia/Shanghai。已恢复113Server并读取上一轮最终报告与门禁；25个旧正式配置不重复训练。初次rsync受本地网络沙箱限制，按既有授权使用SSH网络权限后增量同步成功。

基础选择为I3 A0_10k_l16，依据见resume_baseline_selection.md。旧G1仍作为结构/训练诊断，不再无限阻塞独立机制实验。

已完成首批正式概率对照：R0、R1_A、R2、R3_A。R3_A在18/18开发视频上保持重建完全不变，平均真实总字节相对R0减少15.215%，视频bootstrap 95% CI为8.759%–21.188%；相对容量匹配的R1_A减少22.018%，CI为17.014%–27.074%。这些是10k I3基础上的新结果，不能与旧2k符号的23.327%直接计算保留比例。

R0/R1首次全视频审计因浮点正负零的字节哈希差异停止；主/超符号及CDF相同。规范化零值后重跑审计，保留已训练权重与失败日志，没有降低非零数值的审计要求。

正在执行：R1/R3/R4/R5的冻结概率与联合微调；随后执行共享DC/Switch、可学习Memory的detach/BPTT2/5、长训练及HEM。各长训练保存主/辅助优化器、CPU/CUDA/Python RNG、全局步数与曲线，支持续训。

真实命令与起始时间：logs/resume/*.log首行。新原始配置、曲线与逐视频码流元数据：metrics/resume_details；即时汇总与配对比较：metrics/resume_summary.json、resume_comparison.json。模型/码流/独立解码张量位于远端artifacts/resume。

最终独立测试、VAE-aware训练及Profiling尚未验收。各阶段结果以机器可读进度与后续报告更新为准，不将已排队的任务写成已完成。
