# Stage 1 运行状态

2026-12-12：已完成，停在阶段验收点。

- 首次 smoke 零跳过检查失败，保留失败记录；修正版本通过。
- sample_0000 smoke 四组完成。
- 固定四条开发样本的 R0/R1/R2/R3 全部完成（16组），Gate-0 全部通过。
- Clean 恢复未表现出稳定画质收益，不扩展18条确认，不启动Stage 2–4。
- 已生成 STAGE1_CLEAN_RECOVERY_zh.md、逐样本/逐步指标、10000次配对Bootstrap区间、误差图、两条代表样本视频/帧对照。
- 未训练、未修改权重、未使用封存测试集、未推送GitHub。

服务器根目录 `/home/luoxiangyu/video-compression-e2/experiment_2/e2_6_step2_b2_nt`。
运行结果 `results/smoke_v2`、`results/tier1_gpu0`、`results/tier1_gpu1`；日志位于 `logs/`。全部进程完成，当前没有本实验GPU任务。
完整18条确认和Stage 2均尚未执行。

后续执行记录：Stage 2、3、4 四样本筛选与重复计时已完成，分别保存 40、24、72 条记录。选择 P3 + H2，固定稀疏步跳过率 15%。完整 18 条开发集确认复用 4 条筛选视频，对其余 14 条重新运行；服务器调度脚本 scripts/confirm.py 等待空闲 GPU。最终汇总文件为 followup/development18.json 与 DEVELOPMENT18_zh.md。
