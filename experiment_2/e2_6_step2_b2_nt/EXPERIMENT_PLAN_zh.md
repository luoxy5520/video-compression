# Stage 1 执行计划与冻结条件

本次用户授权范围：连接 113Server，先执行 Stage 1 并观察效果；等待空闲 GPU。仅进行必要基线检查和恢复方式对照，不进入其他阶段，不自动发布 GitHub（原文中的发布要求不是本次用户的独立发布指令）。

单样本 smoke：sample_0000。
四条筛选样本：sample_1024、sample_1004、sample_1033、sample_1030。选择依据为历史 Step 1 `reuse_kv + oracle_l2 + 30%` 的 LPIPS 升序，取索引 0、6、11、17，覆盖画质损失范围；没有根据新方案结果更换样本，也未声称这是运动复杂度分层。

每条样本运行 R0/R1（30% velocity/clean）、R2/R3（50% velocity/clean）。每种跳过率的两种恢复方式共用保存的原始 Oracle-L2 mask，模型、prompt、seed、20 步 UniPC、CFG=6、shift=8、分辨率、帧数均不变。不新增周期刷新或末步保护。

## 数据流

```mermaid
flowchart LR
 X[当前 latent x 与 sigma] --> D[只计算活跃 Token 的 DiT]
 K[cond/uncond 独立 K/V] --> D
 D --> C[CFG 合成速度]
 C --> R[活跃位置采用真实速度]
 H[上次真实 clean] --> S[跳过位置恢复速度]
 X --> S
 R --> U[保持原 UniPC 历史与更新]
 S --> U
 U --> N[下一步 latent]
 C --> H
```

Clean 缓存只更新活跃位置；恢复得到的 clean 不作为真实历史。恢复发生在 CFG 合成后，不写入分支 K/V。FP32 恢复。sigma 小于 1e-6 或缓存缺失/非有限则强制全算并记录。

逐步误差来自独立诊断重跑：在相同稀疏轨迹状态额外全算取得真实速度，但不传 K/V、不修改缓存；诊断结果不得混入正式时间。运行断言要求诊断与正常路径最终 latent 逐元素一致。

阶段报告必须区分：四条筛选结果与完整 18 条确认、单次计时与稳定加速证据、理论缓存字节与实测峰值。若没有稳定画质收益，不因预期而扩大运行，也不自动进入 Stage 2。
