# E2.5（阶段 A）实验执行计划：DiT 中间去噪步洁净预测 $\hat{x}_0^{(k)}$ 可压缩性与自适应跳步零训练探针

## 0. 实验定位与执行纪律

本实验作为 `video-compression-e2` 的独立探索分支，位于独立目录：

- 本地与服务器路径：`experiment_2/e2_5_intermediate_latent_probe/`（113Server：`/home/luoxiangyu/video-compression-e2/experiment_2/e2_5_intermediate_latent_probe/`）

### 硬性约束（与 E0–E2.4 保持一致）
1. **零训练、零权重改动**：原 Wan2.1-T2V-1.3B DiT、原 Wan2.1 3D VAE 以及历史 E2 Codec 权重全程冻结，仅做前向推理与探针测量。
2. **不污染历史产物**：不修改、不覆盖任何历史 E0–E2.4 代码、checkpoint、码流或报告；不触碰封存的 `test` 数据集。
3. **真实码流口径**：所有码率评测必须走真实编码、码流落盘与独立解码（LVC1 / CompressAI rANS），禁止用理论熵或未压缩张量字节替代实际码率。
4. **服务保护**：113Server 上已有常驻 `sgl_diffusion` 服务（每卡约占 8GB 显存），禁止终止或干扰；正式计时需与训练/评价任务互斥。

---

## 1. 核心研究问题

在当前 E2.3/E2.4 仅压缩最终去噪步 $x_0$（第 20 步 Final Latent）的框架外，本阶段用最低成本验证四个核心科学假设：

1. **Q1（语义收敛点与 $\Delta_k$ 曲线）**：在 Wan2.1 的 20 步 UniPC 轨迹中，洁净预测 $\hat{x}_0^{(k)}$ 在第几步语义结构与运动轨迹基本定型？步间变化率 $\Delta_k$ 是否存在明显平台期？
2. **Q2（中间步可压缩性与时空冗余）**：在相同量化精度下，压缩中间步 $\hat{x}_0^{(k)}$ 相比压缩最终 $x_0$（$k=20$）能否显著减少真实字节数？其帧间时间相关性（`temporal_corr`）是否高于 $x_0$？
3. **Q3（基于相似性的跳步 vs 随机跳步）**：在相同有效去噪步数下，按最小 $\Delta_k$ 自适应跳过冗余步（复用上一步速度场/预测）是否显著优于随机跳步？
4. **Q4（端云切分：中间步压缩 + 接收端少步感知补全）**：发送端在第 $k_s$ 步提前截断去噪、仅压缩传输 $\hat{x}_0^{(k_s)}$，接收端解码出有损 $\tilde{x}_0^{(k_s)}$ 后通过冻结 Wan DiT 补跑少量步数（如 2 步或 4 步）重建高频感知细节——在**相同真实码率**下，其感知质量（LPIPS / DISTS）与保真度（PSNR-Y / SSIM）能否超过“直接压缩第 20 步 Final Latent”？

---

## 2. 数学定义与探针提取机制

Wan2.1 采用 Flow Matching（Rectified Flow）前向插值：
$$z_t = (1 - \sigma_t) x_0 + \sigma_t \epsilon, \quad \sigma_t \in [0, 1]$$

在第 $k \in \{1, \dots, 20\}$ 个去噪步（对应噪声水平 $\sigma_{t_k}$），DiT 输出 CFG 后的速度场预测 $v_\theta(z_{t_k}, t_k)$。无需任何新模型，解析计算当前步的一步洁净预测：
$$\hat{x}_0^{(k)} = z_{t_k} - \sigma_{t_k} \cdot v_\theta(z_{t_k}, t_k)$$

定义以下探针统计量：
- **步间相对变化率（候选跳步/Early-Exit 指标）**：
  $$\Delta_k = \frac{\|\hat{x}_0^{(k)} - \hat{x}_0^{(k-1)}\|_2}{\|\hat{x}_0^{(k)}\|_2 + 10^{-8}}, \quad s_k = \cos\big(\hat{x}_0^{(k)}, \hat{x}_0^{(k-1)}\big)$$
- **空间高频能量占比**：对每个时间片与通道做 2D FFT，计算高频区域（径向频率大于 Nyquist 一半）能量占总能量的比例 $E_{\text{high}}^{(k)}$。
- **帧间时间相关性**：5 个时间片相邻切片 $(t, t+1)$ 的 Pearson 相关系数均值 `temporal_corr`。
- **接收端重加噪续跑公式**：接收端解码得到有损重建 $\tilde{x}_0^{(k_s)}$ 后，构造第 $k_s$ 步含噪状态：
  $$\tilde{z}_{t_{k_s}} = (1 - \sigma_{t_{k_s}}) \tilde{x}_0^{(k_s)} + \sigma_{t_{k_s}} \epsilon_{\text{recv}}$$
  再从 $\sigma_{t_{k_s}} \to 0$ 调用冻结 Wan DiT 跑剩余步或压缩后的少步调度表（2 步 / 4 步）。

---

## 3. 数据划分与硬件配置

- **模型与采样配置**（严格对齐 `reports/final_report.md`）：
  - Wan2.1-T2V-1.3B，`/mnt/data_hdd/models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth`
  - UniPC 20 步、17 帧、16 fps、832×480、latent shape `1×16×5×60×104`（BCTHW）
- **两阶段样本规模**（均取自 `experiment_2/dataset_manifest.json` 的 18 条 `historical_development`）：
  1. **快筛子集（6 条，覆盖全部 6 类场景与运动模式）**：
     - `sample_0000`（seed 101，静态茶杯）
     - `sample_0020`（seed 101，骑行者树后遮挡重现）
     - `sample_1004`（seed 701，红玩具车横向局部运动）
     - `sample_1024`（seed 701，节拍器周期摆动）
     - `sample_1028`（seed 701，滑冰者石柱遮挡重现）
     - `sample_1032`（seed 701，镜头缓慢左移全局运动）
  2. **全量开发集确认（18 条）**：快筛子集出现清晰规律后，扩展至全部 18 条历史开发集以统计均值与 95% bootstrap CI。

---

## 4. 分阶段实验矩阵

### P0：基线复现门禁与轨迹导出（Gate 0）
- **任务**：使用 `dataset_manifest.json` 中的原始 `prompt` 与 `seed` 重跑 Wan2.1 20 步 UniPC。
- **验收门禁（Gate 0）**：
  - 第 20 步输出的 `final_latent` 与磁盘已有 `final_latent.pt` 核验一致（记录最大绝对误差与 PSNR-Y 差值；若存在 PyTorch/CUDA 确定性微小差异，明确记录误差上限并以本次重跑的 $k=20$ 输出作为同一采样轨迹的严格自洽参考，同时报告与历史 `final_latent.pt` 的差异）。
- **保存产物**：每条视频在 $k \in \{1, 2, \dots, 20\}$ 全步计算并记录标量统计量（$\Delta_k, s_k, E_{\text{high}}^{(k)}, \text{temporal\_corr}$）；在关键节点 $k \in \{4, 6, 8, 10, 12, 14, 16, 20\}$ 落盘保存 $\hat{x}_0^{(k)}$（FP16/FP32，评估完大张量可按需清理仅留统计与代表样本）及对应的 $\sigma_{t_k}$。

### P1：语义收敛与时空冗余分析（回答 Q1）
- 对 $k \in \{4, 6, 8, 10, 12, 14, 16, 20\}$：
  1. 绘制 $\Delta_k$ 变化曲线、余弦相似度 $s_k$ 曲线、高频能量 $E_{\text{high}}^{(k)}$ 曲线与 `temporal_corr` 曲线（按静态/局部运动/遮挡/全局平移分组）。
  2. 将各步 $\hat{x}_0^{(k)}$ 直接送入冻结 Wan VAE 解码为视频，相对 $k=20$ 参考视频计算 **PSNR-Y、PSNR-RGB、SSIM、LPIPS**，并导出抽帧拼图（第 1、9、17 帧）用于肉眼检查语义成型步。

### P2：中间步 $\hat{x}_0^{(k)}$ 真实码流评测（回答 Q2）
对 $k \in \{6, 8, 10, 12, 16, 20\}$ 的 $\hat{x}_0^{(k)}$，运行两套零训练现有编码器并记录真实落盘 Bytes 与重建 Latent MSE：

| 编码器 | 配置 | 目的 |
|---|---|---|
| `LVC1`（`codec/lvc.py`） | 均匀对称量化 `INT4` / `INT5` / `INT6` + `zstd`（`temporal='none'` 与 `temporal='closed_loop'` 对照） | 无分布偏移的纯净可压缩性基准；检验中间步时序差分是否比终步更省码 |
| 历史冻结 E2 Codec | 选用已有正式检查点（如 E2.1 P3 中码率 / I3）直接推理并真实 rANS 编码 | 观察在 $x_0$ 上训练的神经 Codec 直接迁移到 $\hat{x}_0^{(k)}$ 的码率变化与分布偏移 |

- **核心产出**：同位宽（如 INT4/INT5）下，`Bytes(k) / Bytes(20)` 随步数 $k$ 的变化曲线；对比 `closed_loop` 时序差分在中间步 vs 终步的净省码率。

### P3：去噪步 $K$ 轴跳步对照（回答 Q3）
在**不压缩**条件下，固定总有效 DiT 前向次数（例如从 20 步压缩到 **14 步**、**12 步**，即跳过 6 步 / 8 步），对比三种跳步策略（始终保留首步 $k=1$ 与末步 $k=20$）：

| 策略 ID | 跳步规则 | 说明 |
|---|---|---|
| `S_full` | 不跳（20 步） | 上限参考 |
| `S_rand` | 在 $k \in [2, 19]$ 中随机跳过 $m$ 步（3 个固定随机种子取均值） | 随机跳步对照；被跳步复用上一步速度场 $v_\theta$ |
| `S_delta` | 按 P1 测得的 $\Delta_k$ 从小到大跳过变化最小的 $m$ 步（复用上一步 $v_\theta$） | 基于步间相似性的自适应跳步 |
| `S_regrid` | 直接将 UniPC 调度器设为 $20-m$ 步均匀重网格采样 | 强基线对照，区分“复用缓存”与“单纯减少采样步数” |

- **指标**：相对 `S_full` 的 Latent MSE、PSNR-Y、SSIM、LPIPS 以及实测 DiT 推理耗时（ms）。

### P4：中间步压缩 + 接收端少步感知补全（回答 Q4，核心验证）
基于 P1/P2 结果选出 2~3 个最有潜力的切分步（预设候选 $k_s \in \{8, 10, 12\}$），测试完整端云切分链路：

1. **压缩配置**：取 `LVC1 INT4` 与 `LVC1 INT5`（以及若 P2 表现正常，则加一组冻结 E2 Codec）。
2. **接收端重构与续跑对照表**：

| 对照组 | 输入 | 噪声 $\epsilon_{\text{recv}}$ | 接收端 DiT 步数 | 目的 |
|---|---|---|---|---|
| `B_final` | 压缩第 20 步 $x_0$ | 无 | 0 步 | **核心对比基线**（当前 E2 方案） |
| `R0_direct` | 压缩重建 $\tilde{x}_0^{(k_s)}$ | 无 | 0 步（直出 VAE） | 验证不补感知时的画质下限 |
| `R1_clean_skip` | **未压缩** $\hat{x}_0^{(k_s)}$ | 独立噪声 / 共享 seed | 2 步 / 4 步 / 全剩余步 | 剥离跳步本身误差与压缩量化误差 |
| `R2_indep` | 压缩重建 $\tilde{x}_0^{(k_s)}$ | 接收端独立随机噪声 | 2 步 / 4 步 / 全剩余步 | 零同步开销的真实部署形态 |
| `R2_sync` | 压缩重建 $\tilde{x}_0^{(k_s)}$ | 共享初始 seed（+4B） | 2 步 / 4 步 / 全剩余步 | 测噪声对齐理想上限 |

- **核心图件**：将 `B_final` 与 `R2_indep` / `R2_sync` 画在同一张 **Bytes–LPIPS** 与 **Bytes–PSNR-Y** 图上，同时标注发送端节省的 DiT 步数（如 `k_s=10` 省 50% 发送端 DiT 算力）与接收端开销。

---

## 5. 目录与产物规范

```text
experiment_2/e2_5_intermediate_latent_probe/
├── EXPERIMENT_PLAN.md          # 本执行计划
├── scripts/
│   ├── p0_export_trajectory.py # 复现校验 + 导出中间 x0_hat 与标量统计
│   ├── p1_analyze_curves.py    # 绘制 Δ_k、高频能量、temporal_corr 与直出质量曲线
│   ├── p2_rate_probe.py        # LVC1 & 冻结 E2 Codec 真实码流评测
│   ├── p3_skip_benchmark.py    # 随机跳步 vs 最小 Δ_k 自适应跳步 vs 重网格对照
│   └── p4_split_refine.py      # 中间步压缩 + 接收端重加噪少步感知补全评测
├── results/
│   ├── gate0_repro.json        # 基线复现误差记录
│   ├── p1_trajectory_stats.csv # 全步数标量统计
│   ├── p2_rate_probe.csv       # 真实落盘 Bytes 与重建误差
│   ├── p3_skip_benchmark.csv   # 跳步对比数据
│   └── p4_split_refine.csv     # 端云切分 Rate-LPIPS/PSNR 汇总
├── figures/                    # 自动生成的矢量/PNG 曲线与抽帧对比图
├── logs/                       # 完整执行日志
└── REPORT_zh.md                # 阶段 A 实测报告与 Go/No-Go 结论
```

---

## 6. 阶段 A 决策门禁（Go / No-Go 标准）

所有实测结果（包括负向结果）必须完整保留，按以下标准决定是否立项进入阶段 B（训练中间步 GLVC Codec + 轻量接收端 Refiner）：

1. **强通过（立项阶段 B）**：
   - 在至少一个中间切分步 $k_s \in [8, 12]$ 上，同量化精度真实码率相对 $k=20$ 下降 $\ge 15\%$；
   - 且在 P4 中，同码率下 `R2`（接收端 2~4 步补全）的 **LPIPS 明显优于 `B_final`**，同时无明显语义漂移或伪影。
2. **条件通过（先补接收端抗量化 Refiner）**：
   - P2 确认中间步码率显著下降（$\ge 15\%$），P4 的无压缩对照 `R1_clean_skip` 画质良好，但加入量化后的 `R2` 出现伪影——说明核心瓶颈是冻结 DiT 对量化误差敏感，阶段 B 重点应为接收端训练抗量化轻量 LoRA/Refiner。
3. **止损（不推进中间步耦合，聚焦 E2.4）**：
   - P2 显示中间步 $\hat{x}_0^{(k)}$ 相比 $x_0$ 真实码率下降不足 $5\%$，且 P3 自适应跳步相对直接减少 UniPC 步数（`S_regrid`）无明显优势——说明 Wan2.1 在中间步并无额外压缩红利，资源应完全回归 E2.4 的 Final Latent 表征扩容与 VAE 适配。
