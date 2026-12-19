# DiT 后半程加速与生成式潜变量编解码融合框架 {#dit-codec-framework}

在 Wan2.1-T2V-1.3B 后半程（`k=10-20`）用 `reuse_kv` 跳过静态 Token，可同时拿到 **1.41x–1.90x 真实 GPU 加速**与**可喂给潜变量编解码器的 Skip/MV/Residual 先验**。

- Step 1 在 18 条开发集样本实测：30% 跳过达 PSNR-Y 26.05 dB、LPIPS 0.1695、DISTS 0.1166，后半程提速 1.41x。[](source:e26-report)
- 静态 Token 必须保留 KV 缓存（`reuse_kv`），不能直接从 Self-Attention 裁剪（`active_only` 会暴跌约 6 dB）。
- 同在 `reuse_kv` 下，`Oracle-L2` 相对 `Random` 净增 +2.28 dB PSNR-Y，LPIPS 降低 33%，DISTS 降低 35%。
- 发送端顺手吐出的三路先验可对称接入 `Transform + HEM + rANS`，接收端独立进程解码无需运行 DiT。

@answer scope="Wan2.1-1.3B · 18 条 dev 样本 · A100 FlashAttn-2"
@meta locale=zh-CN style=product
@source e26-report title="E2.6 Step 1 零训练上限探针实测报告" path=experiment_2/e2_6_token_skip_oracle_probe/REPORT_zh.md
@source e26-summary title="E2.6 Step 1 18 样本统计汇总" path=experiment_2/e2_6_token_skip_oracle_probe/results/summary.json
@source e25-report title="E2.5 中间潜变量与整步跳过基线报告" path=experiment_2/e2_5_intermediate_latent_probe/REPORT_zh.md

## 总体融合框架：发送端 DiT 加速如何喂给潜变量编解码器？ {#system-arch}

@architecture id=dit-gvc-arch title="DiT 后半程稀疏加速 + Transform/HEM/rANS 潜变量编解码闭环"
| dit_early | DiT 前半程 k=1..9 | backend |
| dit_late | DiT 后半程 reuse_kv | backend |
| kv_cache | 静态 KV 参考缓存 | database |
| three_heads | 三头信号提取 | messagebus |
| transform | 条件变换编码 g_a | backend |
| hem_rans | 混合熵模型 + rANS | backend |
| bitstream | 真实压缩码流 | external |
| dec_rans | 独立进程 rANS 解码 | backend |
| dec_synth | 条件合成 g_s + 记忆 | backend |
| vae_out | 冻结 VAE 视频重建 | frontend |
| dit_early > dit_late | 第9步全量初始化 | |
| dit_early > kv_cache | 写入全量 K/V | dashed |
| kv_cache > dit_late | 复用静态 K/V | emphasis |
| dit_late > three_heads | Skip/MV/Residual | emphasis |
| dit_late > transform | 终步潜变量 L_t | |
| three_heads > transform | MV对齐 + 量化步长 | emphasis |
| three_heads > hem_rans | Skip掩码 + 熵先验 | emphasis |
| transform > hem_rans | 量化符号 y_hat | |
| hem_rans > bitstream | 主码流 + 微型头 | emphasis |
| bitstream > dec_rans | 独立进程读取 | |
| dec_rans > dec_synth | 符号 + Skip/MV | |
| dec_synth > vae_out | 重建潜变量 L_hat | |

@steps id=arch-walkthrough
| st-early | DiT 前半程 k=1..9 | 全量计算 7800 个时空 Token，建立全局语义与第 9 步全量 KV 缓存。 | dit-gvc-arch | dit_early |
| st-late | DiT 后半程 reuse_kv | 静态 Token 跳过 Q/O、Cross-Attn、FFN 与 Head，只更新动态 Token 并复用静态 K/V。 | dit-gvc-arch | dit_late |
| st-heads | 三头信号提取 | 零额外重算，直接输出静态掩码 Skip、跨帧注意力位移 MV 与残差能量 Residual。 | dit-gvc-arch | three_heads |
| st-enc | 条件变换编码 g_a | 用 MV 对齐闭环时序记忆，用 Residual 调制空间量化步长，静止区置零。 | dit-gvc-arch | transform |
| st-ent | 混合熵模型 + rANS | 结合 Skip 掩码与对齐记忆预测均值方差，静态块跳过或坍缩至近 0 bit。 | dit-gvc-arch | hem_rans |
| st-dec | 独立进程 rANS 解码 | 接收端不运行 DiT，仅读微型头与 rANS 主码流即可重建潜变量并送入 VAE。 | dit-gvc-arch | dec_rans |

## Step 1 实测上限：30% / 50% 跳过的画质与真实 GPU 耗时 {#step1-results}

```mermaid title="18 条 dev 样本实测：PSNR-Y (dB，越高越好，FlashAttention-2 统一后端)"
xychart-beta
  x-axis ["30% active_only", "30% reuse_kv", "50% active_only", "50% reuse_kv"]
  y-axis "PSNR-Y (dB)" 15 --> 28
  bar "Oracle-L2" [19.89, 26.05, 18.12, 23.96]
  bar "Random" [20.76, 23.77, 19.12, 22.40]
```

```mermaid title="18 条 dev 样本实测：后半程 k=10..20 真实 A100 耗时 (ms，越低越好)"
xychart-beta
  x-axis ["Full (0%)", "30% reuse_kv", "30% active_only", "50% reuse_kv", "50% active_only"]
  y-axis "ms" 0 --> 7200
  bar "k=10..20 ms" [6635.8, 4692.9, 4234.8, 3488.9, 3004.4]
```

| 方案（18 样本均值） | PSNR-Y (dB) | LPIPS | DISTS | 后半程 ms | 后半程加速 | 端到端加速 |
| --- | --- | --- | --- | --- | --- | --- |
| Full 20 步基线 | 参考真值 | 0.0000 | 0.0000 | 6635.8 | 1.00x | 1.00x |
| E2.5 整步跳过 14 步 | 23.93 | 0.3215 {caution:感知退化} | 未测 | 约 10575（旧后端） | — | 1.43x |
| 30% Oracle-L2 + active_only | 19.89 {bad:背景丢失} | 0.4566 | 0.2573 | 4234.8 | 1.57x | 1.24x |
| 30% Random + reuse_kv | 23.77 | 0.2531 | 0.1802 | 4640.8 | 1.43x | 1.19x |
| 30% Oracle-L2 + reuse_kv | 26.05 {good:+2.28 dB vs Random} | 0.1695 {good:降 33%} | 0.1166 {good:降 35%} | 4692.9 | 1.41x | 1.18x |
| 50% Random + reuse_kv | 22.40 | 0.3493 | 0.2322 | 3451.4 | 1.92x | 1.35x |
| 50% Oracle-L2 + reuse_kv | 23.96 {good:+1.56 dB vs Random} | 0.2721 | 0.1714 | 3488.9 | 1.90x {good:接近翻倍} | 1.33x |

## 肉眼实拍对比：为什么必须用 reuse_kv + 动态路由？ {#visual-proof}

@image id=vis-1031 path=sample_1031_frame09_grid6.png alt="sample_1031 第9帧六宫格对比" caption="sample_1031（人物在石柱顶端活动）第 9 帧实拍对比：上排为 Full / 30% Oracle-L2 reuse_kv / 30% Random reuse_kv；下排为 30% Oracle-L2 active_only / 50% Oracle-L2 reuse_kv / 50% Random reuse_kv。"

@callout level=note title="肉眼可见的三条物理规律"
| 左下角 `active_only` 踢除静态背景 K/V 后，天空与草地立刻出现大片彩色块状崩塌。 |
| 上中与下中 `Oracle-L2 + reuse_kv` 完整保住了人物举起的手臂与远景铁丝网轮廓。 |
| 右列 `Random + reuse_kv` 因随机漏算运动前景，人物手臂明显糊成模糊团块。 |

## 三头先验如何对称落位到 Transform + HEM + rANS？ {#three-heads-mapping}

| DiT 后半程信号 | 码流头开销 | 前半段（Transform 变换） | 后半段（HEM + rANS 熵编码） | 解码需 DiT？ |
| --- | --- | --- | --- | --- |
| Skip 静态掩码（5×30×52） | 0.1–0.3 KB {good:占比低于 0.15%} | 静态位置量化符号置零，由对齐记忆重建 | rANS 直接跳过静态符号或压低方差 | 否 {good:对称} |
| MV 跨帧位移（3D Attn） | 0.5–2.0 KB | Warp 闭环时序记忆，替代独立光流网 | 对齐后时序上下文直接输入 HEM | 否 {good:对称} |
| Residual 感知能量图 | 0–0.2 KB | 调制空间多粒度量化步长（动态细、静态粗） | 静态区粗量化归零，rANS 码长坍缩 | 否 {good:对称} |

## 阶段进展与下一步验证清单 {#roadmap}

- [x] Step 1（已完成）：18 条 dev 样本零训练 Oracle 探针，锁定 `reuse_kv` 架构与 1.41x–1.90x 真实 GPU 加速上限。
- [ ] Step 2（在线路由）：用上一步速度残差与帧间潜变量差替代离线 Oracle，并加入每 3–4 步全量 KV 刷新压低 50% 跳过 LPIPS。
- [ ] Step 3（码流闭环）：将 Skip 掩码与 Residual 量化步长接入 E2 `Transform + HEM + rANS`，实测独立进程解码与同码率 RD 增益。
- [ ] Step 4（MV 融合）：提取 DiT 中后层 3D Self-Attention 跨帧位移，对比无 MV 与独立光流方案在 4× 时间下采样潜变量上的码率收益。
