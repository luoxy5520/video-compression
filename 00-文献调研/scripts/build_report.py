from pathlib import Path
import csv,json,shutil,hashlib,statistics,re
R=Path(__file__).resolve().parents[1]; P=R/'papers'; project=R.parent/'video-compression-e2'; src=project/'experiment_2/training_diagnosis'
def write(n,t): (R/n).write_text(t.strip()+'\n')
def table_csv(n,rows,fields=None):
 with (R/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
base='https://arxiv.org/abs/'
write('README.md','''# 生成式视频压缩与 DiT 生成压缩协同加速调研

检索日期：2026-11-29（Asia/Shanghai）。本报告为单人、证据导向的范围调研，不宣称为穷尽式系统综述。保留原文快照、代码快照、结构化证据和绘图脚本；没有训练大型模型，没有修改已有实验。

先读 [结论](00_executive_summary.md)，再读 [E2 启示](12_experiment_2_implications.md)、[实验方案](13_future_experiment_design.md) 和 [研究优先级](14_research_gap_and_recommendation.md)。文献逐篇卡片见 [papers/reading_cards.md](papers/reading_cards.md)。

- 文献数据库：literature_matrix.csv；不同配置指标：metrics_long.csv；逐条证据：evidence_index.csv。
- 原文及代码：papers/；访问状态：source_manifest.json、code_source_manifest.json。
- 图：figures/；部分缺少可比原始曲线的要求图改为证据覆盖图，不生成虚构 RD 点。
- 复现：独立 Python 环境安装 requests beautifulsoup4 pypdf matplotlib；运行 scripts/fetch_sources.py、scripts/fetch_code.py、scripts/build_report.py、scripts/plot.py。

NR 表示本轮查阅材料未获得该数据，不等于作者从未测量。L1 论文报告；L2 官方代码实测（本轮无新增）；L3 本轮实际复现（无模型复现实验）；L4 公开数据再计算；L5 假设/理论；项目历史实测另用 LOCAL，避免冒称本轮 L3。官方源码检查不是 L2 性能实测。

论文全文、作者代码仅用于证据核验，保留原许可证和原文链接；发布仓库不分发下载的整篇论文及第三方代码，提供提取脚本和来源索引。''')
write('00_executive_summary.md','''# 先给结论

1. **核心优势主要是超低码率下的感知重建，不是普遍加速。** GNVC-VD、GLVC 用生成先验恢复纹理；纹理真实感并不意味着逐像素还原。GNVC-VD 在 A800、1080p 的编/解码分别为 153/1557 ms 每帧，GLVC 在 A100 为 194/306 ms；二者平台不同，不能算相对加速比。[GNVC v2 附录 C.3 表7](https://arxiv.org/html/2512.05016v2)、[GLVC 附录 A.5 表3](https://arxiv.org/abs/2510.09987)。
2. **实际速度必须分路线。** DCVC-RT 通过减少操作调度、显式运动模块及高分辨率中间特征，在 A100 上报告 1080p 125.2/112.8 fps；2026 年 GVC-RT 报告 123.1/55.1 fps，说明生成式 codec 也有实时路线，但后者使用 LFQ tokenizer 路线，不能直接套到 Wan final latent。[DCVC-RT](https://arxiv.org/abs/2502.20762)、[GVC-RT](https://arxiv.org/abs/2608.04891)。
3. **已有明确模块计时的是 DCVC-RT。** A100、1080p：analysis 1.4、synthesis 1.4、feature extractor 2.4、entropy model 2.4、reconstruction 2.2 ms；存在跳过和重叠，不能求和充当端到端。GNVC/GLVC 只有整体时间，不能把参数量比例当延时比例。
4. **商业部署证据有限。** Google VCU 有规模部署证据，但属于标准视频转码硬件；NVIDIA Maxine 有产品 SDK/NIM 文档，但这些不能证明通用 DiT latent 自定义码流已商业部署。GNVC、GLVC、DCVC 论文和开源仓库属于研究/原型证据。详见 09。
5. **不能给出跨论文统一的“比 H.264 节省多少”。** 指定论文大量使用 VTM/HM 而非 x264。项目历史开发集可回答局部情况：P3 中码率 2000 步相对 H.264 的逐视频等 PSNR 字节比均值 2.243、中位数 0.986，9/18 视频更小；不能据此说全面胜过 H.264。数据与局限见 07，未计算新的 BD-rate。
6. **四类精度要分开。** 任务原文列 A、B、D，遗漏 C，本报告将 C 明确定义为生成计算预算（去噪步/Token）。DCVC-RT FP16→INT16 是确定性需求，A100 反而更慢；不支持“位宽降低一定加速”。固定损失 0.1/0.5/1 dB 的收益曲线仍缺失。
7. **直接复用已有 latent 可以缩短发送端。** 必要条件是 latent codec+熵编码+搬运低于 VAE decode+标准编码+搬运；没有实际发生的 VAE Encoder 不能计入节省。项目两个历史例子发送端约快 4.82/4.98 倍，但两端总耗时从 1.727/1.783 s 增至 1.912/1.898 s。未包含 Text/DiT 与网络，不是完整生成加速。
8. **压缩目标反向优化 DiT 有研究价值，但本次证据尚不能确认实际收益。** ADE-GVC 已按压缩 latent 自适应选择接收端去噪入口；这不是生成端少做 DiT 步数的验证。TeaCache、FasterCache 已验证跨步复用，尚需测最终真实码流的 RD 与延时。
9. **E2 可直接使用：** CompressAI 的主/辅助优化及真实 CDF/码流流程；HEM 的可解码历史先验；RT 的两阶段空间概率估计和特征缓存；GLVC 的仅 out-loop head 微调作为稳定码率对照。GNVC 的 diffusion adapter 不是必需组件，也不是零成本迁移。
10. **体系结构优先级：** 首先概率索引/CDF/rANS 的异构流水化与中间张量消除，其次闭环历史 context 及重建头分离，最后再探索码率感知 DiT 预算。价值来自可验证的关键路径、访存和调度收益，不能只报告 FLOPs。
11. **关键缺口：** 独立封存测试、长视频和切镜头；LPIPS/DISTS/时间指标；Prompt→码流完整 wall-clock；实际 DRAM 流量及能耗；跨设备 bit-exact 熵模型；统一标准硬件编码对照和模型分发成本。
12. **下一阶段三个实验：** E3.5 全链路测时与字节分解；E3.3 只使用接收端可恢复历史的 context 对照；E2 扩展的固定码流 reconstruction head 微调。先解决泛化与码率异常，再开展 E3.1 的少步生成。完整预注册方案见 13。

上述本地项目数值为历史结果转录与检查，未在本轮重新跑模型；所有论文数值保留各自条件，不混合平均。''')
write('01_search_log.md','''# 检索与筛选

日期：2026-11-29；检索来源：公开 Web 搜索、arXiv 原始页面/HTML/PDF、CVF、Microsoft Research、官方 GitHub raw、Google Research、NVIDIA 官方产品文档。没有完成 Google Scholar、IEEE Xplore、ACM DL、Semantic Scholar 全库导出；不宣称穷尽近五年。

实际查询：GNVC-VD generative neural video compression video diffusion 2512.05016；GLVC 2510.09987 video compression；DCVC RT real time neural video compression；diffusion video compression hardware accelerator DiT ISCA MICRO；TeaCache FasterCache video diffusion；generative video compression GLC；diffusion transformer accelerator hardware；NVIDIA Maxine AI video compression；Google Warehouse-Scale Video Acceleration。

纳入：真实压缩/熵编码、可迁移 latent 时域机制、DiT 加速与异构硬件；早期 hyperprior、联合自回归先验作为基础。按原文标题核验 arXiv ID，不相信编号猜测；同一工作预印本与会议版合并，章节单独注明。

排除记录：2503.03867 是 Floquet 量子计算论文；2112.09526 是语言数据集；2403.06746 是 memristor 模型，均因题目不相关排除。这些是编号核验失败，不视为该领域阴性研究。

追踪：GNVC 参考文献引出 ELIC、HEM、RT、GLC、Wan；反向检索找到 GLVC、GVC-RT、ADE-GVC、GenRA。OpenReview GLVC 补充材料被验证页拦截，转为 arXiv 18 页 PDF，成功读取其 §3.3 和附录 A。GNVC v2 的 Appendix B 对应会议补充材料 Section C，不能混用。

本轮重点阅读五项指定材料，并对其余文献做机制及部署证据筛读；未达到 15–25 篇同等深度的精读，不把下载成功当作全文精读。检索结果排名受索引影响；2026 新预印本需持续跟踪。''')
write('02_paper_taxonomy.md','''# 技术分类与表示边界

```mermaid
flowchart TD
 A[视频压缩] --> B[像素混合编码 AVC HEVC VVC AV1]
 A --> C[神经率失真 codec DCVC]
 A --> D[生成式感知 codec]
 D --> E[GAN PLVC]
 D --> F[连续 latent GLVC]
 D --> G[视频 diffusion refinement GNVC ADE]
 D --> H[离散 LFQ GLC GVC-RT]
 I[DiT final latent] --> J[直接量化与熵编码 E0]
 I --> K[learned latent codec E2]
 I --> L[码率感知生成 未验证]
```

四类路线必须单列：①像素→VAE/tokenizer→latent codec；②已有 DiT latent→codec；③训练 codec 与生成/重建模块；④生成期间构造可熵编码表示。GNVC/GLVC 原始输入为已有像素视频，主要属于①并带③中的重建训练。E2 属于②。仅仅 tokenizer 压缩或 Token merging 不能认定为真实传输压缩：必须还有符号概率模型、熵编码、头信息和独立解码。

符号约定：V ∈ R[B,3,F,H,W]；l ∈ R[B,Cz,Tz,Hz,Wz]；codec 主表示 y 与超表示 z 是浮点训练张量；量化后 ŷ、ẑ 为离散符号，传输对象为 bytes。Wan 的 latent 时间轴有因果边界，不能把一个 latent 切片等同一个 RGB 帧。''')
write('03_generative_video_compression.md','''# 生成先验解决什么问题

超低码率量化去除了纹理信息；MSE 优化倾向条件均值，容易模糊。GAN、tokenizer decoder 或 diffusion prior 可生成合理高频细节，以更多接收端计算换取感知质量。重建细节可能与原视频不同，因此 LPIPS/DISTS 与 PSNR 必须同时报告。语义相似不保证文字、物体身份、运动轨迹或安全关键信息准确。

GNVC-VD：像素 V→冻结 Wan VAE Encoder→l→anchor/predictive codec→真实符号码流→解码 latent→VideoDiT+adapter 的 sequence refinement→冻结 VAE Decoder→重建。训练 codec、adapter；DiT 骨干冻结。不是从纯噪声重新生成，接收端从压缩 latent 的部分加噪状态开始；编码端输入像素，不是直接生成的视频 latent。

GLVC：V→连续 tokenizer→l→统一 I/P codec+循环 memory→码流→codec reconstruction head→tokenizer decoder。没有必要在接收端再跑多步 DiT。GLC-Video 使用离散生成空间与训练期 code-prediction 约束；其接口不能与 GLVC 连续空间互换。

新工作改变研究边界：GVC-RT 用训练期 LFQ 对齐和轻量 detokenizer 去掉推理期重型映射；ADE-GVC 根据压缩误差学习去噪入口；GenVC 用面向压缩训练的 diffusion 并蒸馏到一步。这些说明“生成式=慢”不是永久结论，但都不能自动提供生成端 final-latent 复用证据。

定量与版本均见 metrics_long.csv。GNVC v2 表3 与正文部分相对收益叙述不完全一致，本报告优先记录原表、基线与指标，不从共享 VVC 锚点擅自换算 GLC 与 GNVC 的 BD-rate。时间一致性方面，GNVC 的 Ewarp 66.6 优于 GLC 86.5，但不优于 HEVC 23.3；不能写成“所有方法最佳时间一致性”。''')
write('04_latent_video_compression.md','''# 从已有 DiT latent 到真实码流

```mermaid
flowchart LR
 P[像素视频] --> VE[VAE encode] --> L[latent]
 D[DiT 输出] --> L
 L --> A[analysis ga] --> Y[y 浮点]
 Y --> Q[quantize] --> S[离散符号]
 Y --> HA[hyper analysis] --> Z[超符号]
 Z --> H[hyper decode]
 R[可恢复历史] --> C[context]
 C --> E[概率参数 μ σ CDF]
 H --> E
 E --> EC[rANS]
 S --> EC
 EC --> BS[main hyper metadata]
 BS --> ED[独立接收端 decode]
 ED --> SY[synthesis latent]
 SY --> VD[VAE decode RGB]
```

E2 入口直接为 L，发送端 VE、VD 都不执行；VE 只属于像素输入的对照路线。接收端必须执行 synthesis 和 VAE decode，权重版本、scale/shift、shape、裁剪、帧率、量化步长与 entropy CDF 版本都需一致。

统一损失建议 Rmain+Rhyper+λz·Dz+λp·Dpixel。训练概率估计不包含固定头部时，报告真实 Bheader；不要把 estimated bits 直接当码流长度。码率统一按源视频像素数 B·F·H·W 归一化，不能按 latent 元素数混称 bpp。

接收端不能获取发送端 DiT hidden state。若把 hidden 用作概率条件，必须传输、重算或蒸馏成可由已解码历史预测的条件；否则解码因果链不成立。无偿使用发送端未量化上一 latent 同样不成立。编码端独有特征可用于 analysis，但解码相关条件必须闭环。''')
write('05_learned_video_compression.md','''# 成熟机制与迁移优先级

|机制|作用|迁移成本|关键限制|
|---|---|---|---|
|CompressAI entropy bottleneck|学习 hyper 分布与整数 CDF|低|辅助优化参数不能漏；update 后测真实码流|
|GaussianConditional|条件 μ/σ 分布|低|符号、均值、量化 step 必须同单位|
|HEM latent temporal prior|用历史 ŷ 降低条件熵|中|历史必须为解码重建；码率收益不保证延时收益|
|HEM dual spatial prior|两轮空间分组替代逐位置串行|中|第二组依赖第一组；不能全帧任意并行|
|RT implicit temporal model|删显式运动估计与运动补偿|中|latent 上需重新训练，不能直接用 RGB 权重|
|RT single low resolution|减少高分辨率物化和调用|中|Wan 输入本已降采样，不能再次无条件套用 1/8|
|GLVC recurrent memory|多历史上下文|中高|增加状态流量、重置和误差传播|
|GLVC out-loop head|固定码流后改善感知|低至中|不可把微调后输出偷偷反馈为不同 loop 状态|

CompressAI 教程不是一篇视频压缩论文，没有自带视频吞吐率。其训练脚本 v1.2.8 使用 net_aux_optimizer，主优化器处理率失真，辅助优化器处理 EntropyBottleneck quantiles 对应辅助目标。训练加噪/STE 等近似与测试硬量化不同；训练完成 update CDF，再 compress/decompress 验证。辅助 loss 不等于另一个失真 λ。

在 [train.py](papers/compressai_train.py) 的 configure_optimizers、train_one_epoch 中核查了优化器和反传；[entropy_models.py](papers/compressai_entropy.py) 核查 update、compress、decompress。DCVC-RT 官方快照核查 FeatureExtractor.forward_part1/part2、DMC.compress/decompress、compress_prior_2x/decompress_prior_2x、GaussianEncoder.build_indexes_encoder/decoder、EntropyCoder.flush/get_encoded_stream。HEM DMC 包含 motion_compensation，不能把 HEM 的运动流水线错误归为 RT 已删除运动后的实现。

快照来自官方 main，不能当固定提交；由 SHA256 清单固定本轮读取的内容。未编译这些代码，未产生新的 L2 性能数据。''')
write('06_latency_breakdown.md','''# 模块延时与关键路径

|方法/配置|编码|解码|模块明细与边界|
|---|---:|---:|---|
|GNVC v2 A800 1920×1080|153 ms/帧|1557 ms/帧|表7；模块细分 NR；batch/precision/传输边界 NR|
|GLVC A100 1920×1080|194 ms/帧|306 ms/帧|附录表3；各模块 NR|
|DCVC-RT A100 1080p FP16|125.2 fps|112.8 fps|含真实熵编码且与推理重叠；无 VAE；见 Appendix B.3/C.3|

DCVC-RT 表5：Encoder 1.4 ms/30.1 kMAC/pixel；Decoder 1.4/34.0；Feature extractor 2.4/53.0；Entropy model 2.4/31.5；Reconstruction 2.2/56.4。此处 Encoder/Decoder 指网络子模块，不是完整发送/接收端。B.3 另报告网络推理约7.8 ms、熵编码最高2.6 ms；存在重叠，不将其相加推算 fps。并行编码平均加速12%，解码9%。

分类：DiT GEMM/attention、VAE/codec convolution 常有较高计算强度，但小尺寸 depthwise、norm、concat 更受访存和调度影响；具体 roofline 需测。rANS 符号序列、hyper→main、空间第二组和跨时域参考引入依赖。多个熵子流可以并行，但增加 header、CDF/初始化成本，必须计入码率。

项目历史 JSON 已提供 analysis、hyper、D2H、context、index、rANS、synthesis、接收端 VAE 与颜色转换计时。绘图直接读取副本求5次均值，不把这些细项强行堆叠到完整 wall-clock：未观测的 Python/序列化开销保留为未分解部分。采样少且服务器有其他服务，不能推泛化性能。

Text Encoder、DiT、DRAM bytes、能耗：指定 codec 文献没有对应完整生成系统分解，NR。建议 CUDA events 量内核，perf_counter+同步量阶段与墙钟；分别报告 cold/warm、p50/p95、CPU 线程和拷贝；只在生产边界同步，避免人为破坏流水线。''')
write('07_rate_distortion_comparison.md','''# 公平比较与 H.264 的实际证据

指定论文以 VTM/HM 为主要标准基线，其超低码率 perceptual BD-rate 不能换算成 H.264 等 PSNR 节省。GNVC v2 的 RGB、96 帧、低延时设置，与本项目17帧 BT.709 limited-range PSNR-Y 不同，不做跨论文统一曲线。

项目历史数据：18条开发视频，832×480、17帧、16fps，码流含 main+hyper+metadata，模型权重预共享；参考为完整生成输出。P3 中码率2000步，相对 Uniform 等质量平均节省17.35%；相对 H.264 字节比平均2.243、中位数0.986、9/18更小。均值对应平均节省 **−124.3%**（L4，由1−2.243），不是“节省1.4%”；中位数与均值不能互换。极端内容拖累均值，需要单列最差视频。

已有配置中 step=.025 相对 H.264 的0.489平均比只支持7/18，另11条超出重叠质量区间，不能当总体收益。P3 低码率平均比2.428、中位1.089、6/18更小；不能只展示有利点。原始 CSV 已复制到 papers/local_e2/。

等质量：逐视频取同指标 Pareto 支持段，质量方向统一，对 log(R) 插值，禁止外推；Saving_i=1−Rcodec_i/Rbase_i；给 n_support/n_total、均值、中位、方差、最差、胜率。BD-rate 需要完整重叠区间积分，不能把单点 Savings 命名 BD-rate。等码率同理对质量插值。

等质量延时：实际计时基线 QP 允许±0.5 dB，它是相近质量计时，不是严格等 PSNR 测量。生产协议应自适应补 QP，再给容差和残差。H.264 preset、threads、GOP、B帧、颜色转换、NVENC/x264 必须固定；补 H.265/VVC/AV1 需分别声明软件与硬件模式，不能把 VTM reference 慢编码当所有商业编码性能。

发送端 Tbase=Ttext+TDiT+TVAEdec+Tstdenc+Ttransfer；Tnew=Ttext+TDiT+Tcodec+Tent+Ttransfer。接收端另计；重叠用墙钟，不直接求和。传输时延 B/bandwidth 仅用于情景模型；若加入网络、排队和权重下载需实测。''')
write('08_precision_performance_tradeoff.md','''# 精度、码率和运行时间分别量化

|类型|原始→变更|质量/码率证据|延时证据|结论|
|---|---|---|---|---|
|A 最终容忍失真|PSNR降低0.1/0.5/1dB|本轮统一曲线 NR|NR|必须逐视频找支持范围，不能套文献平均比例|
|B 数值精度|RT FP16→INT16|YUV420对VTM平均BD-rate −21.0%→−18.3%|A100 FP16比INT16快四倍以上，原文§5.4|确定性收益，不能当位宽减半或加速证据|
|C 生成计算预算（补充定义）|完整步数→少步/缓存|TeaCache/FasterCache有生成指标；最终码率NR|各自原文有加速|不等于压缩质量损失预算|
|D 表示精度|E2量化step .075/.050/.025|40.861/43.194/46.406dB；2524.84/3020.56/3816.34kbps|跨配置无统一严格质量时间对照|步长更细通常多码，但不保证学得先验适配|

任务说明声称四类而只列A/B/D，本报告补充C，未把它冒充原文定义。RT INT16 与 FP16均为16位，区别是运算语义与内核支持。以共享VTM锚点的两个平均 BD-rate 直接相除，不能获得严格 RT-INT16 对 RT-FP16 的 BD-rate。

E2同step plain/norm 符号和重建相同，.025平均Bytes 1159023.2→506858.2，属于概率单位修正，不是减少模型计算；不能宣称相同比例加速。混合精度要独立检查μ、σ、CDF index的逐比特一致性，重建支路可容忍误差不代表熵解码控制路径可容忍。

硬件低精度迁移：先在非熵依赖 analysis/reconstruction 尝试 BF16/INT8；概率控制路径保持确定性；报告 QAT/PTQ、校准集、饱和比例和数据搬运。任何峰值 TOPS 或位宽理论吞吐都标 L5，不能当实测。''')
write('09_commercial_applications.md','''# 部署等级核查

|公司/产品|证据等级|实际技术与兼容性|收益与限制|
|---|---|---|---|
|Google/YouTube VCU|论文明确规模部署|标准视频转码 ASIC；不是神经 latent codec|公开生产部署证据；不能证明生成压缩收益|
|NVIDIA Maxine SDK/NIM|已发布产品组件|增强、去伪影、超分、动画等；部分流程接标准码流|产品存在不等于通用生成式码流在视频会议客户中普遍部署|
|Microsoft DCVC/GLVC|工业公开研究/开源原型|自定义神经码流、专用权重/解码器|无本轮可验证客户部署证据|
|GNVC-VD/GLC/GVC-RT|学术/工业研究|自定义生成式重建|不能因作者企业背景认定商业部署|
|DiT文生视频平台直接发latent|潜在应用|要求客户端VAE/模型及版本管理|本轮无产品级部署证据，不猜测 Sora、Runway 等内部实现|

来源：[Google原始出版页](https://research.google/pubs/warehouse-scale-video-acceleration-co-design-and-deployment-in-the-wild/)、[NVIDIA官方文档](https://docs.nvidia.com/nim/maxine)。没有采用新闻稿压缩百分比作为公平实测。

云生成/存储适合发送端低开销与预共享模型；直播/云游戏需要严格p95、快速启动和丢包恢复；数字人属于受限内容可生成关键点路线，不代表通用视频质量；机器人、驾驶、监控必须额外评估任务信息和误生成；AR/VR还需立体一致性与端侧功耗。这些是应用约束推断，均非部署证明。

权重冷启动成本：总下发 bytes = 视频码流 + 未缓存的权重/版本资源；需同时报告首次和摊销N次成本。模型已装在客户端可以不逐片计权重，但必须披露共享前提与存储大小。''')
write('10_dit_compression_co_design.md','''# 协同优化机会与边界

|位置|已有验证机制|可迁移机制|未验证假设及失败风险|
|---|---|---|---|
|去噪步|TeaCache/FasterCache跨步复用；ADE接收端入口选择|按目标码率校准缓存阈值|量化会抹去后期误差？可能非线性放大、质量参考不一致|
|latent时间片|RT/GLVC历史特征|闭环历史context、I/P非均匀预算|DiT联合时空attention不具逐帧因果，不能直接只生成I帧|
|Token|ORBIS输出引导匹配硬件|压缩后质量敏感度监督重要性|低熵不等于低重要性；稀疏调度开销可能抵消|
|通道|量化矩阵、混合精度|通道梯度/扰动敏感度+硬件分组|剪通道要同步训练VAE接口，不是简单丢维度|
|条件编码|重复prompt缓存可工程实现|固定prompt embedding复用|文本重要性与码率无现成定量证据；首次cache成本|
|VAE/codec|GLVC out-loop分离；RT跳重建|发送端删VAE decode、融合analysis与符号索引|接收端开销转移；码率增加可能超过网络收益|

ADE-GVC 是最接近“压缩误差控制去噪”的新证据，作用点是接收端 restoration，不是文生视频生成轨迹。ORBIS 是 token matching 的架构证据，没有联合码率目标。报告不以检索空白宣称首创。

DiT hidden state→context 有三种合法接口：仅影响发送端 analysis；传输量化 side information并计费；将特征蒸馏成 decoder-history predictor。将未发送hidden直接给熵模型是不可解码上界，只能作为明确标注的oracle消融，不得参与可部署结果排名。

建议先冻结DiT与VAE，在codec稳定后引入 rate-aware λ 与缓存阈值的二维网格；最终目标可写 R+λD+βT+γE，但T/E必须有硬件测量或经验证代理，不把 FLOPs 当真实延时。''')
write('11_architecture_opportunities.md','''# 异构计算设计

优先研究概率模型到真实符号流的关键路径，而非直接设计一个更大的CNN。

|区域|并行性/依赖|可设计机制|新增成本|需要证据|
|---|---|---|---|---|
|μ/σ→CDF索引|元素并行；CDF版本严格一致|分桶查找、查表融合、整数化|表容量、误差/逃逸符号|bit-exact、cache miss、nsymbol/s|
|rANS|流内依赖，流间可并行|多lane、CPU/GPU任务并发|分流元数据、短流填充|含header码率、关键路径、功耗|
|历史context|跨时间因果；层内并行|环形缓冲、片上持久状态|状态大小、重置、带宽|长视频漂移、读写bytes|
|analysis+quantization|逐tile数据可复用|算子融合与消除浮点中间输出|寄存器压力、layout转换|DRAM traffic和occupancy|
|VAE重建|接收端重计算|分块流水线、轻量head|接缝、重算、画质损失|p95、视觉/时间一致性|
|DiT sparse/caching|跨步复用/Token选择|动态映射、低开销重要性|索引和cache DRAM开销|同质量完整码流wall-clock|

NVCA 的28nm综合、cycle simulator属于架构评估，不能写成量产芯片实测；ORBIS/DiSC/DSTAR的加速需核查仿真和GPU基线的边界。图像DiT成果仅说明映射机制，不是Wan视频吞吐证据。MobileNVC说明DSP/warp core/GPU熵编码的异构协同具有现实价值，但其编码端不一定实时。

建议 CPU 控制/封装 + GPU dense transforms + 多流熵编码；FPGA/ASIC 先实现可独立验证的CDF-index-rANS模块，通过同一符号/CDF输入与软件黄金模型逐字节验证。性能之外还需PPA、外部DRAM、带宽、频率、工艺、温度与面积口径。''')
write('12_experiment_2_implications.md','''# 与现有 E2 对接

已读 experiment_2/literature_mapping.md、training_diagnosis/scientific_summary/REPORT_zh.md、真实部署 JSON 与原始比较 CSV。现有报告存在未提交修改，本轮未改动或提交它；只读复制相关证据。

E2当前不是完整GNVC/GLVC复现：没有VideoDiT adapter，也没有GLVC完整recurrent memory和统一I/P结构。此前GLVC“Training Strategy未核实”的限制已由本轮PDF阅读补齐，但不能追认既有实现已按其复现。

E2.1a：对账 Rmain/Rhyper 与实际bit数、有限 likelihood、loss单位与梯度。E2.1b：主/aux参数集合互斥且并集完整，恢复optimizer/scheduler/RNG。E2.1c：update整数CDF、独立进程解码、含头部字节。E2.1d：先latent RD再像素目标，但当前冻结VAE可传输入梯度，不能用no_grad包住整段。E2.1e：新增GLVC对照，仅微调out-loop reconstruction head，保持编码器、量化符号和in-loop feature固定，检验完全同码流下感知变化。

E2.2优先：固定符号对照TP0/TP2/同容量零历史TP2Z；再做两阶段空间先验。固定符号能隔离概率建模收益，不把重建改善混入。当前历史结果时间先验约4.27%/4.56%的收益只适用于对应D42对照，不能与D16的5.00%混用。

应先分析H.264明显不利视频的main/hyper/header占比、内容复杂度、latent边界及颜色空间。不要只扩大训练步数。冻结模型和评价协议后用未参与选择的数据，再讨论是否继续扩大训练预算。''')
write('13_future_experiment_design.md','''# 可执行实验设计（不运行训练）

在当前 experiment_2 的 Markdown 内未检出 E3.1–E3.5；仍在新目录使用 proposal_E3 前缀，避免影响原实验。所有比较保存prompt/seed、源latent哈希、模型哈希、环境、码流和逐视频结果，按prompt/seed族隔离训练/验证/封存测试。先冻结检查点和判据，再开测试集。

## 优先一：proposal_E3.5 全链路与访存

A=DiT+VAE+x264（另加NVENC部署基线）；B=DiT+uniform；C=DiT+learned；D=预算优化DiT+learned，D待独立验证后引入。相同源、尺寸、fps、帧数、GOP和颜色范围；扫描QP及量化步，不对不重叠区间外推。至少独立多轮运行，预热后记录wall-clock p50/p95与方差，正式方案建议每配置30次并披露实际次数。训练/其他负载互斥，CPU线程固定。

发送端从GPU final latent至完整bytes；另量Prompt至bytes。接收端从bytes至同一种raw YUV输出；单列模型加载/网络。CUDA events记录kernel，CPU时钟记录rANS/封装，Nsight Systems看重叠，Nsight Compute看DRAM bytes；能耗积分用NVML功率采样并记录采样周期、CPU计量范围。峰值显存reset后量，RSS与预加载权重分开。接受条件：严格同质量支持集上两端和发送端分别画Pareto，不以发送端收益替代总体收益。

## 优先二：proposal_E3.3 可解码时间上下文

固定codec与符号，比较无历史、已解码历史、同容量零历史、轻量历史预测器；DiT特征仅发送端analysis或经蒸馏预测，若传side信息完整计费。消融context宽度、历史长度、重置周期；长视频与切镜头保留。记录main/hyper/side/header、context和rANS实际时间、状态bytes、内存流量、漂移。先固定符号排除失真变化，再训练条件变换检验完整RD。

停止准则：码率节省小于side开销，或context新增时间抵消收益，或接收端不可恢复同一CDF，均不进入系统排名。低熵与高重要性通过相关性和扰动实验分别验证。

## 优先三：E2扩展，固定码流out-loop head

从同一检查点出发，冻结encoder、hyper、概率网络与in-loop状态，只训练重建head；对照现有全codec像素微调，训练视频/步数/seed预算配平。采用MSE、L1+LPIPS两组，GAN作为后续，先不增加不稳定性。逐视频验证码流SHA256完全一致，报告PSNR-Y、RGB、LPIPS/DISTS、Ewarp、文字/运动失败例与decoder时间。该实验验证“率固定感知可调”，不宣称生成过程加速。

## proposal_E3.1 步数与压缩质量

5/10/15/20步两种处理：重设scheduler步数；沿20步轨迹截断（先将当前状态转换到可解码的clean prediction并记录方法）。固定完整20步RGB参考，分别量生成误差D(gen_k,gen20)、压缩误差D(decoded_k,gen_k)、总误差D(decoded_k,gen20)，不得混加PSNR。记录实际bits/codec/DiT/wall-clock，保留不支持的质量匹配情况。未执行，因此不绘制假定关系曲线。

## proposal_E3.2 latent敏感度

通道、时间片、空间block、Token、频带分别量化/替换；扰动量按latent方差归一化；固定噪声seed。测Δbits、ΔPSNR/LPIPS/Ewarp、可能删减的算子与真正kernel时间；剪latent不自动减少已经完成的DiT计算。将重要性与条件熵、运动和梯度做相关及反例分析。

## proposal_E3.4 码率感知预算

目标码率×缓存阈值×步数先离线网格，建立实测Pareto；在独立验证集选择策略，封存测试只运行一次最终策略。与相同平均预算的统一策略比较，不只与满预算比较。仅当预测器成本与不规则调度后仍获益，才研究硬件重要性估计与片上缓存。

统一记录字段：run/video/config/model/seed/scheduler/steps/precision；input哈希；main/hyper/side/header/weight bytes；all quality；encoder/decoder/Prompt时间；拷贝与峰值显存；DRAM/energy；support/exclusion_reason。''')
write('14_research_gap_and_recommendation.md','''# 候选方向排序

|优先级/方向|已有工作|未解决问题|潜在收益/硬件价值|难度/成本|创新性证据|
|---|---|---|---|---|---|
|1 CDF索引与rANS异构流水|RT并行编码、MobileNVC GPU熵编码|小latent批量及跨设备确定性关键路径|减少调用/搬运、lane并行；可做FPGA/ASIC子系统|中/低至中|已有机制充分，须以新工作负载和数据流超越已知设计|
|2 闭环context与out-loop重建分离|HEM历史先验、GLVC memory/head|已有生成latent的上下文复用成本/状态边界|减少重复特征、状态片上复用|中/中|不能仅称复用DiT特征为新，需要合法decoder接口与净收益|
|3 码率感知DiT预算|TeaCache/FasterCache、ADE入口、ORBIS|生成预算与最终真实bits的联合Pareto|减少DiT计算/显存/权重搬运|高/高|接收端adaptive diffusion已存在；生成端预算机制仍需直接实验|

方向1：E2具备真实符号与CPU rANS，对应更改index/entropy接口；先逐字节正确性，再端到端计时。失败点是短流并行开销和CPU/GPU拷贝；若只把bucketize换算子且系统收益微小，不足以单独支撑架构论文。

方向2：E2已有时间先验与冻结VAE，改context提取和loop状态；用固定符号证明熵收益，再测相同RD的访存/墙钟。失败点是DiT hidden不可接收端恢复、side太大、memory引入串行；需跨长短序列验证才值得架构化。

方向3：当前有saved final latent，但没有每步生成轨迹与完整计时；先补采集接口，不改原实验结果。改scheduler/cache预算及可微率代理；理论收益来自跳算DiT矩阵和减少流量。失败点是少步误差被VAE/codec放大、码率升高和质量指标掩盖语义错误。必须与同预算无rate策略比较，不能仅凭未检索到同题宣称创新。

推荐推进门槛：在独立数据上同时证明质量、真实码率、完整墙钟三者的支持区间；硬件论文另需确定性、可综合实现和PPA/DRAM证据。当前最有性价比的是系统测量及失败案例诊断，尚不足以承诺通用DiT联合压缩加速。''')
# Archive local evidence, never change originals
L=P/'local_e2';L.mkdir(exist_ok=True)
for rel in ['scientific_summary/REPORT_zh.md','scientific_summary/selected_results.csv','scientific_summary/method_summary.csv','results/performance/P3_D42_1000/deployment_benchmark.json','results/precision_comparison/h264_matched_quality_comparison.csv']:
 s=src/rel
 if s.exists():shutil.copy2(s,L/s.name)
# database uses verified metadata, excludes mismatched IDs
manifest=json.loads((R/'source_manifest.json').read_text());excluded={'2112.09526','2403.06746'}
category={'2512.05016':'生成式视频/连续latent','2510.09987':'连续latent视频','2502.20762':'实时神经codec','2207.05894':'时空熵模型','2505.16177':'生成式离散latent','2411.19108':'DiT缓存','2410.19355':'视频diffusion缓存','2310.01258':'移动异构codec','2312.10716':'神经codec硬件','2608.04891':'实时生成式codec','2611.13620':'压缩自适应去噪','2605.22015':'视频DiT硬件','2607.15846':'DiT硬件','2605.25798':'DiT硬件','2611.08099':'生成式表示适配','2503.20314':'视频生成基础模型','2212.09748':'DiT基础','1802.01436':'超先验基础','1809.02736':'空间自回归基础','2109.15047':'条件视频编码','2203.10886':'空间通道熵模型','2609.00065':'方法工具来源'}
fields='Paper_ID Title Year Venue Authors Paper_URL Code_URL Research_Category Research_Motivation Input_Representation Output_Representation Generation_Model Compression_Method Temporal_Model Entropy_Model Training_Strategy Frozen_Modules Trainable_Modules Dataset Resolution Frame_Count Hardware Numerical_Precision Baseline Bitrate PSNR MS_SSIM LPIPS VMAF BD_Rate Encoding_Latency Decoding_Latency End_to_End_Latency FLOPs Peak_Memory Energy Speedup Bitrate_Saving Real_Bitstream Commercial_Application Hardware_Opportunity Experiment_2_Relevance DiT_Acceleration_Relevance Limitations Evidence_Level Evidence_Location'.split()
rows=[];bib=[]
for m in manifest:
 i=m['id']
 if i in excluded:continue
 d={k:'NR' for k in fields};d.update(Paper_ID=i,Title=m['title'],Year='20'+i[:2],Authors=m['authors'],Paper_URL=m['url'],Research_Category=category[i],Evidence_Level='L1（机制）；量化详见metrics_long',Evidence_Location=f'papers/{i}_html.txt' if m.get('html') else f'papers/{i}_fulltext.txt',Limitations='本轮未复现；非统一测试条件',Commercial_Application='未查得部署证据',Experiment_2_Relevance='机制迁移需重新训练/验证',Hardware_Opportunity='见11章及逐篇卡片')
 if i in ['2502.20762','2207.05894','2109.15047']:d.update(Code_URL='https://github.com/microsoft/DCVC',Input_Representation='RGB/YUV像素',Output_Representation='码流→重建视频',Real_Bitstream='官方实现支持',Temporal_Model='可解码历史条件')
 if i in ['2512.05016','2510.09987']:d.update(Input_Representation='像素视频→Wan连续latent',Output_Representation='码流→latent→视频',Generation_Model='Wan tokenizer/视频先验',Dataset='Vimeo；UVG/HEVC-B/MCL-JCV',Frame_Count='测试96',Training_Strategy='两阶段，见逐篇卡片',Frozen_Modules='tokenizer；GNVC另冻结DiT backbone',Trainable_Modules='codec；GNVC adapter/GLVC out-loop head',Entropy_Model='hyperprior+时空条件概率',Real_Bitstream='论文报告coding；本轮未运行')
 if i=='2502.20762':d.update(Venue='CVPR 2025',Hardware='A100及消费GPU',Numerical_Precision='FP16/INT16',Resolution='1080p',Encoding_Latency='125.2fps，见metrics_long',Decoding_Latency='112.8fps，见metrics_long',Entropy_Model='hyper+两阶段空间条件',Compression_Method='隐式时间建模、单低分辨率特征')
 if i=='2512.05016':d.update(Venue='CVPR 2026；arXiv v2训练细节',Hardware='训练2×A800；计时1×A800',Encoding_Latency='153ms/1080p帧',Decoding_Latency='1557ms/1080p帧')
 if i=='2510.09987':d.update(Venue='arXiv v1 preprint',Hardware='A100计时',Encoding_Latency='194ms/1080p帧',Decoding_Latency='306ms/1080p帧')
 rows.append(d)
 bib.append('@misc{p'+i.replace('.','')+',\n  title={'+m['title']+'},\n  author={'+m['authors'].replace(', ',' and ')+'},\n  year={20'+i[:2]+'},\n  eprint={'+i+'},\n  archivePrefix={arXiv},\n  url={'+m['url']+'}\n}\n')
table_csv('literature_matrix.csv',rows,fields);write('references.bib','\n'.join(bib))
print('Built',len(rows),'verified records and 15 chapters')
