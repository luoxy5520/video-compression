# 执行日志

2026-12-02（Asia/Shanghai）

- SSH BatchMode连接113Server，确认用户luoxiangyu、2×A10080GB可用；读取SSH配置不输出私钥。
- 核对原I3、G0/G1/G2实现、E2.1诊断与E2.2报告/数据清单；读取GLVC全文、GNVCv2和DCVC官方代码快照。
- 建立experiment_2/e2_3_glvc_alignment，保留完整原始实验要求于EXPERIMENT_PLAN.md。
- 上传scripts/diagnose.py，执行100步环境smoke_A0，码流落盘，独立进程解码通过。
- 修正训练概率路径为直接likelihood，复用原编码端/解码端CDF；训练入口scripts/run_queue.py 0/1分别绑定GPU0/1。每条精确命令与启动时间见logs/配置名.log首行，训练逐100步曲线见artifacts/配置名/curve.json。
- 新增tests/gradient_probe.py，并纠正“零梯度”的过强断言。固定种子历史范数7.887872925493866e-06，修正范数0.0002933123323600739。
- 优化独立进程解码的启动开销，每个模型启动一个新解释器逐码流解码；每视频仍重置状态。
- 新增tests/symbol_audit.py与scripts/pixel_eval.py，待候选训练完成后执行。

## 2026-12-03 Resume

- 恢复上轮最终报告与complete_current_scope；核对25正式模型和1个smoke的全部文件大小/SHA256，未重训旧配置。
- 选I3 A0_10k_l16为基础；R0/R2复用与重新拟合，R1/R3/R4/R5执行概率冻结A阶段5k及联合B阶段2k。R3_A在18视频重建完全相同时，相对R0总字节省15.215%，相对同容量无历史R1_A省22.018%。
- U1–U4迁移I3并零初始化新增DC/Switch/条件分支，分别2k。M2与M4 detach/BPTT2/5分别5k；按真实开发码量选择完整5片BPTT，继续10k，并补充同预算R3控制与三个entropy初始化seed。H3/H4/H5分组Spatial熵模型、H5_noSpatial匹配控制及R4_noise量化诊断均实际执行。
- I3由原10k优化器、aux与RNG继续至50k，新增20k/30k/50k快照，10k后lr=3e-4。未更改先前25个checkpoint。
- F1/F2/F3从同一M5基础各50步，开发指标选择F3继续250步；冻结原生VAE并验证参数指纹/无参数梯度，输入梯度通过FP32 causal checkpoint实现。LPIPS训练148x256，正式评价832x480。
- 因用量限制，自动审批未完成，F0补充操作当时未执行；远端已授权nohup任务继续。用户恢复后执行同源同LR的F0 50/250步对照，不改动已冻结Final选择和测试协议。
- 新测试生成初次因缺少FlashAttention失败；使用运行时PyTorch SDPA适配器，显式保留有效key/query遮罩，不改上游Wan源码和权重。重新生成32独立prompt/seed的17帧视频及4条33/65帧长序列；不拼接旧视频。
- 数据审计：prompt、seed、文件SHA与训练/开发分离；输入哈希、冻结模型哈希复核。池化latent近重复检查未发现超过预设0.995阈值的相似项。
- 四类码流桥接smoke（新codec q=.75、G2 q=1.5、TP2 q=4、Uniform4bit）独立解码通过。CPU参考与CUDA ABI分开；CUDA在两张A100、独立进程中逐项验证符号/CDF/Memory及浮点重建。
- 正式独立测试54个codec操作点加7个H264 medium QP点，每点32视频，均落盘并独立解码。当前完成情况实时见metrics/independent及worker标记；本条为执行范围，不宣称尚未完成的点已完成。
- 指标2帧/8帧批处理等价验证：LPIPS逐帧最大差5.94e-9、DISTS4.59e-6，低于1e-5；非压缩实验结果。开始独立评价前统一为8帧批处理。
- 后续任务：独立测试后执行实际长序列、GPU/CUDA独立验证、Torch Profiler、Nsight可用计数器与三条连续50步文生视频→码流配对计时。所有原始命令、开始时间、失败堆栈与恢复记录在logs/resume；实时状态以各阶段JSON为准。
