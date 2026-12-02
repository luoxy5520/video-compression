# E2.2 隔离实验

服务器：113Server `/home/luoxiangyu/video-compression-e2/experiment_2_2_unified_tp`。
依赖复用父实验 `.venv` 和 CompressAI 1.2.8；原 E0/E1、codec.py、VAE/DiT 权重及 sealed test 均不修改或读取。

从仓库根目录执行：

```sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiment_2_2_unified_tp/smoke_test.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiment_2_2_unified_tp/run.py 0
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiment_2_2_unified_tp/run.py 1
.venv/bin/python experiment_2_2_unified_tp/build_report.py
```

两条 lane 可并行；lane0 G0/G2，lane1 G1，分别 lambda=16/128，每组从头2000步。重新运行会重新训练，必须使用新的隔离输出目录保留旧资产。`training.pt` 包含训练状态用于审计，当前脚本不自动续训。

G0 复用原 Intra('I3') 训练噪声量化；G1/G2 当前帧使用硬量化 STE 以确保上下文来自解码端可得重建。G0/G2 对比包含架构与训练量化方式变化，严格时序净收益以相同训练方式和容量的 G2/G1 为准。辅助损失 backward 后仅调用辅助优化器 step，主梯度在下一迭代清零。

`artifacts/` 大型权重、训练状态、单序列码流和独立解码输出留存服务器；`results/` 记录完整逐视频、逐latent切片码流统计。每次独立解码仅传入检查点、码流及输出路径，不传入原始latent。码率包含完整序列头，不含模型部署大小。视频质量的参照是原始latent经冻结VAE解码的RGB8视频，沿用历史开发口径。

训练清单与曲线、各参数梯度峰值、种子、检查点SHA在 `artifacts/*/training.json`。18条历史开发视频会在Gate1中使用其中1条进行过拟合；所有结果为开发证据。
