# E2.3 GLVC alignment

在现有 Experiment 2 下新增，不修改历史模型/码流。远端根目录 `/home/luoxiangyu/video-compression-e2/experiment_2/e2_3_glvc_alignment`，解释器为仓库 `.venv/bin/python`。

先执行 E2.3a。A0/A1/A2：原 I3 noise/STE/noise→STE；A3/A4/A5：G1 同样三策略；A6 裁剪无效上下文支路。A3–A5 概率接口直接计算 likelihood，避免硬量化第二遍；这是修正实现，历史 G1 结果单独保留。Noise 的前向只用于训练，所有评价硬量化与真实整数 CDF 熵编码。noise→STE 各占预算一半，为本文适配训练策略。

固定 seed20261202，D42每步一条完整5切片 latent，所有配置按同一顺序循环42条，batch=1视频，无梯度累积，Adam主lr默认1e-3、aux1e-3，梯度裁剪1。主aux互斥。训练 rate 的 main/hyper 同以源latent元素个数为分母。辅助参数使用独立aux目标更新。训练/开发42/18组间分离，不读取 sealed test。模型预共享，模型大小另报。

随机初始化与 I3 G0_lambda16 权重迁移分开命名；transfer 映射与实际载入项在 training.json。迁移仅加载同形状张量，未迁移层重新初始化，优化器不继承。LR 对照只针对A3，避免笛卡尔积。

执行：`scripts/run_queue.py 0/1`（各绑定一张GPU），日志保存在logs；每模型config/curve/training/checkpoint和18条码流位于artifacts。`tests/gradient_probe.py`测试历史与修正梯度；`tests/symbol_audit.py`比较编码/独立解码的主超符号与CDF索引/表；`scripts/pixel_eval.py`评价冻结Wan重建像素。

基础 Gate A 未确认通过前，不进入正式 Memory、HEM 或像素损失长训练。未执行项目应在报告中列为未执行，不能用占位图代替测量。
