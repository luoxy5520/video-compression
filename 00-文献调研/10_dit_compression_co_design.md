# 协同优化机会与边界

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

建议先冻结DiT与VAE，在codec稳定后引入 rate-aware λ 与缓存阈值的二维网格；最终目标可写 R+λD+βT+γE，但T/E必须有硬件测量或经验证代理，不把 FLOPs 当真实延时。
