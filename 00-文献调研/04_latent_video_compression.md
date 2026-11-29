# 从已有 DiT latent 到真实码流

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

接收端不能获取发送端 DiT hidden state。若把 hidden 用作概率条件，必须传输、重算或蒸馏成可由已解码历史预测的条件；否则解码因果链不成立。无偿使用发送端未量化上一 latent 同样不成立。编码端独有特征可用于 analysis，但解码相关条件必须闭环。
