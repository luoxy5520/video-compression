# 技术分类与表示边界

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

符号约定：V ∈ R[B,3,F,H,W]；l ∈ R[B,Cz,Tz,Hz,Wz]；codec 主表示 y 与超表示 z 是浮点训练张量；量化后 ŷ、ẑ 为离散符号，传输对象为 bytes。Wan 的 latent 时间轴有因果边界，不能把一个 latent 切片等同一个 RGB 帧。
