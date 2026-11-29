# 异构计算设计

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

建议 CPU 控制/封装 + GPU dense transforms + 多流熵编码；FPGA/ASIC 先实现可独立验证的CDF-index-rANS模块，通过同一符号/CDF输入与软件黄金模型逐字节验证。性能之外还需PPA、外部DRAM、带宽、频率、工艺、温度与面积口径。
