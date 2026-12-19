# 决策记录
## 2026-12-03：服务器核查后进入低成本诊断
服务器有两张空闲 A100 80GB，/home 余量约 6.9TB；本轮先使用 GPU 0。
Final 实际来源 F3/model.pt，history=memory、hyper=0、spatial=False、dc/switch/conditional=True。
因此移除 Spatial Prior/Hyper 不能作为针对当前 Final 的新增消融；应保留历史模型对照并记录差异。
q 的定义为 analysis/q、synthesis*q，增大 q 会使量化更粗；历史目标 rate+lambda*MSE，增大 lambda 提高重建项权重。
服务器没有 .git；本地 HEAD 不能当作服务器训练 commit。采用 SHA256，明确 commit 不可用。
C 组统一从头初始化隔离容量因素；A4 保留 Final warm start。两组初始化不同，不能直接将差异归于容量。
尚无支持 50k/D512 的新证据，不启动高成本扩展。
