# E2.5 中间洁净预测探针

在 113Server 的同名目录执行，使用已有 `video-compression-e2/.venv/bin/python`。不训练、不改权重、不覆盖 E0–E2.4。

```bash
cd /home/luoxiangyu/video-compression-e2/experiment_2/e2_5_intermediate_latent_probe
/home/luoxiangyu/video-compression-e2/.venv/bin/python -u scripts/run_pipeline.py
```

快筛包含计划指定的 6 条 historical_development 样本。确认实验使用 `scripts/run_pipeline.py --all-development`，扩展到同一 manifest 的全部 18 条历史开发样本。二者共用本实验结果目录，可恢复，已有完整结果跳过。禁止同时启动两个运行器；运行器有进程锁。模型加载会先占用较多 CPU 内存，GPU 利用率为零不表示进程失效。

执行顺序为 P0 → P2 → P1 → P3 → P4 → 汇总。P2 先验证实际压缩收益，再开展更贵的画质和续跑对照。P0 采用历史生成代码的 SDPA、shift=8、CFG=6、17帧、832×480、UniPC20步。P3 另有逐样本轨迹一致性门禁。误差门禁不通过时应排查，不能混用轨迹作优劣比较。

`results/STATUS.json` 和 `logs/pipeline.log` 表示当前进度；启动不等于完成。单阶段日志位于 `logs/`。`REPORT_zh.md` 和图表可由 `scripts/summarize.py` 随时生成，执行中的报告只反映已有产物。

全部 latent、原始 RGB、码流和展示视频保留服务器。本地仅同步代码、标量结果、报告和代表图。展示 MP4 的再编码像素不参与正式画质计算。

S_delta 使用完整轨迹的离线选步结果，预跑成本不计入单次去噪计时，不能作为可部署的在线自适应加速结论。P4 的独立噪声是每样本一次确定性抽样；共享初始 seed 也不等于知道中间真实噪声残差。正式同码率判断只在实测曲线的有效重叠区间进行，不能用“同位宽”替代“同码率、同画质”。
