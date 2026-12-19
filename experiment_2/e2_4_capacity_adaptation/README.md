# E2.4 Latent Codec 扩容与接收端适配
服务器：113Server:/home/luoxiangyu/video-compression-e2/experiment_2/e2_4_capacity_adaptation/
当前执行：scripts/stage_a.py，tmux 会话 e24_stage_a，GPU 0。
恢复命令：CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u experiment_2/e2_4_capacity_adaptation/scripts/stage_a.py
脚本每 100 步保存优化器及随机状态；已完成逐视频指标跳过。无量化结果只代表重建诊断，不属于正式 RD。
