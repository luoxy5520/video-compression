# E2.2 Unified Intra/Inter + Closed-loop Temporal Prior

当前结论基于 18 条历史开发集，尚未在独立测试集验证。

## 本轮结论

闭环可解码性与机制门禁通过；2000步预算下尚未证明稳定的纯时序省码率。G2相对G1同lambda的质量有提高，但低码率伴随码量增加，中码率的质量与字节收益仍不稳定；同质量插值仅4/18条，不能代表全开发集。G2两个点均在均值Bytes/PSNR-Y平面上被G0低码率点支配（G0码流更小且PSNR-Y更高），因此本轮整体方案未胜过原始I3。

G2的lambda=128点与lambda=16点几乎重合，无法形成有充分覆盖的RD区间。建议先诊断收敛、量化训练与RD单位，再延长训练并增加码率点；暂不接入MV/Skip或像素域微调。H.264历史曲线与本轮G2质量没有有效插值覆盖（0/18），因此同质量字节比为不可计算，不能据此比较优劣。

## 协议与门禁

Gate 1 PASS：100步，独立进程解码；torch.equal=False，最大误差=9.5367431640625e-07；58200+8664+456=67320 Bytes。

Gate 2 PASS：6配置 × 18视频；每个配置固定D42、seed=20261202、2000步、Adam lr=0.001，Latent RD=bits/latent element + lambda*MSE。G0原始I3；G1/G2相同结构与参数量，从相同随机初始化开始；G1将ctx_net输出置零（后续卷积偏置保留）。首片intra，后4片inter。历史仅来自硬量化重建，detach；当前帧STE，无跨帧BPTT。独立辅助Adam仅更新quantiles，主/辅助参数互斥。

评价使用每条视频的独立子进程真实码流解码输出；冻结原生Wan VAE，RGB8，limited BT709 PSNR-Y，RGB PSNR与SSIM。每切片main/hyper统计见all_rows.json，metadata为完整序列头，不任意分摊。模型大小不计入每视频码率。

## 实测均值（18视频）

|模型|参数量|Bytes|main|hyper|metadata|Latent MSE|PSNR-Y|PSNR-RGB|SSIM|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G0_lambda16|88208|21959.55556|21234.22222|283.33333|442.00000|0.10841|21.01259|19.24205|0.57181|
|G0_lambda128|88208|48511.50000|47444.00000|619.77778|447.72222|0.08098|21.35477|19.77017|0.60803|
|G1_lambda16|184752|59268.16667|53142.44444|5672.66667|453.05556|0.14929|19.92408|17.81191|0.51476|
|G1_lambda128|184752|63870.83333|57285.33333|6130.44444|455.05556|0.11557|20.57049|18.67888|0.55774|
|G2_lambda16|184752|63602.83333|57760.44444|5388.22222|454.16667|0.11504|20.75891|18.98953|0.56839|
|G2_lambda128|184752|63430.88889|57001.11111|5975.55556|454.22222|0.11799|20.93041|18.92562|0.55825|

G0沿用原I3噪声量化训练，G1/G2使用相同硬量化STE；G2/G0包含架构和训练方式差异，严格纯时序净收益以G2/G1为准。

![RD curve](results/rd_curve.png)

曲线为每组两个实测点的连线；均值为18视频算术平均，无误差棒。比较在逐视频PSNR对log(Bytes)线性插值、Pareto支持内进行，不外推；覆盖率少时不能推及全开发集。

## G2 对照净收益

```json
[
  {
    "base": "G0",
    "lambda_z": 16,
    "delta_psnr_y_mean": null,
    "delta_coverage": 0,
    "byte_saving_mean_percent": -94.19203978251413,
    "saving_coverage": 3
  },
  {
    "base": "G0",
    "lambda_z": 128,
    "delta_psnr_y_mean": null,
    "delta_coverage": 0,
    "byte_saving_mean_percent": -97.47277890327832,
    "saving_coverage": 3
  },
  {
    "base": "G1",
    "lambda_z": 16,
    "delta_psnr_y_mean": 1.1625497812283438,
    "delta_coverage": 3,
    "byte_saving_mean_percent": -2.9342118994265864,
    "saving_coverage": 4
  },
  {
    "base": "G1",
    "lambda_z": 128,
    "delta_psnr_y_mean": 1.0531850100132392,
    "delta_coverage": 9,
    "byte_saving_mean_percent": 1.175286414848889,
    "saving_coverage": 4
  }
]
```

## 历史 H.264 同质量字节比参考

比值<1表示G2更小；使用历史H264 medium多QP记录，非本轮重编码。

```json
[
  {
    "lambda_z": 16,
    "coverage": 0,
    "median_byte_ratio": null,
    "mean_byte_ratio": null
  },
  {
    "lambda_z": 128,
    "coverage": 0,
    "median_byte_ratio": null,
    "mean_byte_ratio": null
  }
]
```

## 判断与后续

两点2000步只支持有限预算下的机制验证，不能代表收敛后的上限。先依据G2/G1实测净收益及覆盖率增加码率点与训练步数，再评估MV/Skip头；本轮不直接追加复杂头或像素微调。所有权重与码流留存113Server的本实验artifacts目录。

## 相同lambda直接配对（不等同于同质量比较）

- lambda=16：G2-G1平均PSNR-Y +0.835 dB，逐视频省字节均值-8.13%，同时不降质且不增码率3/18。
- lambda=128：G2-G1平均PSNR-Y +0.360 dB，逐视频省字节均值+0.51%，同时不降质且不增码率6/18。

若G2相对G1没有稳定的同质量省码率，不能宣称已证明纯时序增益。当前先扩充训练预算与RD点，暂不接入MV/Skip；负向与不覆盖结果均保留。
