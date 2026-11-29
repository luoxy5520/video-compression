from pathlib import Path
import csv,json,hashlib,statistics
R=Path(__file__).resolve().parents[1]; P=R/'papers'; rows=[]
def add(p,metric,value,unit,location,dataset='NR',resolution='NR',hardware='NR',baseline='NR',precision='NR',frames='NR',scope='论文报告；未本轮复现',level='L1'):
 rows.append(dict(Evidence_ID='EV%03d'%(len(rows)+1),Paper_ID=p,Metric=metric,Value=value,Unit=unit,Dataset=dataset,Resolution=resolution,Frame_Count=frames,Hardware=hardware,Batch_Size='NR',Precision=precision,Baseline=baseline,Real_Bitstream='NR，代码检查与实测分开',Transfer_Included='NR',VAE_Included='NR',Scope=scope,Evidence_Level=level,Evidence_Location=location,Source_URL='https://arxiv.org/abs/'+p if p!='LOCAL' else 'papers/local_e2/deployment_benchmark.json'))
for res,e,d in [('1920x1080',153,1557),('1080x720',58,386),('640x480',25,129)]:
 for k,v in [('encode',e),('decode',d)]:add('2512.05016',k,v,'ms/frame','arXiv v2 Appendix C.3 Table7',resolution=res,hardware='A800',frames=96)
for res,e,d in [('1920x1080',194,306),('1080x720',70,112),('640x480',29,45)]:
 for k,v in [('encode',e),('decode',d)]:add('2510.09987',k,v,'ms/frame','v1 PDF p16 Appendix A.5 Table3',resolution=res,hardware='A100',frames=96)
for m,v,mac in [('analysis',1.4,30.1),('synthesis',1.4,34),('feature_extractor',2.4,53),('entropy_model',2.4,31.5),('reconstruction',2.2,56.4)]:
 add('2502.20762',m,v,'ms/frame','v2 Appendix C.3 Table5',resolution='1920x1080',hardware='A100',precision='FP16',scope='子模块不可相加为完整编解码时间')
 add('2502.20762',m+'_MAC',mac,'kMAC/pixel','v2 Appendix C.3 Table5',resolution='1920x1080',hardware='A100')
for metric,v in [('encode',125.2),('decode',112.8)]:add('2502.20762',metric,v,'fps','v2 §5/Table1',hardware='A100',resolution='1920x1080',precision='FP16',scope='真实熵编码与推理重叠；不含VAE/DiT')
for d,vals in {'HEVC-B':[-89.4,-94.5],'MCL-JCV':[-90.8,-96.2],'UVG':[-86.5,-96.1]}.items():
 for metric,v in zip(['BD-rate-LPIPS-VGG','BD-rate-DISTS'],vals):add('2512.05016',metric,v,'percent','v2 §4.1 Table3',dataset=d,baseline='VVC',frames=96,scope='RGB/low-delay；积分区间数值NR；不外推H264')
for d,vals in {'UVG':[-92.4,-88.8],'MCL-JCV':[-91.1,-90.2],'HEVC-B':[-91,-89.3]}.items():
 for metric,v in zip(['BD-rate-DISTS','BD-rate-LPIPS'],vals):add('2510.09987',metric,v,'percent','v1 PDF p16 Table4',dataset=d,baseline='VTM17',frames=96,scope='RGB；积分区间数值NR')
for precision,v in [('FP16',-21),('INT16',-18.3)]:add('2502.20762','BD-rate',v,'percent','v2 Appendix C.5 Table6',dataset='六数据集平均',baseline='VTM17',precision=precision,scope='YUV420，intra-period=-1；不可换算为H264收益')
for metric,v in [('encode',123.1),('decode',55.1)]:add('2608.04891',metric,v,'fps','§6 Table1/Complexity Analysis',hardware='RTX4090',resolution='1920x1080',scope='正文与表1指定4090，结论写3090存在内部不一致；采用表格口径')
for metric,v in [('BD-rate-DISTS',12.4),('BD-rate-LPIPS',48.8)]:add('2608.04891',metric,v,'percent saving','Abstract；比较Table1',baseline='GLC-Video',scope='作者报告节省，未重算积分')
for metric,v in [('BD-rate-LPIPS',-13.4),('BD-rate-DISTS',-1.9),('BD-rate-PSNR',-18)]:add('2608.04891',metric,v,'percent','Table2 Deeper De-Tokenizer',dataset='HEVC-B',baseline='full GVC-RT',hardware='RTX4090',scope='更深detokenizer，decoder FPS44.1；full消融表55.0，勿混为55.1')
for metric,v in [('full_decoder',55.0),('deeper_decoder',44.1)]:add('2608.04891',metric,v,'fps','Table2',dataset='HEVC-B',hardware='RTX4090')
add('2207.05894','bitrate_saving',18.2,'percent','Abstract',dataset='UVG',baseline='VTM最高压缩配置',scope='原摘要数值；详细积分范围未提取，不作H264等PSNR结论')
# real local timing mean, no new model runs
bench=json.loads((P/'local_e2/deployment_benchmark.json').read_text())
for b in bench:
 vid=Path(b['video']).parent.name
 for k in b['codec_samples'][0]:
  if k.endswith('seconds'):
   add('LOCAL',k,statistics.mean(x[k] for x in b['codec_samples']),'s/clip','deployment_benchmark.json/'+vid+'/codec_samples',dataset='历史开发视频 '+vid,resolution='832x480',frames=17,level='L4',scope='历史5次均值；非本轮复现实测；无Prompt/DiT；原scope见JSON')
 for k in ['gpu_latent_to_h264_seconds','two_ends_seconds']:
  add('LOCAL',k,statistics.mean(x[k] for x in b['h264_samples']),'s/clip','deployment_benchmark.json/'+vid+'/h264_samples',dataset='历史开发视频 '+vid,resolution='832x480',frames=17,level='L4',scope='相近PSNR容差0.5dB；非严格同质量；存在其他GPU服务')
def save(name,rs):
 with (R/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
save('metrics_long.csv',rows);save('evidence_index.csv',[{k:r[k] for k in ['Evidence_ID','Paper_ID','Metric','Evidence_Level','Evidence_Location','Source_URL','Scope']} for r in rows])
files=[]
for p in P.rglob('*'):
 if p.is_file():files.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size})
(R/'source_hashes.json').write_text(json.dumps(files,indent=2))
# local H264 distribution for every method, retain losses
rs=list(csv.DictReader((P/'local_e2/h264_matched_quality_comparison.csv').open()));summary=[]
for name in sorted(set(r['method'] for r in rs)):
 a=[1-float(r['saving_fraction']) for r in rs if r['method']==name]
 summary.append(dict(method=name,support=len(a),total=18,mean_ratio=statistics.mean(a),median_ratio=statistics.median(a),variance_ratio=statistics.variance(a) if len(a)>1 else 0,worst_ratio=max(a),wins=sum(x<1 for x in a),unsupported=18-len(a)))
save('h264_distribution_summary.csv',summary)
print('metrics',len(rows),'source hashes',len(files))
