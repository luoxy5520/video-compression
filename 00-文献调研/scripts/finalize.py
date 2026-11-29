from pathlib import Path
import csv,json,hashlib
R=Path(__file__).resolve().parents[1]
p=R/'literature_matrix.csv';rows=list(csv.DictReader(p.open()));fields=list(rows[0])
extras=[('CompressAI','CompressAI official training tutorial and v1.2.8 implementation','InterDigital Communications','software documentation','https://interdigitalinc.github.io/CompressAI/tutorials/tutorial_train.html','https://github.com/InterDigitalInc/CompressAI','训练/熵编码软件'),('VCU2021','Warehouse-Scale Video Acceleration: Co-design and Deployment in the Wild','见Google原始出版页作者完整列表','ASPLOS 2021','https://research.google/pubs/warehouse-scale-video-acceleration-co-design-and-deployment-in-the-wild/','NR','规模部署/标准编码硬件'),('GenVC2026','Generative Video Compression with Adaptive Score Distillation','Naifu Xue; Zhaoyang Jia; Haosen Li; Zihan Zheng; Jiahao Li; Bin Li; Xiaoyi Zhang; Qi Meng; Yuan Zhang; Yan Lu','Microsoft Research publication page, July 2026','https://www.microsoft.com/en-us/research/publication/generative-video-compression-with-adaptive-score-distillation/','NR','一步生成视频codec')]
for i,title,a,v,u,c,cat in extras:
 if any(r['Paper_ID']==i for r in rows):continue
 d={k:'NR' for k in fields};d.update(Paper_ID=i,Title=title,Year='2021' if i=='VCU2021' else '2026（访问）',Authors=a,Venue=v,Paper_URL=u,Code_URL=c,Research_Category=cat,Evidence_Level='原始官方文档；本轮未复现',Evidence_Location='papers/'+{'CompressAI':'compressai_tutorial.txt','VCU2021':'google_vcu.txt','GenVC2026':'genvc.txt'}[i],Limitations='非统一codec基准；细节见正文')
 rows.append(d)
with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
with (R/'references.bib').open('a') as f:
 for i,t,a,v,u,c,cat in extras:f.write('\n@misc{'+i+', title={'+t+'}, howpublished={'+v+'}, url={'+u+'}, note={Accessed 2026-11-29}}\n')
# One-file reading version, retain relative links rooted here
chapters=sorted(R.glob('[0-1][0-9]_*.md'))
(R/'完整调研报告.md').write_text('# 生成式视频压缩与 DiT 协同加速：完整报告\n\n检索日期2026-11-29。独立章节与证据表是可追溯主记录。本文件汇总阅读，不新增数据。\n\n'+'\n\n---\n\n'.join(p.read_text() for p in chapters))
# Ensure sensitive model artifacts were never copied
assert not list(R.rglob('*.pt')) and not list(R.rglob('*.pth'))
(R/'file_manifest.json').write_text(json.dumps([{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(R.rglob('*')) if p.is_file() and p.name!='file_manifest.json'],ensure_ascii=False,indent=2))
print('final database records:',len(rows))
