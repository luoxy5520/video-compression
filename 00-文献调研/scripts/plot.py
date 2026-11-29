from pathlib import Path
import csv,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
def save(name):
 plt.tight_layout();plt.savefig(F/(name+'.svg'));plt.savefig(F/(name+'.png'),dpi=180);plt.close()
def boxes(name,title,items):
 fig,ax=plt.subplots(figsize=(11,5));ax.axis('off');ax.set_title(title)
 for i,(head,body) in enumerate(items):
  x=.02+(i%3)*.33;y=.87-(i//3)*.38
  ax.text(x,y,head+'\n\n'+body,transform=ax.transAxes,va='top',bbox=dict(boxstyle='round,pad=.7',facecolor='#e9f1f7',edgecolor='#50718a'),fontsize=10)
 save(name)
boxes('01_taxonomy','Codec taxonomy — mechanism, not measured ranking',[('Standard codecs','AVC / HEVC / VVC / AV1'),('RD neural codecs','DCVC / HEM / RT'),('Generative codecs','GAN / tokenizer / diffusion'),('Pixel input','VAE encode -> latent codec'),('Existing DiT latent','Direct symbols -> bitstream'),('Joint generation','Rate-aware budget: hypothesis')])
boxes('02_dataflow','System boundaries',[('Pixel baseline sender','DiT -> VAE decode -> x264'),('Latent sender','DiT -> learned codec -> rANS'),('Latent receiver','rANS -> synthesis -> VAE decode'),('GNVC receiver','codec -> diffusion refinement\n-> VAE decode'),('GLVC receiver','codec -> out-loop head\n-> tokenizer decode'),('Accounting','main + hyper + side + header\nWeights: cold / shared')])
mods=['Analysis','Synthesis','Feature extractor','Entropy model','Reconstruction'];ms=[1.4,1.4,2.4,2.4,2.2]
plt.figure(figsize=(8,4));plt.barh(mods,ms);plt.xlabel('Module latency (ms / 1080p frame)');plt.title('DCVC-RT, A100 — Table 5\nModule times are not additive end-to-end latency');save('03_latency_breakdown')
rs=list(csv.DictReader((R/'papers/local_e2/method_summary.csv').open()))
plt.figure(figsize=(8,5))
for prefix,label in [('H264','H.264'),('uniform','Uniform'),('P3','P3 variants')]:
 a=[r for r in rs if r['method'].startswith(prefix)]
 if not a and prefix=='uniform':a=[r for r in rs if 'Uniform' in r['method'] or 'uniform' in r['method']]
 if a:plt.scatter([float(r['mean_kbps']) for r in a],[float(r['mean_psnr_y']) for r in a],label=label)
plt.xscale('log');plt.xlabel('Mean actual bitrate (kb/s)');plt.ylabel('Mean PSNR-Y (dB)');plt.legend();plt.title('Historical E2 development set: 18 clips\nDescriptive means; not paired interpolation or BD-rate');save('04_rate_distortion')
boxes('05_rate_perception','Rate–perception evidence: no fabricated curve',[('GNVC-VD','RGB / 96 frames / VVC anchor\nLPIPS-VGG + DISTS tables'),('GLVC','RGB / 96 frames / VTM anchor\nLPIPS + DISTS tables'),('E2 local data','PSNR-Y available\nLPIPS / DISTS: missing'),('Do not pool','Different tests and metrics\nNo common raw RD points'),('Required next','Matched videos / bitrate sweep\nLPIPS variant fixed'),('Interpretation','Perceptual realism does not\nprove pixel reconstruction')])
plt.figure(figsize=(7,4));plt.scatter([1000/55,1000/44.1],[0,-13.4],s=80);plt.annotate('Full',(1000/55,0));plt.annotate('Deeper head',(1000/44.1,-13.4));plt.xlabel('Decoder ms/frame (reciprocal of reported FPS)');plt.ylabel('BD-rate on LPIPS vs full (%)');plt.title('GVC-RT Table 2, RTX 4090, HEVC-B\nL4 reciprocals; original 55.0 / 44.1 FPS');save('06_quality_runtime')
b=json.loads((R/'papers/local_e2/deployment_benchmark.json').read_text());plt.figure(figsize=(8,5))
for item in b:
 n=Path(item['video']).parent.name
 x=item['kbps'];y=statistics.mean(a['post_dit_two_ends_seconds'] for a in item['codec_samples']);plt.scatter(x,y,label=n+' codec')
 h=item['h264_selected'];hx=h['bytes']*8/(17/16)/1000;hy=statistics.mean(a['two_ends_seconds'] for a in item['h264_samples']);plt.scatter(hx,hy,marker='x',label=n+' H264')
plt.xlabel('Actual kb/s');plt.ylabel('Post-DiT two-end wall-clock sum (s/clip)');plt.title('Historical E2: two illustrative videos, not a Pareto frontier\nH264 QP selected within 0.5 dB; network excluded');plt.legend(fontsize=8);save('07_bitrate_latency')
boxes('08_denoising_data_gap','Denoising steps vs final compressed quality — no joint data',[('Available','Caching papers: generation metrics'),('Different task','ADE-GVC: receiver entry point'),('Missing','Generation steps x actual bytes\nx fixed-reference distortion'),('Experiment','5 / 10 / 15 / 20 steps'),('Separate','Reschedule vs trajectory truncation'),('Report','Generation / codec / total errors\nNo estimated result plotted')])
boxes('09_opportunities','DiT / codec co-design opportunity map',[('Condition encoder','Prompt caching: measure first'),('DiT trajectory','Rate-aware step/cache policy'),('Token / channels','Sensitivity -> hardware groups'),('Sender boundary','Remove VAE decode / RGB writes'),('Codec state','Closed-loop context + CDF fusion'),('Receiver boundary','Head / VAE / model cold start')])
plt.figure(figsize=(7,5));plt.scatter([2,3,5],[5,4,4],s=[150,150,150]);
for x,y,t in [(2,5,'1. Entropy pipeline'),(3,4,'2. Closed-loop context'),(5,4,'3. Rate-aware DiT')]:plt.annotate(t,(x,y),xytext=(4,8),textcoords='offset points')
plt.xlim(1,6.5);plt.ylim(1,6);plt.xticks(range(1,7));plt.yticks(range(1,6));plt.xlabel('Implementation / experiment cost (ordinal)');plt.ylabel('Potential hardware value (ordinal)');plt.title('Qualitative priorities — L5 analyst judgement\nOrdinal scores are not measured performance');save('10_priority_matrix')
print('10 SVG + 10 PNG figures')
