"""Plot measured Zstd curves and the fixed-symbol entropy comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from statistics import mean
from summarize import OUT, main, BUDGETS

main()
with (OUT/"curve.csv").open() as f:
    rows=list(csv.DictReader(f))
with (OUT/"entropy.csv").open() as f:
    entropy=list(csv.DictReader(f))
fig,axes=plt.subplots(1,3,figsize=(14,4.8))
fig.subplots_adjust(left=.06,right=.985,top=.72,bottom=.23,wspace=.27)
fig.text(.06,.92,"E2.10    |    Latent compression across five file budgets",weight="bold",size=16,color="#142F46")
fig.text(.06,.84,"832 × 480   /   17 frames per clip   /   Quality curves: 17 clips at 35 kB, 18 elsewhere   /   Entropy: 18 clips per budget",size=10,color="#445E70")
for ax in axes:
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BCCAD2")
    ax.grid(axis="y",color="#E2E8EC")
    ax.set_axisbelow(True)
    ax.set_xticks([b/1000 for b in BUDGETS])
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.set_xlabel("File budget (kB)",labelpad=8)
for ax,metric,title in zip(axes,["psnr_y","lpips"],["PSNR-Y (dB)   ↑","LPIPS   ↓"]):
    for method,name,c,m in [("channel_i8","Uniform","#75889A","o"),("delta_all","Temporal","#CA6729","s"),("delta_x","Temporal + horizontal","#006F75","^")]:
        data=[r for r in rows if r["method"]==method]
        ax.plot([int(r["budget"])/1000 for r in data],[float(r[metric]) for r in data],
                color=c,marker=m,label=name,lw=2)
    ax.set_title(title,loc="left",fontsize=11,weight="bold")
axes[1].set_yscale("log")
axes[1].set_title("LPIPS (log scale)   ↓",loc="left",fontsize=11,weight="bold")
axes[2].set_title("rANS byte savings vs. Zstd",loc="left",fontsize=11,weight="bold")
for b in BUDGETS:
    y=mean(100*(1-int(r["rans"])/int(r["zstd"])) for r in entropy if int(r["budget"])==b)
    axes[2].bar(b/1000,y,width=28,color="#345F90")
    axes[2].text(b/1000,y+.5,f"{y:.1f}%",ha="center",fontsize=9)
axes[2].set_ylim(0,30)
axes[2].set_xlabel("Source budget (kB)",labelpad=8)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.05,.015),ncol=3,frameon=False,fontsize=9)
fig.text(.69,.055,"Identical quantized values, including side data",size=9,color="#445E70")
fig.savefig(OUT/"curves.png",dpi=180)
fig.savefig(OUT/"curves.pdf")
