import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summarize import OUT, main, FIXED

main()
with (OUT/"curve.csv").open() as f:
    rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(11.6,5.2))
fig.subplots_adjust(left=.08,right=.97,top=.73,bottom=.24,wspace=.26)
fig.text(.07,.92,"E2.11    |    Reconstruction quality at matched file budgets",fontsize=15,weight="bold",color="#123a51")
fig.text(.07,.84,"18 development clips   ·   832 × 480   ·   17 frames   ·   Tick labels show matched clips per budget",fontsize=10,color="#435a70")
for ax,metric,title in zip(axes,["psnr_y","lpips"],["Luma PSNR (dB)   ↑","LPIPS (log scale)   ↓"]):
    ax.set_title(title,loc="left",fontsize=11,weight="bold")
    ax.grid(axis="y",color="#dce4ed")
    ax.spines[["right","top","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b1bfca")
    ax.tick_params(length=0,pad=6)
    for key,name,color,mark in [
        ("channel_i8","Uniform · Zstd","#818e9d","o"),("delta_all","Temporal · Zstd","#99682b","s"),
        ("delta_x","Temporal + horizontal · Zstd","#386d9e","^"),("rans","Adaptive · rANS","#00785e","D")]:
        a=[r for r in rows if r["method"]==key]
        ax.plot([int(r["budget"])/1000 for r in a],[float(r[metric]) for r in a],
                color=color,marker=mark,label=name,lw=2.5 if key=="rans" else 1.6,ms=5)
    ax.set_xticks([int(b)/1000 for b in FIXED],[f"{int(b)//1000}\n(n={r['n']})" for b,r in zip(FIXED,a)])
    ax.set_xlabel("Budget per clip (kB)")
axes[1].set_yscale("log")
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=9)
for ext in ("png","pdf"):
    fig.savefig(OUT/("curves."+ext),dpi=180)
