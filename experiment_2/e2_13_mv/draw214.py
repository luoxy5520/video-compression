import csv,sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
colors={'H':'#34324b','B':'#d97706','T':'#3095cd','V':'#00765f'}
names={'H':'H.264 medium','B':'E2.13-B','T':'4 × 4','V':'2 × 2 + fallback'}
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':9,'pdf.fonttype':42})
with PdfPages('curves214.pdf') as pdf:
    for split in ['dev','test']:
        data=defaultdict(list)
        for r in csv.DictReader(open(split+'.csv')):data[r['sample']].append(r)
        samples=sorted(data)
        for start in range(0,len(samples),6):
            fig,axes=plt.subplots(6,2,figsize=(11.7,15.5))
            fig.subplots_adjust(left=.15,right=.96,top=.89,bottom=.055,hspace=.50,wspace=.23)
            fig.text(.045,.966,'E2.14   /   '+('Development' if split=='dev' else 'Held-out')+'   /   Rate–distortion curves',fontsize=19,weight='bold')
            fig.text(.045,.94,'Measured file sizes in decimal KB. Points show decoded quality. Lines connect operating points for the same clip.',fontsize=10)
            for i,s in enumerate(samples[start:start+6]):
                for j,(key,title) in enumerate([('psnr','Luma PSNR (dB)   ↑'),('lpips','LPIPS   ↓')]):
                    ax=axes[i,j]
                    for k in 'HBTV':
                        pts=sorted((float(r['bytes'])/1000,float(r[key])) for r in data[s] if r['codec']==k)
                        ax.plot(*zip(*pts),marker=dict(H='o',B='s',T='^',V='D')[k],color=colors[k],label=names[k],markersize=4,markerfacecolor='none' if k!='V' else colors[k],lw=1.3,linestyle='--' if k=='B' else '-')
                    ax.grid(alpha=.18)
                    ax.yaxis.set_major_locator(MaxNLocator(5))
                    if not j:ax.text(-.34,.5,s,transform=ax.transAxes,weight='bold',fontsize=9)
                    if i==0:ax.set_title(title,loc='left',fontsize=11,weight='bold')
                    if i==5:ax.set_xlabel('File size (KB)')
            fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc='upper left',bbox_to_anchor=(.04,.934),frameon=False)
            pdf.savefig(fig)
            plt.close(fig)
