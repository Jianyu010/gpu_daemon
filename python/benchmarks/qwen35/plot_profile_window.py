#!/usr/bin/env python3
"""Plot the measured single-card prefill Window smoke; never an EP8 claim."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from plot_worker_timeline import COLORS,category

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--intervals',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    report=json.loads(a.report.read_text());profile=report['profile']
    if not report['passed']:raise ValueError('a passing complete capture is required')
    with a.intervals.open() as f:rows=list(csv.DictReader(f))
    for row in rows:
        for key in ('worker','request','start_ns','end_ns','device_start_ns'):row[key]=int(row[key])
    offset=rows[0]['start_ns']-rows[0]['device_start_ns']
    start=profile['capture_start_ns']+offset;end=profile['capture_end_ns']+offset
    if end<=start:raise ValueError('invalid Window span')
    workers=report['worker_count'];span=(end-start)/1e6
    fig,ax=plt.subplots(figsize=(14,3.4),layout='constrained')
    ax.add_patch(plt.Rectangle((0,-.45),span,.9,color=COLORS['Wait']))
    polys=defaultdict(list)
    for row in rows:
        x0=(row['start_ns']-start)/1e6;x1=(row['end_ns']-start)/1e6
        y0=-.45+.9*row['worker']/workers;y1=y0+.9/workers
        polys[category(row['op'])].append([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
    for name,points in polys.items():ax.add_collection(PolyCollection(points,facecolor=COLORS.get(name,'#d3ba8a'),edgecolor='none',rasterized=True))
    for i,request in enumerate(sorted({row['request'] for row in rows})):
        x=(min(row['start_ns'] for row in rows if row['request']==request)-start)/1e6
        ax.axvline(x,color='black',lw=1.0)
        ax.text(x,.95,f'|| step {i}',transform=ax.get_xaxis_transform(),va='bottom',fontsize=9)
        ax.text(x,.83,'| L0',transform=ax.get_xaxis_transform(),va='bottom',fontsize=8)
    ax.set_xlim(0,span);ax.set_ylim(-.55,.9)
    ax.set_yticks([0],[f"GPU {report['physical_gpu']} (rank 0)"])
    ax.set_xlabel('Time within explicit prefill Window (ms)');ax.set_ylabel('GPU')
    fraction=report['interval_body_ns']/(workers*profile['capture_span_ns'])
    ax.set_title(f"Prefill Window regression: layer 0, T4, two requests; WorkerOP {fraction:.2%}\n"
                 f"{report['actual_body_intervals']:,} paired bodies = aggregate jobs; one lane per worker",loc='left',pad=26)
    names=['Wait',*polys]
    fig.legend(handles=[Patch(facecolor=COLORS.get(name,'#d3ba8a'),label=name) for name in names],loc='outside lower center',ncol=6,fontsize=8,frameon=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):fig.savefig(a.output.with_suffix(suffix),dpi=180)
    plt.close(fig)
if __name__=='__main__':main()
