#!/usr/bin/env python3
"""Plot measured MoE WorkerOP intervals. No simulated timing inputs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

COLORS={"Wait":"#2166d1","RMS norm":"#f6c445","GDN input projection":"#ff8c42",
    "Conv + SiLU":"#e66101","Scan preparation":"#b8de29","GDN scan":"#40b7ad",
    "Gated norm":"#8fd175","Output projection":"#ad64b8","QKV projection":"#d94895",
    "QK norm + RoPE":"#f08cb0","Attention":"#824cb5","Router":"#a6611a",
    "GateUp + SiLU":"#e74747","Down projection":"#309a51","EP dispatch":"#747474",
    "EP return":"#404040","EP combine":"#9b9b9b"}


def category(op):
    for key,label in (("moe_gate_up","GateUp + SiLU"),("moe_down","Down projection"),
        ("router","Router"),("gdn_input","GDN input projection"),("gdn_conv","Conv + SiLU"),
        ("gdn_scan_prep","Scan preparation"),("gdn_scan","GDN scan"),("gdn_gate_norm","Gated norm"),
        ("qk_norm","QK norm + RoPE"),("qkv_proj","QKV projection"),("full_attn","Attention"),
        ("out_proj","Output projection"),("rmsnorm","RMS norm"),("rms_norm","RMS norm"),
        ("core_ep_weighted_accumulate","EP combine"),("core_ep_emit_cohort","EP combine"),
        ("dispatch","EP dispatch"),("return","EP return"),("combine","EP combine")):
        if key in op.lower(): return label
    return op


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    report=json.loads((a.results/"report.json").read_text())
    with gzip.open(a.results/"worker_intervals.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ("rank","worker","layer","step","repeat","start_ns","end_ns"):
            r[k]=int(r[k])
        r["category"]=category(r["op"])
    workers=report["worker_count"];world=report["world"]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    selected=[s for s in report["steps"] if s["repeat"]==0 and s["label"] in ("baseline",f"help-{max(1,len(report['steps'])//2-2)}","retracted")]
    if len(selected)!=3:
        selected=[report["steps"][0],next(s for s in reversed(report["steps"]) if s["repeat"]==0 and s["label"].startswith("help-")),next(s for s in report["steps"] if s["repeat"]==0 and s["label"]=="retracted")]
    def draw(steps,filename,layer=None,zoom=None):
        fig,axes=plt.subplots(len(steps),1,figsize=(16,3.6*len(steps)),squeeze=False,layout="constrained")
        seen={"Wait"}
        for ax,step in zip(axes[:,0],steps):
            step_rows=[r for r in rows if r["step"]==step["index"] and (layer is None or r["layer"]==layer)]
            left,right=(step["start_ns"],step["end_ns"]) if layer is None else step["layer_windows"][layer][1:]
            if zoom is not None:left,right=zoom
            duration=(right-left)/1e6
            for rank in range(world):
                ax.add_patch(plt.Rectangle((0,rank-.44),duration,.88,color=COLORS["Wait"],zorder=0))
            polygons=defaultdict(list)
            for r in step_rows:
                x0=(r["start_ns"]-left)/1e6;x1=(r["end_ns"]-left)/1e6
                y0=r["rank"]-.44+.88*r["worker"]/workers;y1=y0+.88/workers
                polygons[r["category"]].append([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
            for name,points in polygons.items():
                seen.add(name)
                color=COLORS.get(name,"#d3ba8a")
                ax.add_collection(PolyCollection(points,facecolors=color,edgecolors="none",zorder=2,rasterized=True))
            for l,start,end in step["layer_windows"]:
                if layer is not None and l!=layer: continue
                x=(start-left)/1e6
                if not 0<=x<=duration:continue
                ax.axvline(x,color="black",lw=.7,zorder=3)
                ax.text(x,.99,f"| L{l}",transform=ax.get_xaxis_transform(),ha="left",va="bottom",fontsize=9)
            if layer is None and zoom is None:
                for x in (0,duration):
                    ax.axvline(x,color="black",lw=1.8,zorder=3)
                    ax.text(x,1.075,"||",transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=12)
            ax.set_xlim(-duration*.004,duration*1.004);ax.set_ylim(world-.45,-.58)
            ax.set_yticks(range(world),[f"GPU {report['physical_gpu_labels'][r]} (rank {r})" for r in range(world)])
            ax.set_xlabel(f"Time within helper activity window (ms); starts {(left-step['start_ns'])/1e6:.3f} ms into request" if zoom is not None else
                          ("Time within measured request (ms)" if layer is None else f"Time within measured layer {layer} (ms)"))
            ax.set_ylabel("GPU")
            metrics=step["occupancy"]["worker_op_utilisation"]
            scope="request"
            if layer is not None:
                metrics=[next(v for v in step["per_layer_utilisation"][r] if v["layer"]==layer)["worker_op_utilisation"] for r in range(world)]
                scope=f"layer {layer}"
            util="; ".join(f"GPU {report['physical_gpu_labels'][r]} WorkerOP {100*metrics[r]:.2f}% ({scope})" for r in range(world))
            ax.set_title(f"Step {step['index']} — {step['label']} | T={report['tokens']} | {util}",loc="left",pad=31,fontsize=11)
        legend=[Patch(facecolor=COLORS.get(k,"#d3ba8a"),label=k) for k in COLORS if k in seen]
        legend.extend(Patch(facecolor="#d3ba8a",label=k) for k in sorted(seen-COLORS.keys()))
        fig.legend(handles=legend,loc="outside lower center",ncol=6,frameon=False,fontsize=9)
        fig.suptitle("Real MoE GPU timeline — each GPU row contains one lane per persistent worker\n"
            "Colored = actual WorkerOP body; blue = worker outside a measured body. | layer start; || request step boundary.\n"
            "GPU clocks calibrated to host with bounds; CPU control gaps between panels omitted. Profiled diagnostic run.",fontsize=11)
        fig.savefig(a.output/f"{filename}.png",dpi=180)
        fig.savefig(a.output/f"{filename}.pdf")
        plt.close(fig)
    draw(selected,"gpu_timeline_per_moe_layer")
    for layer in range(report["layers"]): draw([selected[1]],f"gpu_timeline_layer_{layer}",layer)
    helper=[r for r in rows if r["step"]==selected[1]["index"] and r["rank"]>=report["base_ranks"]
            and r["category"] in ("GateUp + SiLU","Down projection")]
    if helper:
        left=min(r["start_ns"] for r in helper)-100000;right=max(r["end_ns"] for r in helper)+100000
        draw([selected[1]],"gpu_timeline_helper_zoom",zoom=(left,right))
    (a.output/"plot_manifest.json").write_text(json.dumps(dict(schema="tapid.moe.actual_worker_plot.v1",
        input_report=str(a.results/"report.json"),input_intervals=str(a.results/"worker_intervals.csv.gz"),
        step_indices=[s["index"] for s in selected],wait_semantics="each persistent worker outside an actual WorkerOP body; includes scheduling/transport/control gaps",
        utilization="sum actual WorkerOP body ns / (worker count * each GPU's explicit profile capture span)",
        layer_boundaries="first actual WorkerOP body in layer; overlapping layers are preserved",artificial_operator_times=False),indent=2)+"\n")


if __name__=="__main__": main()
