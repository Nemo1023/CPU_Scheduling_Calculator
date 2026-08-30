"""
CPU Scheduling Algorithm Simulator v2
=======================================
Run:   python cpu_scheduler_v2.py
Open:  http://localhost:5000

Requirements:  pip install flask matplotlib
"""

from flask import Flask, request, jsonify, render_template_string
import io, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

# ══════════════════════════════════════════
#  IDLE GAP INJECTION
# ══════════════════════════════════════════
def inject_idle(gantt):
    if not gantt:
        return gantt
    full = []
    for i, seg in enumerate(gantt):
        if i == 0 and seg["start"] > 0:
            full.append({"pid": "IDLE", "start": 0, "end": seg["start"]})
        elif i > 0 and seg["start"] > gantt[i-1]["end"]:
            full.append({"pid": "IDLE", "start": gantt[i-1]["end"], "end": seg["start"]})
        full.append(seg)
    return full

# ══════════════════════════════════════════
#  FCFS
# ══════════════════════════════════════════
def fcfs(processes):
    procs = sorted(processes, key=lambda p: (p["at"], p["pid"]))
    time, gantt, result = 0, [], []
    for p in procs:
        if time < p["at"]:
            time = p["at"]
        start = time
        ct = time + p["bt"]
        gantt.append({"pid": p["pid"], "start": start, "end": ct})
        result.append({**p, "ct": ct, "tt": ct - p["at"],
                        "wt": ct - p["at"] - p["bt"], "rt": start - p["at"]})
        time = ct
    return result, inject_idle(gantt)

# ══════════════════════════════════════════
#  SJF  (non-preemptive)
# ══════════════════════════════════════════
def sjf(processes):
    procs = [{**p, "done": False} for p in processes]
    time, gantt, result, done = 0, [], [], 0
    n = len(procs)
    while done < n:
        avail = [p for p in procs if not p["done"] and p["at"] <= time]
        if not avail:
            time += 1; continue
        p = min(avail, key=lambda x: (x["bt"], x["at"], x["pid"]))
        start = time; ct = time + p["bt"]
        gantt.append({"pid": p["pid"], "start": start, "end": ct})
        result.append({**p, "ct": ct, "tt": ct - p["at"],
                        "wt": ct - p["at"] - p["bt"], "rt": start - p["at"]})
        p["done"] = True; time = ct; done += 1
    return result, inject_idle(gantt)

# ══════════════════════════════════════════
#  SRTF  (Shortest Remaining Time First)
#  Preemptive version of SJF — tick-by-tick.
#  At every time unit pick the process with
#  the smallest remaining burst. A newly
#  arrived shorter process immediately
#  preempts the running one.
# ══════════════════════════════════════════
def srtf(processes):
    if not processes:
        return [], []
    procs   = [{**p, "remaining": p["bt"], "first_run": -1, "ct": -1} for p in processes]
    ceiling = max(p["at"] for p in procs) + sum(p["bt"] for p in procs) + 5
    time, gantt, done = 0, [], 0
    n = len(procs)

    while done < n and time <= ceiling:
        avail = [p for p in procs if p["remaining"] > 0 and p["at"] <= time]
        if not avail:
            # CPU idle — one unit slot
            gantt.append({"pid": "IDLE", "start": time, "end": time + 1})
            time += 1
            continue

        # pick process with shortest remaining time; tie-break by AT then PID
        best = min(avail, key=lambda x: (x["remaining"], x["at"], x["pid"]))

        if best["first_run"] == -1:
            best["first_run"] = time

        # append exactly one 1-unit slot per tick
        gantt.append({"pid": best["pid"], "start": time, "end": time + 1})

        best["remaining"] -= 1
        time += 1
        if best["remaining"] == 0:
            best["ct"] = time
            done += 1

    result = []
    for p in procs:
        ct = p["ct"]
        result.append({**p, "ct": ct, "tt": ct - p["at"],
                        "wt": ct - p["at"] - p["bt"], "rt": p["first_run"] - p["at"]})
    return result, gantt   # every slot is exactly 1 unit wide

# ══════════════════════════════════════════
#  PRIORITY  — fully PREEMPTIVE (tick-by-tick)
#  lower number = higher priority  (order="low")
#  higher number = higher priority (order="high")
# ══════════════════════════════════════════
def priority_sched(processes, order):
    if not processes:
        return [], []
    procs = [{**p, "remaining": p["bt"], "first_run": -1, "ct": -1} for p in processes]
    ceiling = max(p["at"] for p in procs) + sum(p["bt"] for p in procs) + 5
    time, last_pid, seg_start = 0, None, 0
    raw_gantt, done = [], 0
    n = len(procs)

    while done < n and time <= ceiling:
        avail = [p for p in procs if p["remaining"] > 0 and p["at"] <= time]
        if not avail:
            # CPU idle
            if last_pid != "IDLE":
                if last_pid is not None:
                    raw_gantt.append({"pid": last_pid, "start": seg_start, "end": time})
                last_pid, seg_start = "IDLE", time
            time += 1
            continue

        if order == "low":
            best = min(avail, key=lambda x: (x["priority"], x["at"], x["pid"]))
        else:
            best = max(avail, key=lambda x: (x["priority"], -x["at"], -x["pid"]))

        if best["pid"] != last_pid:
            if last_pid is not None:
                raw_gantt.append({"pid": last_pid, "start": seg_start, "end": time})
            last_pid, seg_start = best["pid"], time

        if best["first_run"] == -1:
            best["first_run"] = time

        best["remaining"] -= 1
        time += 1
        if best["remaining"] == 0:
            best["ct"] = time
            done += 1

    if last_pid is not None:
        raw_gantt.append({"pid": last_pid, "start": seg_start, "end": time})

    # merge consecutive same-pid segments
    merged = []
    for seg in raw_gantt:
        if merged and merged[-1]["pid"] == seg["pid"] and merged[-1]["end"] == seg["start"]:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(dict(seg))

    result = []
    for p in procs:
        ct = p["ct"]
        result.append({**p, "ct": ct, "tt": ct - p["at"],
                        "wt": ct - p["at"] - p["bt"], "rt": p["first_run"] - p["at"]})
    return result, merged   # IDLE already embedded in merged

# ══════════════════════════════════════════
#  ROUND ROBIN
# ══════════════════════════════════════════
def round_robin(processes, quantum):
    procs = [{**p, "remaining": p["bt"], "first_run": -1}
             for p in sorted(processes, key=lambda x: (x["at"], x["pid"]))]
    time, gantt, result = 0, [], []
    queue, in_q, idx = [], set(), 0

    def enqueue(t):
        nonlocal idx
        while idx < len(procs) and procs[idx]["at"] <= t:
            if procs[idx]["pid"] not in in_q:
                queue.append(procs[idx]); in_q.add(procs[idx]["pid"])
            idx += 1

    enqueue(0)
    if not queue and idx < len(procs):
        time = procs[0]["at"]; enqueue(time)

    while queue or idx < len(procs):
        if not queue:
            time = procs[idx]["at"]; enqueue(time); continue
        p = queue.pop(0)
        if p["first_run"] == -1: p["first_run"] = time
        ex = min(p["remaining"], quantum)
        gantt.append({"pid": p["pid"], "start": time, "end": time + ex})
        time += ex; p["remaining"] -= ex; enqueue(time)
        if p["remaining"] > 0:
            queue.append(p)
        else:
            ct = time
            result.append({**p, "ct": ct, "tt": ct - p["at"],
                            "wt": ct - p["at"] - p["bt"],
                            "rt": p["first_run"] - p["at"]})
    return result, inject_idle(gantt)

# ══════════════════════════════════════════
#  GANTT CHART  →  PNG base64
#  Light academic theme
# ══════════════════════════════════════════
PROC_COLORS = [
    "#2E5FA3","#D4622A","#3A7D44","#8B3A8B","#B5651D",
    "#1F7A8C","#C0392B","#2980B9","#8E44AD","#16A085",
]
IDLE_COLOR = "#BDBDBD"
BG_COLOR   = "#FAFAF5"

def build_gantt(segments, pids):
    if not segments:
        return ""
    total    = segments[-1]["end"]
    cmap     = {pid: PROC_COLORS[i % len(PROC_COLORS)] for i, pid in enumerate(pids)}
    fig_w    = max(16, total * 0.52)
    fig, ax  = plt.subplots(figsize=(fig_w, 5.2))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    for seg in segments:
        w     = seg["end"] - seg["start"]
        color = IDLE_COLOR if seg["pid"] == "IDLE" else cmap.get(seg["pid"], "#999")
        lbl   = "IDLE" if seg["pid"] == "IDLE" else f'P{seg["pid"]}'
        fc    = "#444444" if seg["pid"] == "IDLE" else "#FFFFFF"
        ax.barh(0, w, left=seg["start"], height=0.88,
                color=color, edgecolor="#222222", linewidth=1.4)
        if w > 0:
            ax.text(seg["start"] + w/2, 0, lbl,
                    ha="center", va="center",
                    fontsize=20,
                    fontweight="bold", color=fc,
                    fontname="Times New Roman")

    # boundaries as ticks
    bounds = sorted({s["start"] for s in segments} | {s["end"] for s in segments})
    if len(bounds) > 22:
        step   = max(1, total // 18)
        bounds = list(range(0, total+1, step))
        if bounds[-1] != total: bounds.append(total)

    ax.set_xticks(bounds)
    ax.set_xticklabels([str(t) for t in bounds],
                       fontsize=20, color="#333", fontweight="bold",
                       fontname="Times New Roman")
    ax.set_yticks([])
    for sp in ["top","right","left"]: ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#777")
    ax.tick_params(axis="x", direction="out", length=5, colors="#333")
    ax.set_xlim(0, total); ax.set_ylim(-0.65, 0.65)
    plt.tight_layout(pad=0.8)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close()
    return b64

# ══════════════════════════════════════════
#  FLASK
# ══════════════════════════════════════════
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/simulate", methods=["POST"])
def simulate():
    d         = request.json
    algo      = d.get("algo")
    processes = d.get("processes", [])
    quantum   = int(d.get("quantum", 2))
    p_order   = d.get("priorityOrder", "low")

    if not processes:
        return jsonify({"error": "No processes provided."}), 400
    for p in processes:
        if p["bt"] < 1:
            return jsonify({"error": f"P{p['pid']}: Burst Time must be ≥ 1."}), 400
    if algo == "RR" and quantum < 1:
        return jsonify({"error": "Quantum must be ≥ 1."}), 400

    try:
        if   algo == "FCFS":     res, gantt = fcfs(processes)
        elif algo == "SJF":      res, gantt = sjf(processes)
        elif algo == "SRTF":     res, gantt = srtf(processes)
        elif algo == "PRIORITY": res, gantt = priority_sched(processes, p_order)
        elif algo == "RR":       res, gantt = round_robin(processes, quantum)
        else: return jsonify({"error": "Unknown algorithm."}), 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    pids     = [p["pid"] for p in processes]
    img      = build_gantt(gantt, pids)
    avg_tt   = round(sum(p["tt"] for p in res)/len(res), 2)
    avg_wt   = round(sum(p["wt"] for p in res)/len(res), 2)
    total_t  = gantt[-1]["end"] if gantt else 1
    busy     = sum(s["end"]-s["start"] for s in gantt if s["pid"] != "IDLE")
    cpu_util = round(busy/total_t*100, 1)
    return jsonify({
        "result":    sorted(res, key=lambda p: p["pid"]),
        "gantt_img": img,
        "avg_tt": avg_tt, "avg_wt": avg_wt, "cpu_util": cpu_util,
        "show_rt": True,
    })

# ══════════════════════════════════════════
#  HTML  — light academic, Times New Roman
# ══════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CPU Scheduling Simulator</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:#F4F1EA;
  color:#1C1C2E;
  font-family:"Times New Roman",Times,serif;
  font-size:16px;
  min-height:100vh;
}

/* ── TOP BANNER ── */
.banner{
  background:#1C1C2E;
  color:#F4F1EA;
  padding:9px 24px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  font-size:13px;
  letter-spacing:1.5px;
  text-transform:uppercase;
}
.banner-dots{display:flex;gap:7px}
.bd{
  width:11px;height:11px;border-radius:50%;
  animation:blink 2.4s infinite;
}
.bd1{background:#E63946;animation-delay:0s}
.bd2{background:#F4A261;animation-delay:.5s}
.bd3{background:#2A9D8F;animation-delay:1s}
@keyframes blink{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.7)}}

/* ── SHELL ── */
.shell{max-width:860px;margin:0 auto;padding:36px 24px 56px}

/* ── HOME HEADER ── */
.home-hdr{
  text-align:center;
  padding:40px 24px 30px;
  border-bottom:3px double #1C1C2E;
  margin-bottom:36px;
}
.dept-tag{
  display:inline-block;
  background:#1C1C2E;color:#F4F1EA;
  font-size:11px;letter-spacing:3px;text-transform:uppercase;
  padding:4px 16px;border-radius:2px;margin-bottom:16px;
}
.main-h1{
  font-size:38px;font-weight:700;line-height:1.2;
  color:#1C1C2E;margin-bottom:10px;
}
.main-h1 em{color:#E63946;font-style:normal}
.main-sub{font-size:15px;color:#666;font-style:italic;margin-bottom:20px}

/* ── ECG HEARTBEAT ── */
.ecg-wrap{display:flex;justify-content:center;margin:4px 0 2px}
.ecg-path{
  stroke:#E63946;stroke-width:2.5;fill:none;
  stroke-dasharray:300;stroke-dashoffset:300;
  animation:ecg-draw 2.8s ease-in-out infinite;
}
@keyframes ecg-draw{
  0%{stroke-dashoffset:300;opacity:1}
  65%{stroke-dashoffset:0;opacity:1}
  90%{stroke-dashoffset:0;opacity:.2}
  100%{stroke-dashoffset:300;opacity:0}
}

/* ── ALGO CARDS ── */
.algo-grid{
  display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;
  margin-bottom:32px;
}
.acard{
  background:#FDFCF7;
  border:1.5px solid #C8BFAE;
  border-top:5px solid #1C1C2E;
  border-radius:4px;
  padding:22px 20px 18px;
  cursor:pointer;text-align:left;
  transition:transform .18s,box-shadow .18s,border-top-color .18s;
  box-shadow:2px 3px 10px rgba(0,0,0,.09);
  position:relative;
}
.acard:hover{
  transform:translateY(-4px);
  box-shadow:4px 10px 22px rgba(0,0,0,.14);
  border-top-color:#E63946;
}
.acard-badge{
  display:inline-block;font-size:10px;letter-spacing:1.5px;
  text-transform:uppercase;color:#999;border:1px solid #C8BFAE;
  padding:2px 8px;border-radius:2px;margin-bottom:9px;
}
.acard-title{font-size:18px;font-weight:700;color:#1C1C2E;margin-bottom:5px}
.acard-desc{font-size:13px;color:#777;font-style:italic;line-height:1.45}
.acard-arrow{
  position:absolute;right:18px;bottom:18px;
  font-size:22px;color:#C8BFAE;
  transition:color .18s,transform .18s;
}
.acard:hover .acard-arrow{color:#E63946;transform:translateX(4px)}
.acard:nth-child(1){border-top-color:#1C1C2E}
.acard:nth-child(2){border-top-color:#2A6496}
.acard:nth-child(3){border-top-color:#2A9D8F}
.acard:nth-child(4){border-top-color:#F4A261}

/* ── FORMULA BAR ── */
.fbar{
  background:#1C1C2E;color:#F4F1EA;
  border-radius:4px;padding:13px 22px;
  display:flex;gap:30px;flex-wrap:wrap;justify-content:center;
  font-size:14.5px;line-height:1.7;
}
.fbar strong{color:#F4A261}

/* ── BACK ROW ── */
.back-row{
  display:flex;align-items:center;gap:10px;
  margin-bottom:24px;padding-bottom:14px;
  border-bottom:2px solid #C8BFAE;
  flex-wrap:wrap;
}
.btn-back{
  background:#1C1C2E;border:none;color:#F4F1EA;
  padding:8px 18px;border-radius:3px;cursor:pointer;
  font-family:"Times New Roman",serif;font-size:14px;
  transition:background .15s;
}
.btn-back:hover{background:#E63946}
.btn-new{
  background:#F4F1EA;border:1.5px solid #1C1C2E;color:#1C1C2E;
  padding:7px 16px;border-radius:3px;cursor:pointer;
  font-family:"Times New Roman",serif;font-size:14px;
  transition:all .15s;
}
.btn-new:hover{background:#1C1C2E;color:#F4F1EA}
.scr-title{
  font-size:19px;font-weight:700;color:#1C1C2E;
  margin-left:auto;
  border-bottom:2.5px solid #E63946;padding-bottom:3px;
}

/* ── OPT BOXES ── */
.opt-box{
  background:#FDFCF7;border:1.5px solid #C8BFAE;
  border-left:4px solid #2A6496;
  border-radius:3px;padding:14px 20px;margin-bottom:16px;
}
.opt-lbl{
  display:block;font-size:12px;font-weight:700;
  letter-spacing:.8px;text-transform:uppercase;
  color:#2A6496;margin-bottom:8px;
}
input[type=number]{
  background:#FFF;border:1.5px solid #C8BFAE;color:#1C1C2E;
  padding:7px 10px;border-radius:3px;font-size:15px;
  width:90px;font-family:"Times New Roman",serif;
}
input[type=number]:focus{outline:none;border-color:#2A6496}
.tog-grp{display:flex;gap:10px;flex-wrap:wrap}
.tog-btn{
  background:#FFF;border:1.5px solid #C8BFAE;color:#555;
  padding:7px 15px;border-radius:3px;cursor:pointer;
  font-family:"Times New Roman",serif;font-size:13px;
  transition:all .15s;
}
.tog-btn.on{
  background:#1C1C2E;border-color:#1C1C2E;
  color:#F4F1EA;font-weight:700;
}

/* ── PROCESS TABLE ── */
.tbl-wrap{
  overflow-x:auto;border-radius:3px;
  border:1.5px solid #C8BFAE;
  box-shadow:1px 2px 8px rgba(0,0,0,.07);
}
table{width:100%;border-collapse:collapse;font-size:15.5px}
thead th{
  padding:11px 14px;background:#1C1C2E;color:#F4F1EA;
  text-align:center;font-weight:700;
  font-size:13px;letter-spacing:.6px;
}
tbody tr:nth-child(odd){background:#FDFCF7}
tbody tr:nth-child(even){background:#F4F1EA}
tbody tr:hover{background:#EDE7D9}
tbody td{padding:9px 12px;text-align:center;border-bottom:1px solid #C8BFAE}
tbody td input{
  background:#FFF;border:1.5px solid #C8BFAE;color:#1C1C2E;
  padding:5px 8px;border-radius:3px;font-size:14px;
  width:74px;text-align:center;
  font-family:"Times New Roman",serif;
}
tbody td input:focus{outline:none;border-color:#2A6496}
.btn-rm{
  background:transparent;border:1.5px solid #C8BFAE;
  color:#E63946;padding:4px 10px;border-radius:3px;
  cursor:pointer;font-size:12px;transition:all .15s;
}
.btn-rm:hover{background:#E63946;color:#FFF;border-color:#E63946}

/* ── BOTTOM ACTIONS ── */
.btn-add{
  background:#F4F1EA;border:1.5px dashed #C8BFAE;color:#1C1C2E;
  padding:9px 20px;border-radius:3px;cursor:pointer;
  font-family:"Times New Roman",serif;font-size:14px;
  margin-top:13px;transition:all .15s;
}
.btn-add:hover{border-color:#2A6496;color:#2A6496}
.btn-run{
  margin-top:20px;
  background:linear-gradient(90deg,#1C1C2E 0%,#2A6496 100%);
  border:none;color:#F4F1EA;
  padding:14px;border-radius:3px;cursor:pointer;
  font-size:16px;font-family:"Times New Roman",serif;
  font-weight:700;width:100%;letter-spacing:1.5px;
  box-shadow:0 4px 14px rgba(28,28,46,.25);
  transition:opacity .15s;
}
.btn-run:hover{opacity:.87}
.err{color:#E63946;font-size:14px;margin-top:9px;font-style:italic}

/* ── RESULT CARDS ── */
.sec-card{
  background:#FDFCF7;border:1.5px solid #C8BFAE;
  border-radius:3px;padding:18px 20px;margin-top:16px;
  box-shadow:1px 2px 8px rgba(0,0,0,.06);
}
.sec-title{
  font-size:12px;font-weight:700;letter-spacing:2px;
  text-transform:uppercase;color:#2A6496;
  margin-bottom:12px;padding-bottom:7px;
  border-bottom:1.5px solid #C8BFAE;
  display:flex;align-items:center;gap:8px;
}
.gantt-img{max-width:100%;border-radius:3px;display:block;border:1px solid #D0C9BE}

/* ── RESULT TABLE ── */
.rtbl thead th{background:#2A6496;font-size:12.5px;letter-spacing:.5px}
.c-ct{color:#2A6496;font-weight:700}
.c-tt{color:#2A9D8F;font-weight:700}
.c-wt{color:#E63946;font-weight:700}
.c-rt{color:#F4A261;font-weight:700}
tr.avg-row td{
  background:#EDE7D9 !important;
  border-top:2px solid #C8BFAE;
  color:#666;font-style:italic;
}

/* ── SUMMARY CARDS ── */
.sum-grid{display:flex;gap:12px;margin-top:16px;flex-wrap:wrap}
.sum-card{
  flex:1;min-width:130px;
  background:#FDFCF7;border:1.5px solid #C8BFAE;
  border-radius:3px;padding:14px 18px;
  box-shadow:1px 2px 6px rgba(0,0,0,.06);
}
.sum-lbl{font-size:12px;color:#999;margin-bottom:6px;letter-spacing:.3px}
.sum-val{font-size:26px;font-weight:700;color:#1C1C2E}
.sum-unit{font-size:13px;font-weight:400;color:#AAA}
.sum-card:nth-child(1){border-top:4px solid #2A9D8F}
.sum-card:nth-child(2){border-top:4px solid #E63946}
.sum-card:nth-child(3){border-top:4px solid #2A6496}
.sum-card:nth-child(4){border-top:4px solid #F4A261}

/* ── INFO PANEL ── */
.info-panel{
  background:#FFFEF5;border:1px solid #E0D0A0;
  border-left:4px solid #F4A261;
  border-radius:3px;padding:16px 20px;
  margin-top:16px;font-size:16px;color:#444;line-height:1.8;
}
.info-panel h4{font-size:17px;font-weight:700;color:#1C1C2E;margin-bottom:6px}
.info-panel h4+h4{margin-top:10px}
.info-panel ul{padding-left:20px;margin-top:4px}
.info-panel ul li{margin-bottom:4px}

/* ── LOADER ── */
.loader{
  text-align:center;padding:44px;
  color:#888;font-size:15px;font-style:italic;
}
.spinner{
  width:34px;height:34px;margin:14px auto 0;
  border:3px solid #C8BFAE;border-top-color:#1C1C2E;
  border-radius:50%;animation:spin .8s linear infinite;
}
@keyframes spin{to{transform:rotate(360deg)}}

@media(max-width:700px){
  .algo-grid{grid-template-columns:1fr 1fr}
  .main-h1{font-size:28px}
}
@media(max-width:440px){
  .algo-grid{grid-template-columns:1fr}
}
</style>
</head>
<body>

<!-- TOP BANNER -->
<div class="banner">
  <div class="banner-dots">
    <div class="bd bd1"></div>
    <div class="bd bd2"></div>
    <div class="bd bd3"></div>
  </div>
  <span>CPU Process Scheduling Simulator &mdash; Operating System Laboratory</span>
  <div class="banner-dots">
    <div class="bd bd3"></div>
    <div class="bd bd2"></div>
    <div class="bd bd1"></div>
  </div>
</div>

<div class="shell">

<!-- ════════════════ HOME ════════════════ -->
<div id="scr-home">
  <div class="home-hdr">
    <div class="dept-tag">Department of Information &amp; Communication Technology</div>
    <h1 class="main-h1">CPU Scheduling<br><em>Algorithm</em> Simulator</h1>
    <p class="main-sub">Interactive visualisation of process scheduling &mdash; Gantt charts, timing analysis &amp; performance metrics</p>

    <!-- CPU ECG heartbeat  -->
    <div class="ecg-wrap">
      <svg width="360" height="46" viewBox="0 0 360 46">
        <line x1="0" y1="28" x2="360" y2="28" stroke="#C8BFAE" stroke-width="1.2"/>
        <polyline class="ecg-path"
          points="0,28 35,28 50,28 62,5 72,44 82,28 100,28
                  130,28 145,28 157,7 167,44 177,28 195,28
                  225,28 240,28 252,6 262,44 272,28 290,28
                  320,28 335,28 347,8 357,28 360,28"/>
      </svg>
    </div>
  </div>

  <div class="algo-grid">
    <button class="acard" onclick="sel('FCFS')">
      <div class="acard-badge">Non-Preemptive</div>
      <div class="acard-title">First Come First Serve</div>
      <div class="acard-desc">Processes run in arrival order — simple, no starvation, but convoy effect possible</div>
      <span class="acard-arrow">&#8594;</span>
    </button>
    <button class="acard" onclick="sel('SJF')">
      <div class="acard-badge">Non-Preemptive</div>
      <div class="acard-title">Shortest Job First</div>
      <div class="acard-desc">Optimal average waiting time — always picks the shortest available burst</div>
      <span class="acard-arrow">&#8594;</span>
    </button>
    <button class="acard" onclick="sel('SRTF')">
      <div class="acard-badge">Preemptive</div>
      <div class="acard-title">Shortest Remaining Time First</div>
      <div class="acard-desc">Preemptive SJF — a new arrival with shorter remaining time instantly takes the CPU</div>
      <span class="acard-arrow">&#8594;</span>
    </button>
    <button class="acard" onclick="sel('PRIORITY')">
      <div class="acard-badge">Preemptive</div>
      <div class="acard-title">Priority Scheduling</div>
      <div class="acard-desc">Best-priority process always runs; preempted immediately by higher-priority arrivals</div>
      <span class="acard-arrow">&#8594;</span>
    </button>
    <button class="acard" onclick="sel('RR')">
      <div class="acard-badge">Preemptive</div>
      <div class="acard-title">Round Robin</div>
      <div class="acard-desc">Fixed time quantum per process — fair, responsive, ideal for time-sharing systems</div>
      <span class="acard-arrow">&#8594;</span>
    </button>
  </div>

  <div class="fbar">
    <span><strong>TT</strong> &nbsp;=&nbsp; CT &minus; AT</span>
    <span><strong>WT</strong> &nbsp;=&nbsp; TT &minus; BT</span>
    <span><strong>RT</strong> &nbsp;=&nbsp; First Start &minus; AT</span>
    <span><strong>CT</strong> &nbsp;= Completion Time</span>
  </div>
</div>

<!-- ════════════════ CONFIG ════════════════ -->
<div id="scr-cfg" style="display:none">
  <div class="back-row">
    <button class="btn-back" onclick="goHome()">&#8592; Back</button>
    <div>
      <div id="cfg-title" style="font-size:19px;font-weight:700"></div>
      <div style="font-size:13px;color:#888;font-style:italic;margin-top:2px">
        Enter process data below, then click Run Simulation
      </div>
    </div>
  </div>

  <div class="opt-box" id="opt-q" style="display:none">
    <label class="opt-lbl">&#9200; Time Quantum (q)</label>
    <input type="number" id="q-in" min="1" value="2"/>
    <span style="font-size:13px;color:#888;margin-left:10px;font-style:italic">time units per slice</span>
  </div>

  <div class="opt-box" id="opt-p" style="display:none">
    <label class="opt-lbl">Priority Convention</label>
    <div class="tog-grp">
      <button class="tog-btn on" id="btn-low"  onclick="setP('low')">Lower Number = Higher Priority</button>
      <button class="tog-btn"   id="btn-high" onclick="setP('high')">Higher Number = Higher Priority</button>
    </div>
  </div>

  <div class="tbl-wrap">
    <table><thead id="th"></thead><tbody id="tb"></tbody></table>
  </div>
  <button class="btn-add" onclick="addP()">+ Add Process</button>
  <div class="err" id="cfg-err"></div>
  <button class="btn-run" onclick="run()">&#9654;&ensp;Run Simulation</button>
</div>

<!-- ════════════════ RESULT ════════════════ -->
<div id="scr-res" style="display:none">
  <div class="back-row">
    <button class="btn-back" onclick="goCfg()">&#8592; Edit Processes</button>
    <button class="btn-new"  onclick="goHome()">&#8635; New Simulation</button>
    <span class="scr-title" id="res-title"></span>
  </div>
  <div id="res-body"></div>
</div>

</div>

<script>
/* ── STATE ── */
let algo = "", pOrder = "low";
let procs = [
  {pid:1,at:0,bt:5,priority:2},
  {pid:2,at:1,bt:3,priority:0},
  {pid:3,at:2,bt:1,priority:3},
  {pid:4,at:3,bt:4,priority:1},
  {pid:5,at:4,bt:2,priority:4},
];
let nxt = 6;

const LABELS = {
  FCFS:"First Come First Serve (FCFS)",
  SJF:"Shortest Job First (SJF)",
  SRTF:"Shortest Remaining Time First (SRTF)",
  PRIORITY:"Priority Scheduling",
  RR:"Round Robin (RR)"
};

const INFO = {
  FCFS:`<h4>About FCFS</h4><ul>
    <li>Schedules processes strictly in arrival order — first in, first served.</li>
    <li>Non-preemptive: a running process holds the CPU until it finishes.</li>
    <li>Simple to implement but prone to the <em>convoy effect</em> — short processes may wait behind long ones.</li></ul>`,
  SJF:`<h4>About SJF (Non-Preemptive)</h4><ul>
    <li>Selects the process with the shortest burst time from the ready queue.</li>
    <li>Provably optimal for minimising average waiting time.</li>
    <li>Practical limitation: burst time must be estimated (e.g. exponential averaging) since it is not known in advance.</li></ul>`,
  SRTF:`<h4>About SRTF (Preemptive SJF)</h4><ul>
    <li>At every time unit, the process with the shortest <em>remaining</em> burst time is selected.</li>
    <li>If a newly arrived process has a shorter remaining time than the currently running process, it immediately preempts it.</li>
    <li>SRTF is the optimal algorithm overall — it produces the minimum possible average waiting time.</li>
    <li>Like SJF, it suffers from starvation: a long process may be repeatedly preempted by shorter arrivals and never finish.</li>
    <li>Ties in remaining time are broken by arrival time, then PID.</li></ul>`,
  PRIORITY:`<h4>About Preemptive Priority Scheduling</h4><ul>
    <li>Each process has a priority; the CPU always runs the highest-priority available process.</li>
    <li><strong>Preemptive:</strong> a newly arrived higher-priority process immediately preempts the CPU.</li>
    <li>Equal-priority ties are broken by FCFS order (earlier arrival time wins).</li></ul>
    <h4>Starvation &amp; Aging</h4><ul>
    <li>Low-priority processes may wait indefinitely — this is called <em>starvation</em>.</li>
    <li><em>Aging</em> is the solution: gradually increase the priority of processes that have been waiting a long time.</li>
    <li>A steady stream of high-priority processes can prevent a low-priority process from ever getting the CPU.</li></ul>`,
  RR:`<h4>About Round Robin</h4><ul>
    <li>Each process receives a fixed CPU time slice (quantum <em>q</em>); after <em>q</em> units it is preempted and re-queued.</li>
    <li>Designed for time-sharing — provides good interactive response time.</li>
    <li>If <em>q</em> &rarr; &infin;, RR degenerates to FCFS; if <em>q</em> &rarr; 0, context-switch overhead dominates.</li>
    <li>Rule of thumb: 80% of CPU bursts should be shorter than <em>q</em>.</li></ul>`
};

const PC = ["#2E5FA3","#D4622A","#3A7D44","#8B3A8B","#B5651D","#1F7A8C","#C0392B","#2980B9","#8E44AD","#16A085"];

function show(id){
  ["scr-home","scr-cfg","scr-res"].forEach(s=>
    document.getElementById(s).style.display=s===id?"block":"none");
}
function goHome(){
  procs=[
    {pid:1,at:0,bt:5,priority:2},{pid:2,at:1,bt:3,priority:0},
    {pid:3,at:2,bt:1,priority:3},{pid:4,at:3,bt:4,priority:1},
    {pid:5,at:4,bt:2,priority:4}
  ];
  nxt=6; pOrder="low"; show("scr-home");
}
function goCfg(){show("scr-cfg")}

function sel(id){
  algo=id;
  document.getElementById("cfg-title").textContent=LABELS[id];
  document.getElementById("res-title").textContent=LABELS[id];
  document.getElementById("opt-q").style.display=id==="RR"?"block":"none";
  document.getElementById("opt-p").style.display=id==="PRIORITY"?"block":"none";
  document.getElementById("cfg-err").textContent="";
  renderTbl(); show("scr-cfg");
}

function setP(o){
  pOrder=o;
  document.getElementById("btn-low") .classList.toggle("on",o==="low");
  document.getElementById("btn-high").classList.toggle("on",o==="high");
}

function renderTbl(){
  const sp=algo==="PRIORITY";
  const cols=["Process","Arrival Time (AT)","Burst Time (BT)",...(sp?["Priority"]:[]),""];
  document.getElementById("th").innerHTML=`<tr>${cols.map(c=>`<th>${c}</th>`).join("")}</tr>`;
  document.getElementById("tb").innerHTML=procs.map((p,i)=>`
    <tr>
      <td><strong style="color:${PC[i%PC.length]}">P${p.pid}</strong></td>
      <td><input type="number" min="0" value="${p.at}"
          oninput="upd(${p.pid},'at',this.value)"/></td>
      <td><input type="number" min="1" value="${p.bt}"
          oninput="upd(${p.pid},'bt',this.value)"/></td>
      ${sp?`<td><input type="number" min="0" value="${p.priority}"
          oninput="upd(${p.pid},'priority',this.value)"/></td>`:""}
      <td><button class="btn-rm" onclick="delP(${p.pid})">&#10005;</button></td>
    </tr>`).join("");
}

function upd(pid,f,v){
  const val=parseInt(v)||0;
  procs=procs.map(p=>p.pid===pid?{...p,[f]:Math.max(0,val)}:p);
}
function addP(){
  procs.push({pid:nxt++,at:0,bt:1,priority:1}); renderTbl();
}
function delP(pid){
  if(procs.length<=1)return;
  procs=procs.filter(p=>p.pid!==pid); renderTbl();
}

async function run(){
  document.getElementById("cfg-err").textContent="";
  const q=parseInt(document.getElementById("q-in")?.value)||2;
  document.getElementById("res-body").innerHTML=`<div class="loader">Running simulation&hellip;<div class="spinner"></div></div>`;
  show("scr-res");
  try{
    const r=await fetch("/simulate",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({algo,processes:procs,quantum:q,priorityOrder:pOrder})
    });
    const d=await r.json();
    if(d.error){document.getElementById("cfg-err").textContent=d.error;show("scr-cfg");return;}
    renderRes(d);
  }catch(e){
    document.getElementById("res-body").innerHTML=`<div class="err">Server error: ${e.message}</div>`;
  }
}

function renderRes(d){
  const {result,gantt_img,avg_tt,avg_wt,cpu_util,show_rt}=d;
  const col=pid=>{const i=procs.findIndex(x=>x.pid===pid);return i>=0?PC[i%PC.length]:"#888"};
  const cols=["Process","AT","BT","CT","TT","WT",...(show_rt?["RT"]:[])];
  const rows=result.map(p=>`<tr>
    <td><strong style="color:${col(p.pid)}">P${p.pid}</strong></td>
    <td>${p.at}</td><td>${p.bt}</td>
    <td class="c-ct">${p.ct}</td>
    <td class="c-tt">${p.tt}</td>
    <td class="c-wt">${p.wt}</td>
    ${show_rt?`<td class="c-rt">${p.rt}</td>`:""}
  </tr>`).join("");
  const avg=`<tr class="avg-row">
    <td colspan="4" style="text-align:right;padding-right:14px">Averages &rarr;</td>
    <td class="c-tt" style="font-weight:700">${avg_tt}</td>
    <td class="c-wt" style="font-weight:700">${avg_wt}</td>
    ${show_rt?"<td></td>":""}
  </tr>`;

  document.getElementById("res-body").innerHTML=`
    <div class="sec-card">
      <div class="sec-title">&#9632; Gantt Chart</div>
      <img class="gantt-img" src="data:image/png;base64,${gantt_img}" alt="Gantt Chart"/>
    </div>

    <div class="sec-card">
      <div class="sec-title">&#9632; Process Scheduling Table</div>
      <div style="overflow-x:auto">
        <table class="rtbl">
          <thead><tr>${cols.map(c=>`<th>${c}</th>`).join("")}</tr></thead>
          <tbody>${rows}${avg}</tbody>
        </table>
      </div>
    </div>

    <div class="sum-grid">
      <div class="sum-card">
        <div class="sum-lbl">Avg Turnaround Time</div>
        <div class="sum-val">${avg_tt} <span class="sum-unit">units</span></div>
      </div>
      <div class="sum-card">
        <div class="sum-lbl">Avg Waiting Time</div>
        <div class="sum-val">${avg_wt} <span class="sum-unit">units</span></div>
      </div>
      <div class="sum-card">
        <div class="sum-lbl">CPU Utilisation</div>
        <div class="sum-val">${cpu_util} <span class="sum-unit">%</span></div>
      </div>
      <div class="sum-card">
        <div class="sum-lbl">Processes</div>
        <div class="sum-val">${result.length} <span class="sum-unit">total</span></div>
      </div>
    </div>

    <div class="info-panel">${INFO[algo]||""}</div>
  `;
}
</script>
</body>
</html>"""

if __name__ == "__main__":
    print()
    print("="*54)
    print("  CPU Scheduling Simulator  v2")
    print("  Open  http://localhost:5000  in your browser")
    print("="*54)
    print()
    app.run(debug=False, port=5000)
