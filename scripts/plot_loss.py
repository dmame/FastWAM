#!/usr/bin/env python3
"""Parse training log and plot loss curves. Usage: python plot_loss.py [log_file] [output.png]"""
import re, sys, os, glob, time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def parse_log(log_file):
    """Parse training log and return step/loss arrays.

    Handles both log formats:
      - step=10/21700 loss=1.7144        (all on one line, steps < 100)
      - step=100/21700                   (loss on next line, steps >= 100)
        loss=0.4896 loss_action=0.2559
        loss_video=0.2337 lr=9.30e-06
    """
    steps, total, action, video = [], [], [], []
    with open(log_file) as f:
        lines = f.readlines()
    seen = set()
    for i, line in enumerate(lines):
        sm = re.search(r"step=(\d+)/(\d+)", line)
        if not sm:
            continue
        step = int(sm.group(1))
        if step in seen:
            continue

        # Search for loss= on same line or nearby lines
        t = None
        for j in range(i, min(i + 5, len(lines))):
            lm = re.search(r"\bloss=([\d.]+)", lines[j])
            if lm:
                t = float(lm.group(1))
                break
        if t is None:
            continue

        # Search for loss_action and loss_video across nearby lines
        # (they may be on the same or different lines, depending on format)
        av = None
        avv = None
        for j in range(i, min(i + 5, len(lines))):
            m = re.search(r"loss_action=([\d.]+)", lines[j])
            if m:
                av = float(m.group(1))
            m = re.search(r"loss_video=([\d.]+)", lines[j])
            if m:
                avv = float(m.group(1))
            if av is not None and avv is not None:
                break
        if av is None or avv is None:
            continue

        seen.add(step)
        steps.append(step)
        total.append(t)
        action.append(av)
        video.append(avv)
    return steps, total, action, video


def collect_all_logs(log_dir):
    """Collect data from all train_8gpu*.log files, merging consecutive runs."""
    all_steps, all_total, all_action, all_video = [], [], [], []
    seen = set()
    for log in sorted(glob.glob(os.path.join(log_dir, "train_8gpu*.log"))):
        steps, total, action, video = parse_log(log)
        for s, t, a, v in zip(steps, total, action, video):
            if s not in seen:
                seen.add(s)
                all_steps.append(s)
                all_total.append(t)
                all_action.append(a)
                all_video.append(v)
    # Sort by step
    combined = sorted(zip(all_steps, all_total, all_action, all_video))
    if combined:
        all_steps, all_total, all_action, all_video = zip(*combined)
        return list(all_steps), list(all_total), list(all_action), list(all_video)
    return [], [], [], []


def plot(steps, total, action, video, output_path, title_suffix=""):
    """Create loss curve plot and save to file."""
    if not steps:
        print("No data to plot!", file=sys.stderr)
        return False

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Linear scale
    ax = axes[0]
    ax.plot(steps, total, color="#2196F3", linewidth=1.2, label="total loss")
    ax.plot(steps, action, color="#4CAF50", linewidth=0.8, alpha=0.7, label="action loss")
    ax.plot(steps, video, color="#FF9800", linewidth=0.8, alpha=0.7, label="video loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss (linear)  {title_suffix}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Log scale
    ax = axes[1]
    ax.semilogy(steps, total, color="#2196F3", linewidth=1.2, label="total loss")
    ax.semilogy(steps, action, color="#4CAF50", linewidth=0.8, alpha=0.7, label="action loss")
    ax.semilogy(steps, video, color="#FF9800", linewidth=0.8, alpha=0.7, label="video loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss (log)")
    ax.set_title(f"Loss (log scale)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Smoothed (moving average)
    ax = axes[2]
    window = max(1, len(steps) // 20)
    def smooth(data, w):
        if w <= 1 or len(data) < w:
            return data
        result = []
        for i in range(len(data)):
            start = max(0, i - w + 1)
            result.append(sum(data[start:i+1]) / (i - start + 1))
        return result

    ax.plot(steps, smooth(total, window), color="#2196F3", linewidth=1.2, label=f"total (MA={window})")
    ax.plot(steps, smooth(action, window), color="#4CAF50", linewidth=0.8, alpha=0.7, label=f"action (MA={window})")
    ax.plot(steps, smooth(video, window), color="#FF9800", linewidth=0.8, alpha=0.7, label=f"video (MA={window})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss (smoothed, window={window})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Plot saved: {output_path}  ({len(steps)} steps, latest step={steps[-1]}, loss={total[-1]:.4f})")
    return True


# ── HTTP server mode ──
TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>FastWAM Loss</title>
<style>body{{margin:0;background:#1a1a2e;color:#eee;font-family:monospace}}
h2{{text-align:center;padding:10px 0 0 0}}img{{display:block;max-width:100%;margin:0 auto}}
#info{{text-align:center;color:#888;padding:4px}}</style>
<meta http-equiv="refresh" content="60"></head>
<body><h2>FastWAM LIBERO Training Loss</h2>
<div id="info">{info}</div>
<img src="loss.png?t={ts}" alt="loss curve"></body></html>
"""


def serve(port=6006):
    """Start a tiny HTTP server with auto-refreshing loss plot."""
    import http.server
    import threading

    log_dir = os.path.dirname(os.path.abspath(__file__)) + "/.."
    static_dir = "/tmp/loss_viewer"
    os.makedirs(static_dir, exist_ok=True)

    def update_plot():
        steps, total, action, video = collect_all_logs(log_dir)
        info = "No data"
        if steps:
            info = f"Steps: {len(steps)} | Latest: step={steps[-1]} loss={total[-1]:.4f} action={action[-1]:.4f} video={video[-1]:.4f}"
            info += f" | Updated: {datetime.now().strftime('%H:%M:%S')}"
        # Save plot
        plot(steps, total, action, video, os.path.join(static_dir, "loss.png"), "")
        # Save HTML
        with open(os.path.join(static_dir, "index.html"), "w") as f:
            f.write(TEMPLATE.format(info=info, ts=int(time.time())))
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {info}")

    def refresh_loop():
        while True:
            try:
                update_plot()
            except Exception as e:
                print(f"Refresh error: {e}")
            time.sleep(60)

    # Initial plot
    update_plot()
    # Start refresh thread
    t = threading.Thread(target=refresh_loop, daemon=True)
    t.start()

    # Start HTTP server
    os.chdir(static_dir)
    handler = http.server.SimpleHTTPRequestHandler
    server = http.server.HTTPServer(("0.0.0.0", port), handler)
    print(f"\n  View at: http://localhost:{port}\n  (Use SSH tunnel: ssh -L {port}:localhost:{port} ...)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] in ("serve", "--serve", "-s"):
        port = int(sys.argv[2]) if len(sys.argv) >= 3 else 6006
        serve(port)
    else:
        # One-shot mode: parse and save plot
        log_file = sys.argv[1] if len(sys.argv) >= 2 else "train_8gpu_v4.log"
        output = sys.argv[2] if len(sys.argv) >= 3 else "/tmp/loss_curve.png"
        steps, total, action, video = parse_log(log_file)
        plot(steps, total, action, video, output)
