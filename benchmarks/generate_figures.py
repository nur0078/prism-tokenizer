#!/usr/bin/env python3
"""
Generates 6 publication-grade vector SVG figures (NeurIPS / Distill paper style)
from `benchmarks/results/publication_readings.json` into `docs/figures/`.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_JSON = ROOT / "benchmarks" / "results" / "publication_readings.json"
FIG_DIR = ROOT / "docs" / "figures"

# Publication color palette (colorblind-safe Okabe-Ito / Academic Slate)
PALETTE = {
    "Byte-BPE": "#94a3b8",     # Slate gray
    "Regex-BPE": "#3b82f6",    # Steel blue
    "Unigram-LM": "#f59e0b",   # Amber
    "PRISM": "#0f766e",        # Deep Emerald / Teal (Hero)
    "PRISM_ACCENT": "#14b8a6",
    "PURPLE": "#7c3aed",
    "ROSE": "#e11d48",
    "BG": "#ffffff",
    "CARD": "#f8fafc",
    "GRID": "#e2e8f0",
    "AXIS": "#475569",
    "TEXT": "#0f172a",
    "MUTED": "#64748b",
}

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def esc(s: object) -> str:
    return html.escape(str(s))


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<style>",
        f"  text {{ font-family: {FONT}; fill: {PALETTE['TEXT']}; }}",
        f"  .title {{ font-size: 18px; font-weight: 700; }}",
        f"  .subtitle {{ font-size: 12.5px; fill: {PALETTE['MUTED']}; }}",
        f"  .axis-label {{ font-size: 12px; font-weight: 600; fill: {PALETTE['AXIS']}; }}",
        f"  .tick {{ font-size: 11px; fill: {PALETTE['AXIS']}; }}",
        f"  .val {{ font-size: 10.5px; font-weight: 600; }}",
        f"  .legend {{ font-size: 11.5px; font-weight: 500; }}",
        "</style>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="{PALETTE["BG"]}" stroke="#cbd5e1" stroke-width="1.2"/>',
        f'<text x="28" y="34" class="title">{esc(title)}</text>',
        f'<text x="28" y="54" class="subtitle">{esc(subtitle)}</text>',
    ]
    return lines


def draw_fig1_domain_compression(data: dict) -> None:
    w, h = 920, 470
    v16 = data["vocab_sweep"]["16384"]
    domains = [
        ("bpt_overall", "Overall Held-Out"),
        ("bpt_prose", "Technical Prose"),
        ("bpt_code", "Source Code (Py/C++)"),
        ("bpt_math", "Math / Decimals / Hex"),
        ("bpt_multi", "Multilingual UTF-8"),
        ("bpt_case_ood", "Case-Perturbed OOD"),
    ]
    models = [
        ("Byte-BPE", "Classic Byte-BPE", PALETTE["Byte-BPE"]),
        ("Regex-BPE", "Regex-BPE (o200k-style)", PALETTE["Regex-BPE"]),
        ("Unigram-LM", "Unigram Viterbi LM", PALETTE["Unigram-LM"]),
        ("PRISM", "PRISM (Ours)", PALETTE["PRISM"]),
    ]

    svg = svg_header(
        w,
        h,
        "Figure 1: Held-Out Multi-Domain Compression Ratio (V = 16,384)",
        "Higher Bytes / Token = shorter Transformer sequence length, larger effective context window, and lower attention FLOPs",
    )

    # Legend
    lx = 28
    for _, label, col in models:
        svg.append(f'<rect x="{lx}" y="68" width="13" height="13" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx + 19}" y="79" class="legend">{esc(label)}</text>')
        lx += 205

    plot_x0, plot_y0 = 72, 105
    plot_w, plot_h = 815, 295
    y_max = 5.0

    # Horizontal gridlines
    for tick_i in range(0, 11):
        val = tick_i * 0.5
        yy = plot_y0 + plot_h - (val / y_max) * plot_h
        stroke = "#94a3b8" if tick_i == 0 else PALETTE["GRID"]
        sw = "1.4" if tick_i == 0 else "1"
        svg.append(f'<line x1="{plot_x0}" y1="{yy:.1f}" x2="{plot_x0 + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        svg.append(f'<text x="{plot_x0 - 10}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')

    svg.append(
        f'<text x="22" y="{plot_y0 + plot_h / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 22 {plot_y0 + plot_h / 2:.1f})">Compression (Bytes / Token)</text>'
    )

    group_w = plot_w / len(domains)
    bar_w = 24
    gap = 4

    for g_idx, (d_key, d_label) in enumerate(domains):
        gx = plot_x0 + g_idx * group_w
        total_bars_w = len(models) * bar_w + (len(models) - 1) * gap
        start_x = gx + (group_w - total_bars_w) / 2

        rgx_val = v16["Regex-BPE"][d_key]
        prism_val = v16["PRISM"][d_key]

        for m_idx, (m_key, _, col) in enumerate(models):
            val = v16[m_key][d_key]
            bh = (val / y_max) * plot_h
            bx = start_x + m_idx * (bar_w + gap)
            by = plot_y0 + plot_h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            weight = "700" if m_key == "PRISM" else "500"
            fcol = PALETTE["PRISM"] if m_key == "PRISM" else PALETTE["AXIS"]
            svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                f'font-size="9.5" font-weight="{weight}" fill="{fcol}">{val:.2f}</text>'
            )

        # Gain badge over Regex-BPE
        gain_pct = 100.0 * (prism_val - rgx_val) / rgx_val
        sign = "+" if gain_pct >= 0 else ""
        badge_y = plot_y0 + plot_h - (max(prism_val, rgx_val) / y_max) * plot_h - 24
        cx = gx + group_w / 2
        svg.append(
            f'<rect x="{cx - 32:.1f}" y="{badge_y - 11:.1f}" width="64" height="16" rx="8" fill="#ccfbf1" stroke="#0f766e" stroke-width="0.8"/>'
        )
        svg.append(
            f'<text x="{cx:.1f}" y="{badge_y + 1:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">{sign}{gain_pct:.1f}% vs o2k</text>'
        )

        svg.append(f'<text x="{cx:.1f}" y="{plot_y0 + plot_h + 22:.1f}" text-anchor="middle" class="axis-label">{esc(d_label)}</text>')

    svg.append("</svg>")
    (FIG_DIR / "fig1_domain_compression.svg").write_text("\n".join(svg), encoding="utf-8")


def draw_fig2_vocab_scaling(data: dict) -> None:
    w, h = 880, 450
    vs = [2048, 4096, 8192, 16384, 32768]
    sweep = data["vocab_sweep"]

    svg = svg_header(
        w,
        h,
        "Figure 2: Vocabulary Scaling Law — Held-Out Compression vs. Vocabulary Budget",
        "Evaluated across V in {2,048, 4,096, 8,192, 16,384, 32,768} on strictly unseen multi-domain test corpora",
    )

    models = [
        ("PRISM", "PRISM (MDL Lattice + Morphisms + Superwords)", PALETTE["PRISM"], "3.2"),
        ("Regex-BPE", "Regex-BPE (o200k-style)", PALETTE["Regex-BPE"], "2.2"),
        ("Byte-BPE", "Classic Byte-BPE", PALETTE["Byte-BPE"], "2.2"),
        ("Unigram-LM", "Unigram Viterbi LM (Base)", PALETTE["Unigram-LM"], "2.2"),
    ]

    # Panels: Left = Overall Held-Out, Right = Source Code Held-Out
    panels = [
        ("bpt_overall", "A. Overall Held-Out Corpus (Bytes / Token)", 70, 350, 1.7, 3.3),
        ("bpt_code", "B. Held-Out Python & C++ Source Code (Bytes / Token)", 500, 350, 1.7, 3.4),
    ]

    lx = 28
    for _, label, col, _ in models:
        svg.append(f'<line x1="{lx}" y1="74" x2="{lx + 20}" y2="74" stroke="{col}" stroke-width="3"/>')
        svg.append(f'<circle cx="{lx + 10}" cy="74" r="4" fill="{col}"/>')
        svg.append(f'<text x="{lx + 26}" y="78" class="legend">{esc(label)}</text>')
        lx += 210 if "PRISM" not in label else 290

    plot_y0, plot_h = 118, 265

    for key, ptitle, px0, pw, ymin, ymax in panels:
        svg.append(f'<text x="{px0}" y="{plot_y0 - 12}" class="axis-label">{esc(ptitle)}</text>')
        steps = 6
        for s in range(steps + 1):
            val = ymin + (ymax - ymin) * s / steps
            yy = plot_y0 + plot_h - ((val - ymin) / (ymax - ymin)) * plot_h
            stroke = "#94a3b8" if s == 0 else PALETTE["GRID"]
            svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
            svg.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.2f}</text>')

        for i, v in enumerate(vs):
            xx = px0 + (pw * i) / (len(vs) - 1)
            svg.append(f'<line x1="{xx:.1f}" y1="{plot_y0}" x2="{xx:.1f}" y2="{plot_y0 + plot_h}" stroke="#f1f5f9" stroke-width="1"/>')
            lbl = f"{v // 1024}k"
            svg.append(f'<text x="{xx:.1f}" y="{plot_y0 + plot_h + 20}" text-anchor="middle" class="tick">{lbl}</text>')

        svg.append(f'<text x="{px0 + pw / 2:.1f}" y="{plot_y0 + plot_h + 42}" text-anchor="middle" class="axis-label">Vocabulary Size (V, log2 scale)</text>')

        for m_key, _, col, sw in models:
            pts = []
            for i, v in enumerate(vs):
                val = sweep[str(v)][m_key][key]
                xx = px0 + (pw * i) / (len(vs) - 1)
                yy = plot_y0 + plot_h - ((val - ymin) / (ymax - ymin)) * plot_h
                pts.append((xx, yy, val))

            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{poly}"/>')
            for idx_p, (x, y, val) in enumerate(pts):
                r = "4.5" if m_key == "PRISM" else "3.5"
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
                if m_key == "PRISM" or idx_p == len(pts) - 1:
                    dy = -9 if m_key == "PRISM" else 13
                    svg.append(
                        f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">{val:.2f}</text>'
                    )

    svg.append("</svg>")
    (FIG_DIR / "fig2_vocab_scaling.svg").write_text("\n".join(svg), encoding="utf-8")


def draw_fig3_ablation_study(data: dict) -> None:
    w, h = 920, 440
    abls = data["ablations_v16384"]

    svg = svg_header(
        w,
        h,
        "Figure 3: Stepwise Component Ablation Study at V = 16,384",
        "Isolating the contribution of Radix-1000/Hex Alignment, Reversible Case Morphisms, and PMI Superwords",
    )

    short_names = [
        "A0: Base Viterbi",
        "A1: + Radix/Hex",
        "A2: + Morphisms",
        "A3: + Superwords",
    ]
    colors = ["#94a3b8", "#3b82f6", "#7c3aed", "#0f766e"]

    # Left panel: Compression across Overall, Code, Math, Case-OOD
    px0, py0, pw, ph = 68, 105, 455, 270
    svg.append(f'<text x="{px0}" y="{py0 - 14}" class="axis-label">A. Compression Gain by Domain (Bytes / Token)</text>')
    metrics = [
        ("bpt_overall", "Overall"),
        ("bpt_code", "Code"),
        ("bpt_math", "Math/Hex"),
        ("bpt_case_ood", "Case-OOD"),
    ]
    ymax = 3.4
    for t in range(0, 8):
        val = t * 0.5
        if val > ymax:
            continue
        yy = py0 + ph - (val / ymax) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')

    gw = pw / len(metrics)
    bw = 20
    for gi, (mk, mlbl) in enumerate(metrics):
        gx = px0 + gi * gw + (gw - (4 * bw + 9)) / 2
        for ai, row in enumerate(abls):
            val = row[mk]
            bh = (val / ymax) * ph
            bx = gx + ai * (bw + 3)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{colors[ai]}"/>')
            if ai in (0, 3) or (mk == "bpt_math" and ai == 1) or (mk == "bpt_case_ood" and ai == 2):
                svg.append(
                    f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{colors[ai]}">{val:.2f}</text>'
                )
        svg.append(f'<text x="{px0 + gi * gw + gw / 2:.1f}" y="{py0 + ph + 20}" text-anchor="middle" class="axis-label">{mlbl}</text>')

    # Legend across top
    lx = 28
    for i, sname in enumerate(short_names):
        svg.append(f'<rect x="{lx}" y="66" width="12" height="12" rx="2" fill="{colors[i]}"/>')
        svg.append(f'<text x="{lx + 17}" y="76" class="legend">{esc(sname)}</text>')
        lx += 215

    # Right panel: Structural Invariance & Semantic Stem Sharing (%)
    rx0, rw = 575, 310
    svg.append(f'<text x="{rx0}" y="{py0 - 14}" class="axis-label">B. Stem Sharing &amp; Active Vocab (%)</text>')
    s_metrics = [
        ("stem_share_pct", "Case Stem Share %"),
        ("active_pct", "Active Held-Out Vocab %"),
    ]
    for t in range(0, 6):
        val = t * 20
        yy = py0 + ph - (val / 100.0) * ph
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val}%</text>')

    gw2 = rw / len(s_metrics)
    bw2 = 24
    for gi, (mk, mlbl) in enumerate(s_metrics):
        gx = rx0 + gi * gw2 + (gw2 - (4 * bw2 + 9)) / 2
        for ai, row in enumerate(abls):
            val = row[mk]
            bh = (val / 100.0) * ph
            bx = gx + ai * (bw2 + 3)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{max(2.0, bh):.1f}" rx="2.5" fill="{colors[ai]}"/>')
            svg.append(
                f'<text x="{bx + bw2 / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{colors[ai]}">{val:.1f}%</text>'
            )
        svg.append(f'<text x="{rx0 + gi * gw2 + gw2 / 2:.1f}" y="{py0 + ph + 20}" text-anchor="middle" class="axis-label">{mlbl}</text>')

    svg.append("</svg>")
    (FIG_DIR / "fig3_ablation_study.svg").write_text("\n".join(svg), encoding="utf-8")


def draw_fig4_hardware_throughput(data: dict) -> None:
    w, h = 920, 450
    cpu_sc = data["cpu_thread_scaling_v16384"]
    gpu_sc = data["gpu_payload_scaling_v16384"]
    v4k_gpu_enc = data["vocab_sweep"]["4096"]["PRISM"]["gpu_vram_enc_mbs"]
    v16k_gpu_enc = data["vocab_sweep"]["16384"]["PRISM"]["gpu_vram_enc_mbs"]
    v16k_gpu_dec = data["vocab_sweep"]["16384"]["PRISM"]["gpu_vram_dec_mbs"]
    cpu_dec = data["cpu_1t_decode_mb_s"]

    svg = svg_header(
        w,
        h,
        "Figure 4: Hardware Throughput Scaling — Zen 5 AVX-512 CPU vs. RTX 5070 Ti Blackwell GPU",
        "100% bit-for-bit identical Viterbi MDL Lattice outputs across single-thread CPU, 12-thread CPU, and 70-SM CUDA GPU",
    )

    # Panel A: CPU Thread Scaling (1..12 Threads)
    px0, py0, pw, ph = 68, 105, 345, 275
    svg.append(f'<text x="{px0}" y="{py0 - 14}" class="axis-label">A. Ryzen 5 9600X Multi-Core Encode (V=16k)</text>')
    ymax_cpu = max(250.0, max(r["encode_mb_s"] for r in cpu_sc) * 1.18)
    for t in range(0, 6):
        val = (ymax_cpu * t) / 5
        yy = py0 + ph - (val / ymax_cpu) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.0f}</text>')

    bw = 34
    step_x = pw / len(cpu_sc)
    for idx, row in enumerate(cpu_sc):
        val = row["encode_mb_s"]
        bh = (val / ymax_cpu) * ph
        bx = px0 + idx * step_x + (step_x - bw) / 2
        by = py0 + ph - bh
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="#3b82f6"/>')
        svg.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#1d4ed8">{val:.0f}</text>')
        svg.append(f'<text x="{bx + bw / 2:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="tick">{row["threads"]}T</text>')

    svg.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" class="axis-label">CPU Threads (MB/s)</text>')

    # Panel B: Log10-Scale Cross-Backend Throughput Comparison (MB/s)
    rx0, rw = 485, 395
    svg.append(f'<text x="{rx0}" y="{py0 - 14}" class="axis-label">B. Cross-Backend Throughput (Log10 Scale, MB/s)</text>')

    best_pcie = max((r["e2e_pcie_encode_mb_s"] for r in gpu_sc), default=0.0)
    bars = [
        ("CPU 1-Thread Encode (V=16k)", cpu_sc[0]["encode_mb_s"], "#64748b"),
        ("CPU 12-Thread Encode (V=16k)", cpu_sc[-1]["encode_mb_s"], "#3b82f6"),
        ("GPU PCIe End-to-End Encode", best_pcie, "#0284c7"),
        ("GPU VRAM Lattice Encode (V=16k)", v16k_gpu_enc, "#0f766e"),
        ("GPU VRAM Lattice Encode (V=4k)", v4k_gpu_enc, "#14b8a6"),
        ("CPU 1-Thread Decode", cpu_dec, "#f59e0b"),
        ("GPU VRAM Parallel Decode", v16k_gpu_dec, "#7c3aed"),
    ]

    log_min, log_max = 1.0, 5.0  # 10^1 = 10 MB/s to 10^5 = 100,000 MB/s
    for exp in range(1, 6):
        val = 10 ** exp
        xx = rx0 + ((exp - log_min) / (log_max - log_min)) * rw
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        lbl = f"{val:,}" if val < 10000 else f"{val // 1000}k"
        svg.append(f'<text x="{xx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" class="tick">{lbl}</text>')

    svg.append(f'<text x="{rx0 + rw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" class="axis-label">Throughput in MB/s (Log Scale)</text>')

    row_h = ph / len(bars)
    for bi, (blbl, bval, bcol) in enumerate(bars):
        lv = math.log10(max(10.0, bval))
        bw_px = ((lv - log_min) / (log_max - log_min)) * rw
        by = py0 + bi * row_h + 6
        bh_px = row_h - 12
        svg.append(f'<rect x="{rx0}" y="{by:.1f}" width="{bw_px:.1f}" height="{bh_px:.1f}" rx="4" fill="{bcol}"/>')
        svg.append(f'<text x="{rx0 + 8}" y="{by + bh_px / 2 + 4:.1f}" font-size="10.5" font-weight="600" fill="#ffffff">{esc(blbl)}</text>')
        val_txt = f"{bval:,.1f} MB/s" if bval < 5000 else f"{bval / 1000.0:.2f} GB/s"
        tx = min(rx0 + rw - 2, rx0 + bw_px + 6)
        anchor = "start" if rx0 + bw_px + 68 < rx0 + rw else "end"
        tcol = bcol if anchor == "start" else "#ffffff"
        if anchor == "end":
            tx = rx0 + bw_px - 6
        svg.append(f'<text x="{tx:.1f}" y="{by + bh_px / 2 + 4:.1f}" text-anchor="{anchor}" font-size="10" font-weight="700" fill="{tcol}">{val_txt}</text>')

    svg.append("</svg>")
    (FIG_DIR / "fig4_hardware_throughput.svg").write_text("\n".join(svg), encoding="utf-8")


def draw_fig5_structural_invariance(data: dict) -> None:
    w, h = 880, 420
    v16 = data["vocab_sweep"]["16384"]

    svg = svg_header(
        w,
        h,
        "Figure 5: Arithmetic Invariance, Morphological Root Sharing & Active Vocabulary (V = 16,384)",
        "Measuring downstream LLM structural alignment properties beyond raw compression",
    )

    models = [
        ("Byte-BPE", "Classic Byte-BPE", PALETTE["Byte-BPE"]),
        ("Regex-BPE", "Regex-BPE (o200k)", PALETTE["Regex-BPE"]),
        ("Unigram-LM", "Unigram-LM", PALETTE["Unigram-LM"]),
        ("PRISM", "PRISM (Ours)", PALETTE["PRISM"]),
    ]

    lx = 28
    for _, lbl, col in models:
        svg.append(f'<rect x="{lx}" y="68" width="13" height="13" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx + 19}" y="79" class="legend">{esc(lbl)}</text>')
        lx += 200

    metrics = [
        ("int_align_pct", "Integer Place-Value Invariance"),
        ("dec_align_pct", "Decimal Fraction Invariance"),
        ("stem_share_pct", "Case-Variant Root Embedding Share"),
        ("active_pct", "Held-Out Active Learned Vocab"),
    ]

    px0, py0, pw, ph = 68, 105, 775, 255
    for t in range(0, 6):
        val = t * 20
        yy = py0 + ph - (val / 100.0) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val}%</text>')

    gw = pw / len(metrics)
    bw = 32
    for gi, (mk, mlbl) in enumerate(metrics):
        gx = px0 + gi * gw + (gw - (4 * bw + 12)) / 2
        for mi, (mkey, _, col) in enumerate(models):
            val = v16[mkey][mk]
            bh = (val / 100.0) * ph
            bx = gx + mi * (bw + 4)
            by = py0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{max(2.0, bh):.1f}" rx="3" fill="{col}"/>')
            svg.append(
                f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}">{val:.1f}%</text>'
            )
        svg.append(f'<text x="{px0 + gi * gw + gw / 2:.1f}" y="{py0 + ph + 24}" text-anchor="middle" class="axis-label">{esc(mlbl)}</text>')

    svg.append("</svg>")
    (FIG_DIR / "fig5_structural_invariance.svg").write_text("\n".join(svg), encoding="utf-8")


def draw_fig6_gpu_payload_and_token_dist(data: dict) -> None:
    w, h = 920, 440
    gpu_sc = data["gpu_payload_scaling_v16384"]
    tdist = data["token_emission_distribution"]

    svg = svg_header(
        w,
        h,
        "Figure 6: RTX 5070 Ti GPU Batch Saturation Curve & Held-Out Token Length Spectrum",
        "Left: GPU VRAM vs. PCIe End-to-End Encode Throughput (64 KB to 32 MB) | Right: Emitted Token Byte-Length Composition",
    )

    # Panel A: GPU Payload Scaling
    px0, py0, pw, ph = 68, 110, 380, 260
    svg.append(f'<text x="{px0}" y="{py0 - 15}" class="axis-label">A. RTX 5070 Ti Encode Saturation (V=16k, MB/s)</text>')
    ymax = max(1200.0, max((r["vram_encode_mb_s"] for r in gpu_sc), default=1000.0) * 1.15)
    for t in range(0, 6):
        val = (ymax * t) / 5
        yy = py0 + ph - (val / ymax) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.0f}</text>')

    if gpu_sc:
        pts_vram = []
        pts_pcie = []
        for idx, r in enumerate(gpu_sc):
            xx = px0 + (pw * idx) / max(1, len(gpu_sc) - 1)
            yv = py0 + ph - (r["vram_encode_mb_s"] / ymax) * ph
            yp = py0 + ph - (r["e2e_pcie_encode_mb_s"] / ymax) * ph
            pts_vram.append((xx, yv, r["vram_encode_mb_s"]))
            pts_pcie.append((xx, yp, r["e2e_pcie_encode_mb_s"]))
            kb = r["payload_kb"]
            lbl = f"{kb}KB" if kb < 1024 else f"{kb // 1024}MB"
            svg.append(f'<text x="{xx:.1f}" y="{py0 + ph + 20}" text-anchor="middle" class="tick">{lbl}</text>')

        svg.append(
            f'<polyline fill="none" stroke="#0f766e" stroke-width="3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_vram)}"/>'
        )
        svg.append(
            f'<polyline fill="none" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="5,3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_pcie)}"/>'
        )
        for x, y, v in pts_vram:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#0f766e" stroke="#fff" stroke-width="1"/>')
            svg.append(f'<text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#0f766e">{v:.0f}</text>')
        for x, y, v in pts_pcie:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#0284c7" stroke="#fff" stroke-width="1"/>')

        svg.append(f'<line x1="{px0}" y1="74" x2="{px0 + 20}" y2="74" stroke="#0f766e" stroke-width="3"/>')
        svg.append(f'<text x="{px0 + 26}" y="78" class="legend">VRAM Kernel Encode</text>')
        svg.append(f'<line x1="{px0 + 180}" y1="74" x2="{px0 + 200}" y2="74" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="5,3"/>')
        svg.append(f'<text x="{px0 + 206}" y="78" class="legend">End-to-End PCIe (Host-&gt;GPU-&gt;Host)</text>')

    svg.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 40}" text-anchor="middle" class="axis-label">Input Payload Size</text>')

    # Panel B: Token Emission Byte-Length Spectrum
    rx0, rw = 520, 365
    svg.append(f'<text x="{rx0}" y="{py0 - 15}" class="axis-label">B. Emitted Token Byte-Length Spectrum (Held-Out)</text>')
    buckets = [
        ("morphism", "Morph"),
        ("1", "1 B"),
        ("2", "2 B"),
        ("3", "3 B"),
        ("4-6", "4-6 B"),
        ("7-10", "7-10 B"),
        ("11+", "11+ B"),
    ]
    tot_tok = max(1, tdist["total_heldout_tokens"])
    eb = tdist["emitted_byte_len_buckets"]
    pcts = [100.0 * eb.get(k, 0) / tot_tok for k, _ in buckets]
    ymax_p = max(35.0, max(pcts) * 1.2)

    for t in range(0, 5):
        val = (ymax_p * t) / 4
        yy = py0 + ph - (val / ymax_p) * ph
        svg.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="{PALETTE["GRID"]}" stroke-width="1"/>')
        svg.append(f'<text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{val:.0f}%</text>')

    step_b = rw / len(buckets)
    bw_b = 32
    bcols = ["#7c3aed", "#94a3b8", "#60a5fa", "#3b82f6", "#14b8a6", "#0f766e", "#065f46"]
    for idx, ((_, blbl), pct) in enumerate(zip(buckets, pcts)):
        bh = (pct / ymax_p) * ph
        bx = rx0 + idx * step_b + (step_b - bw_b) / 2
        by = py0 + ph - bh
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b}" height="{max(2.0, bh):.1f}" rx="3.5" fill="{bcols[idx]}"/>')
        svg.append(f'<text x="{bx + bw_b / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{bcols[idx]}">{pct:.1f}%</text>')
        svg.append(f'<text x="{bx + bw_b / 2:.1f}" y="{py0 + ph + 20}" text-anchor="middle" class="tick">{blbl}</text>')

    svg.append(f'<text x="{rx0 + rw / 2:.1f}" y="{py0 + ph + 40}" text-anchor="middle" class="axis-label">Token Class / Byte Span</text>')

    svg.append("</svg>")
    (FIG_DIR / "fig6_gpu_payload_and_token_dist.svg").write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RES_JSON.read_text(encoding="utf-8"))
    draw_fig1_domain_compression(data)
    draw_fig2_vocab_scaling(data)
    draw_fig3_ablation_study(data)
    draw_fig4_hardware_throughput(data)
    draw_fig5_structural_invariance(data)
    draw_fig6_gpu_payload_and_token_dist(data)
    print(f"Generated 6 publication SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
