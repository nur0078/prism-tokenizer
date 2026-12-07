#!/usr/bin/env python3
"""
Extended Experimental Suite for PRISM Publication Report:
1. Vocabulary Scaling Sweep: V in {2048, 4096, 8192, 16384, 32768} across Byte-BPE, Regex-BPE(o200k), Unigram-LM, and PRISM.
2. Stepwise Component Ablation Study at V = 16384:
   - A0: Base Unigram Viterbi Lattice (no radix alignment, no case morphisms, no PMI superwords)
   - A1: + Decimal-Anchored Radix-1000 & Hex-Byte Alignment
   - A2: + Reversible O(1)-Lookback Case Morphisms (<|cap|>, <|upper|>)
   - A3: + PMI-Gated Cross-Boundary Superwords (Full PRISM)
3. Hardware Scaling & Latency Sweep (AMD Ryzen 5 9600X 1..12 Threads + NVIDIA RTX 5070 Ti Blackwell PCIe End-to-End & VRAM Kernel across payload sizes 64 KB .. 32 MB).
4. Token Byte-Length & Information-Density Distribution Analysis at V = 16384.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prism import TOK_CAP, TOK_UPPER, PrismTokenizer, gpu_available, gpu_device_name


def measure_bpt(tok: PrismTokenizer, text: str) -> float:
    raw = text.encode("utf-8")
    ids = tok.encode_bytes(raw, num_threads=12)
    return len(raw) / len(ids) if ids else 0.0


def main() -> None:
    data_dir = ROOT / "benchmarks" / "data"
    res_dir = ROOT / "benchmarks" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    f_train = data_dir / "train_corpus.txt"
    f_prose = data_dir / "test_prose.txt"
    f_code  = data_dir / "test_code.txt"
    f_math  = data_dir / "test_math.txt"
    f_multi = data_dir / "test_multi.txt"
    f_case  = data_dir / "test_case_ood.txt"

    if not f_train.exists():
        subprocess.run([sys.executable, str(ROOT / "benchmarks" / "run_benchmarks.py")], check=True)

    # 1. Vocabulary scaling sweep via C++23 + CUDA sota_eval binary
    vocab_sizes = [2048, 4096, 8192, 16384, 32768]
    vocab_sweep = {}
    eval_bin = ROOT / "bin" / "sota_eval"

    for v in vocab_sizes:
        jpath = res_dir / f"sota_v{v}.json"
        print(f"[1/4] Running head-to-head SOTA evaluation at V = {v}...")
        subprocess.run(
            [
                str(eval_bin),
                str(f_train),
                str(f_prose),
                str(f_code),
                str(f_math),
                str(f_multi),
                str(f_case),
                str(v),
                str(jpath),
            ],
            check=True,
        )
        vocab_sweep[str(v)] = json.loads(jpath.read_text(encoding="utf-8"))["models"]

    # Load texts for detailed ablation & scaling analysis
    train_txt = f_train.read_text(encoding="utf-8")
    t_prose = f_prose.read_text(encoding="utf-8")
    t_code  = f_code.read_text(encoding="utf-8")
    t_math  = f_math.read_text(encoding="utf-8")
    t_multi = f_multi.read_text(encoding="utf-8")
    t_case  = f_case.read_text(encoding="utf-8")
    all_test = "\n".join([t_prose, t_code, t_math, t_multi, t_case])

    # Extract probe words for stem sharing check
    words = [w for w in train_txt.split() if w.isalpha() and w.islower() and 5 <= len(w) <= 14]
    w_counts = Counter(words)
    probe_words = [" " + w for w, c in w_counts.most_common(400) if 4 <= c <= 120][:200]

    def eval_ablation_model(name: str, tok: PrismTokenizer) -> dict:
        st = tok.stats()
        stem_hits = 0
        stem_tot = 0
        for lw in probe_words:
            b_ids = tok.encode(lw)
            if len(b_ids) != 1:
                continue
            sid = b_ids[0]
            tw = lw[0] + lw[1].upper() + lw[2:]
            uw = lw.upper()
            if sid in tok.encode(tw):
                stem_hits += 1
            if sid in tok.encode(uw):
                stem_hits += 1
            stem_tot += 2

        int_hits = 0
        for k in range(200):
            low = 100 + ((k * 73 + 19) % 900)
            hi1 = 1 + (k % 99)
            hi2 = 1000 + ((k * 37) % 89000)
            i0 = tok.encode(f" {low}")
            i1 = tok.encode(f"{hi1}{low}")
            i2 = tok.encode(f" {hi2}{low}")
            if i0 and i1 and i2 and i0[-1] == i1[-1] == i2[-1]:
                int_hits += 1

        dec_hits = 0
        dot_id = ord(".")
        for k in range(200):
            fhi = 100 + ((k * 97 + 13) % 900)
            a1 = tok.encode(f"{k%9+1}.{fhi}{k%9}")
            a2 = tok.encode(f"{100+k}.{fhi}75")
            if dot_id in a1 and dot_id in a2:
                idx1 = a1.index(dot_id)
                idx2 = a2.index(dot_id)
                if idx1 + 1 < len(a1) and idx2 + 1 < len(a2) and a1[idx1 + 1] == a2[idx2 + 1]:
                    dec_hits += 1

        all_ids = tok.encode(all_test, num_threads=12)
        c_map = Counter(all_ids)
        active_learned = sum(1 for tid in c_map if tid >= 264)
        learned_cap = max(1, tok.vocab_size - 264)
        n_tok = len(all_ids)
        alpha = 2.5
        sum_pa = sum((cnt / n_tok) ** alpha for cnt in c_map.values())
        renyi = ((1.0 / (1.0 - alpha)) * math.log2(sum_pa)) / math.log2(tok.vocab_size)

        return {
            "name": name,
            "vocab_size": st.vocab_size,
            "superwords": st.num_superwords,
            "numeric_atoms": st.num_numeric_tokens,
            "bpt_overall": round(len(all_test.encode("utf-8")) / len(all_ids), 4),
            "bpt_prose": round(measure_bpt(tok, t_prose), 4),
            "bpt_code": round(measure_bpt(tok, t_code), 4),
            "bpt_math": round(measure_bpt(tok, t_math), 4),
            "bpt_multi": round(measure_bpt(tok, t_multi), 4),
            "bpt_case_ood": round(measure_bpt(tok, t_case), 4),
            "renyi_eff": round(renyi, 4),
            "active_pct": round(100.0 * active_learned / learned_cap, 2),
            "stem_share_pct": round(100.0 * stem_hits / max(1, stem_tot), 2),
            "int_align_pct": round(100.0 * int_hits / 200.0, 2),
            "dec_align_pct": round(100.0 * dec_hits / 200.0, 2),
        }

    print("[2/4] Running stepwise component ablation study at V = 16384...")
    ablation_configs = [
        ("A0: Base Viterbi Lattice", False, False, False),
        ("A1: + Radix-1000 & Hex Align", True, False, False),
        ("A2: + Case Morphisms (<|cap|>/<|upper|>)", True, True, False),
        ("A3: + PMI Superwords (Full PRISM)", True, True, True),
    ]
    ablations = []
    full_prism_16k = None
    for label, num_al, case_m, sup_w in ablation_configs:
        t0 = time.perf_counter()
        tok = PrismTokenizer.train(
            train_txt,
            vocab_size=16384,
            enable_numeric_alignment=num_al,
            enable_case_morphism=case_m,
            enable_superwords=sup_w,
        )
        train_sec = time.perf_counter() - t0
        row = eval_ablation_model(label, tok)
        row["train_sec"] = round(train_sec, 3)
        ablations.append(row)
        if num_al and case_m and sup_w:
            full_prism_16k = tok

    assert full_prism_16k is not None

    # 3. Hardware Thread Scaling & GPU Payload Scaling Sweep
    print("[3/4] Running CPU thread-scaling (1..12T) & RTX 5070 Ti GPU payload scaling sweep...")
    raw_unit = all_test.encode("utf-8") + b"\n"
    buf_16mb = raw_unit * ((16 * 1024 * 1024) // len(raw_unit) + 1)
    mb_16 = len(buf_16mb) / (1024.0 * 1024.0)

    cpu_thread_scaling = []
    for th in [1, 2, 4, 6, 8, 12]:
        full_prism_16k.encode_bytes(buf_16mb[:1_000_000], device="cpu", num_threads=th)  # warmup
        iters = 3 if th == 1 else 6
        t0 = time.perf_counter()
        for _ in range(iters):
            ids = full_prism_16k.encode_bytes(buf_16mb, device="cpu", num_threads=th)
        dt = time.perf_counter() - t0
        mbs = (mb_16 * iters) / dt
        mtoks = (len(ids) * iters / 1e6) / dt
        cpu_thread_scaling.append({
            "threads": th,
            "encode_mb_s": round(mbs, 2),
            "encode_mtok_s": round(mtoks, 2),
        })

    # CPU single-thread decode speed
    ids_16mb = full_prism_16k.encode_bytes(buf_16mb, device="cpu", num_threads=12)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = full_prism_16k.decode_bytes(ids_16mb, device="cpu")
    cpu_decode_mbs = (mb_16 * 10) / (time.perf_counter() - t0)

    gpu_payload_scaling = []
    if gpu_available():
        for target_kb in [64, 256, 1024, 4096, 16384, 32768]:
            target_bytes = target_kb * 1024
            reps = max(1, target_bytes // len(raw_unit) + 1)
            payload = (raw_unit * reps)[:target_bytes]
            # Trim clean UTF-8 tail
            while payload and (payload[-1] & 0xC0) == 0x80:
                payload = payload[:-1]
            vram_res = full_prism_16k.benchmark_gpu_vram(payload, iterations=20)
            # Also measure end-to-end host -> PCIe -> GPU -> PCIe -> host
            full_prism_16k.encode_bytes(payload, device="gpu")
            iters_e2e = 15 if target_kb <= 4096 else 8
            t0 = time.perf_counter()
            for _ in range(iters_e2e):
                _ = full_prism_16k.encode_bytes(payload, device="gpu")
            e2e_dt = time.perf_counter() - t0
            e2e_mbs = ((len(payload) / (1024.0 * 1024.0)) * iters_e2e) / e2e_dt

            gpu_payload_scaling.append({
                "payload_kb": target_kb,
                "payload_bytes": len(payload),
                "tokens": vram_res["tokens"],
                "vram_encode_ms": round(vram_res["encode_kernel_ms"], 3),
                "vram_encode_mb_s": round(vram_res["encode_vram_mb_s"], 2),
                "e2e_pcie_encode_mb_s": round(e2e_mbs, 2),
                "vram_decode_ms": round(vram_res["decode_kernel_ms"], 3),
                "vram_decode_mb_s": round(vram_res["decode_vram_mb_s"], 2),
            })

    # 4. Vocabulary composition & token byte-length histogram on held-out corpus
    print("[4/4] Computing vocabulary & token-length distributions...")
    heldout_ids = full_prism_16k.encode(all_test, num_threads=12)
    len_hist = Counter()
    morph_cap_hits = 0
    morph_upper_hits = 0
    for tid in heldout_ids:
        if tid == TOK_CAP:
            morph_cap_hits += 1
            len_hist["morphism"] += 1
        elif tid == TOK_UPPER:
            morph_upper_hits += 1
            len_hist["morphism"] += 1
        elif tid < 256:
            len_hist["1"] += 1
        else:
            bl = len(full_prism_16k.token_bytes(tid))
            if bl <= 3:
                len_hist[str(bl)] += 1
            elif bl <= 6:
                len_hist["4-6"] += 1
            elif bl <= 10:
                len_hist["7-10"] += 1
            else:
                len_hist["11+"] += 1

    vocab_len_dist = Counter()
    for vid in range(264, full_prism_16k.vocab_size):
        bl = len(full_prism_16k.token_bytes(vid))
        if bl <= 3:
            vocab_len_dist[str(bl)] += 1
        elif bl <= 6:
            vocab_len_dist["4-6"] += 1
        elif bl <= 10:
            vocab_len_dist["7-10"] += 1
        else:
            vocab_len_dist["11+"] += 1

    full_report_data = {
        "hardware": {
            "cpu": "AMD Ryzen 5 9600X (6-Core / 12-Thread, Zen 5, AVX-512)",
            "gpu": gpu_device_name() or "N/A",
            "compiler_cpp": "GCC 15.2.0 (-std=c++23 -O3 -march=native)",
            "compiler_cuda": "NVIDIA CUDA 13.3 (nvcc -std=c++20 -O3 -arch=sm_120)",
        },
        "corpus_bytes": {
            "train_total": len(train_txt.encode("utf-8")),
            "test_prose": len(t_prose.encode("utf-8")),
            "test_code": len(t_code.encode("utf-8")),
            "test_math": len(t_math.encode("utf-8")),
            "test_multi": len(t_multi.encode("utf-8")),
            "test_case_ood": len(t_case.encode("utf-8")),
            "test_total": len(all_test.encode("utf-8")),
        },
        "vocab_sweep": vocab_sweep,
        "ablations_v16384": ablations,
        "cpu_thread_scaling_v16384": cpu_thread_scaling,
        "cpu_1t_decode_mb_s": round(cpu_decode_mbs, 2),
        "gpu_payload_scaling_v16384": gpu_payload_scaling,
        "token_emission_distribution": {
            "total_heldout_tokens": len(heldout_ids),
            "cap_morphism_emissions": morph_cap_hits,
            "upper_morphism_emissions": morph_upper_hits,
            "emitted_byte_len_buckets": dict(len_hist),
            "vocab_byte_len_buckets": dict(vocab_len_dist),
        },
    }

    out_json = res_dir / "publication_readings.json"
    out_json.write_text(json.dumps(full_report_data, indent=2), encoding="utf-8")
    print(f"\nAll publication readings saved -> {out_json}")


if __name__ == "__main__":
    main()
