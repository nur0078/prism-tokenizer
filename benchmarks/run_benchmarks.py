#!/usr/bin/env python3
"""
Assembles a strictly file-disjoint multi-domain real-world Train / Held-Out Test
corpus (English technical prose, Python 3.14 & C++15 source code, Math/Financial/Hex
tables, Multilingual UTF-8 scripts, and Case-Perturbed OOD texts), runs the C++23 +
CUDA Blackwell head-to-head SOTA evaluation across vocabulary sizes, and trains a
ready-to-use `models/prism_16k.prsm` reference tokenizer.
"""

from __future__ import annotations

import glob
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prism import PrismTokenizer, gpu_device_name


def collect_disjoint_files(patterns: list[str], max_total_bytes: int) -> tuple[str, str]:
    paths: list[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)))
    # Filter readable regular files
    train_parts: list[str] = []
    test_parts: list[str] = []
    t_bytes = 0
    h_bytes = 0

    for idx, p in enumerate(paths):
        try:
            raw = Path(p).read_bytes()
            txt = raw.decode("utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 256:
            continue
        # Strictly disjoint file split: 80% of files -> Train, 20% completely unseen files -> Held-out Test
        if idx % 5 == 4:
            if h_bytes < max_total_bytes // 4:
                test_parts.append(txt[:32768])
                h_bytes += min(len(txt), 32768)
        else:
            if t_bytes < max_total_bytes:
                train_parts.append(txt[:49152])
                t_bytes += min(len(txt), 49152)
        if t_bytes >= max_total_bytes and h_bytes >= max_total_bytes // 4:
            break

    return "\n".join(train_parts), "\n".join(test_parts)


def build_math_and_hex_split(seed: int, count: int) -> str:
    rng = random.Random(seed)
    lines: list[str] = []
    for i in range(count):
        a = rng.randint(10, 999_999_999)
        b = rng.randint(10, 99_999_999)
        c = a + b
        price = rng.randint(1, 50000) + rng.randint(0, 999999) / 1_000_000.0
        rate = math.sin(i * 0.13 + 0.7) * 100.0
        addr1 = rng.randint(0x1000, 0xFFFFFFFFFFFF)
        addr2 = rng.randint(0x10, 0xFFFFFFFF)
        lines.append(
            f"Ledger[{i:05d}]: {a} + {b} = {c} | balance={price:.6f} | delta={rate:.4f}% | "
            f"ptr=0x{addr1:x} | mask=0x{addr2:08x}"
        )
    return "\n".join(lines)


def build_multilingual_split(is_test: bool) -> str:
    if not is_test:
        samples = [
            "大型语言模型的分词算法决定了上下文窗口的有效长度与跨语言推理效率。通过最小描述长度原则与动态规划晶格搜索，我们可以消除冗余合并词元。",
            "自然言語処理におけるトークナイザの設計は、計算効率と語彙表現力のトレードオフを最適化する重要な課題です。形態素境界と情報理論を組み合わせます。",
            "تعد عملية تقسيم النصوص إلى وحدات رمزية خطوة أساسية في تدريب نماذج اللغة الكبيرة الحديثة وتحسين كفاءة التمثيل الدلالي.",
            "Современные архитектуры трансформеров требуют информационно-оптимальной токенизации текста без мёртвых промежуточных токенов.",
            "인공지능 언어 모델에서 서브워드 토크나이저는 어휘 집합의 엔트로피 효율성과 다국어 압축률을 동시에 달성해야 합니다.",
            "आधुनिक भाषा मॉडल और सूचना सिद्धांत आधारित सबवर्ड टोकनाइजेशन से संदर्भ विंडो और गणितीय सटीकता में सुधार होता है।",
            "Die informationstheoretische Optimierung von Subwort-Vokabularen reduziert den Speicherbedarf der Einbettungsschicht erheblich.",
            "L'optimisation par longueur de description minimale permet un partage efficace des radicaux sémantiques entre les variantes typographiques.",
            "Η θεωρία πληροφορίας και η δυναμική βελτιστοποίηση πλέγματος προσφέρουν βέλτιστη κατάτμηση κειμένου 🚀🔬🧠👨‍👩‍👧‍👦✨.",
        ]
        return ("\n".join(samples) + "\n") * 80
    else:
        unseen_samples = [
            "在多语言与代码混合预训练语料上，精确维特比解码能够显著降低序列长度并提升模型对罕见词根的泛化能力。",
            "数値の位置整合性と可逆な大文字変換モルフィズムにより、未知の識別子や算術演算の精度が飛躍的に向上します。",
            "يساهم تقليل طول التسلسل الرمزي في تسريع الاستدلال وتوسيع نافذة السياق الفعالة لنماذج الذكاء الاصطناعي.",
            "Точное выравнивание десятичных разрядов обеспечивает инвариантность представления чисел при арифметических операциях.",
            "가역적 대소문자 형태소 연산자는 희귀한 대문자 식별자의 파편화를 방지하고 의미 임베딩을 보존합니다.",
            "बहुभाषी पाठ और स्रोत कोड के लिए इष्टतम शब्दकोश निर्माण से प्रशिक्षण गति और सटीकता दोनों बढ़ती हैं।",
            "Durch umkehrbare Großschreibungs-Morphismen teilen sich Titelzeilen und Konstanten dieselben semantischen Basisvektoren.",
            "Les super-mots filtrés par information mutuelle ponctuelle capturent les expressions idiomatiques sans bruit syntaxique 🌍⚡🔭🏳️‍🌈.",
        ]
        return ("\n".join(unseen_samples) + "\n") * 35


def build_case_perturbed_ood(heldout_prose: str, heldout_code: str) -> str:
    """Construct realistic TitleCase headings, ALL-CAPS banners/constants, and PascalCase/SCREAMING_SNAKE identifiers from unseen text."""
    lines: list[str] = []
    for idx, line in enumerate(heldout_prose.splitlines()[:600]):
        s = line.strip()
        if len(s) < 20:
            continue
        if idx % 3 == 0:
            lines.append(s.title())
        elif idx % 3 == 1:
            lines.append(s.upper())
        else:
            words = s.split()
            lines.append(" ".join(w.capitalize() if i % 2 == 0 else w.upper() for i, w in enumerate(words)))

    for idx, line in enumerate(heldout_code.splitlines()[:600]):
        s = line.strip()
        if len(s) < 15:
            continue
        if idx % 2 == 0:
            lines.append(s.upper())
        else:
            lines.append(s.title())

    return "\n".join(lines)


def main() -> None:
    data_dir = ROOT / "benchmarks" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Assembling strictly file-disjoint real-world Train & Held-Out Test datasets...")
    train_prose, test_prose = collect_disjoint_files(
        ["/usr/share/doc/*/copyright", "/usr/share/doc/*/*.txt"],
        max_total_bytes=900_000,
    )
    train_py, test_py = collect_disjoint_files(
        ["/usr/lib/python3.14/*.py", "/usr/lib/python3.14/json/*.py", "/usr/lib/python3.14/asyncio/*.py"],
        max_total_bytes=900_000,
    )
    train_cpp, test_cpp = collect_disjoint_files(
        ["/usr/include/c++/15/bits/*.h", "/usr/include/*.h"],
        max_total_bytes=600_000,
    )

    train_code = train_py + "\n" + train_cpp
    test_code = test_py + "\n" + test_cpp

    train_math = build_math_and_hex_split(seed=101, count=3500)
    test_math = build_math_and_hex_split(seed=909, count=1200)

    train_multi = build_multilingual_split(is_test=False)
    test_multi = build_multilingual_split(is_test=True)

    test_case_ood = build_case_perturbed_ood(test_prose, test_code)

    full_train = "\n".join([train_prose, train_code, train_math, train_multi])

    f_train = data_dir / "train_corpus.txt"
    f_prose = data_dir / "test_prose.txt"
    f_code  = data_dir / "test_code.txt"
    f_math  = data_dir / "test_math.txt"
    f_multi = data_dir / "test_multi.txt"
    f_case  = data_dir / "test_case_ood.txt"

    f_train.write_text(full_train, encoding="utf-8")
    f_prose.write_text(test_prose, encoding="utf-8")
    f_code.write_text(test_code, encoding="utf-8")
    f_math.write_text(test_math, encoding="utf-8")
    f_multi.write_text(test_multi, encoding="utf-8")
    f_case.write_text(test_case_ood, encoding="utf-8")

    print(
        f"  Train corpus : {f_train.stat().st_size / (1024*1024):.2f} MB\n"
        f"  Held-out Test: Prose={f_prose.stat().st_size/1024:.1f}KB, "
        f"Code={f_code.stat().st_size/1024:.1f}KB, "
        f"Math/Hex={f_math.stat().st_size/1024:.1f}KB, "
        f"Multilingual={f_multi.stat().st_size/1024:.1f}KB, "
        f"Case-OOD={f_case.stat().st_size/1024:.1f}KB"
    )
    print(f"  GPU Hardware : {gpu_device_name() or 'None'}")

    results_all = {}
    eval_bin = ROOT / "bin" / "sota_eval"

    for vsize in (4096, 8192, 16384):
        jpath = data_dir / f"results_v{vsize}.json"
        cmd = [
            str(eval_bin),
            str(f_train),
            str(f_prose),
            str(f_code),
            str(f_math),
            str(f_multi),
            str(f_case),
            str(vsize),
            str(jpath),
        ]
        subprocess.run(cmd, check=True)
        results_all[str(vsize)] = json.loads(jpath.read_text(encoding="utf-8"))

    summary_path = data_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(results_all, indent=2), encoding="utf-8")

    # Train and persist default production 16k PRISM model
    model_out = models_dir / "prism_16k.prsm"
    tok = PrismTokenizer.train(full_train, vocab_size=16384)
    tok.save(model_out)
    st = tok.stats()
    print(
        f"\nSaved production reference model -> {model_out} ({model_out.stat().st_size / 1024:.1f} KB)\n"
        f"  Stats: vocab_size={st.vocab_size}, max_token_bytes={st.max_token_bytes}, "
        f"superwords={st.num_superwords}, numeric_atoms={st.num_numeric_tokens}"
    )


if __name__ == "__main__":
    main()
