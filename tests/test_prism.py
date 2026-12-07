#!/usr/bin/env python3
"""
Comprehensive correctness, invariant, morphism, numeric-alignment, streaming,
CPU/GPU bit-parity, and randomized fuzz test suite for PRISM Tokenizer.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prism import (
    NUM_RESERVED,
    TOK_BOS,
    TOK_CAP,
    TOK_EOS,
    TOK_UPPER,
    PrismTokenizer,
    gpu_available,
    gpu_device_name,
)


def build_training_corpus() -> str:
    prose = (
        "The transformer architecture relies heavily on the quality of its subword vocabulary. "
        "When photosynthesis converts photons into chemical energy inside chloroplasts, "
        "photosynthesis demonstrates remarkable quantum efficiency. "
        "Information theory and minimum description length guide optimal lattice segmentation. "
        "In the beginning of the experiment, the researchers observed that standard greedy merges "
        "waste thousands of embedding rows on redundant case duplicates and dead bridge tokens.\n"
    ) * 40

    code = (
        "def compute_attention_scores(self, query_tensor, key_tensor, mask=None):\n"
        "    if mask is not None:\n"
        "        scores = scores + mask\n"
        "    return self.dropout(scores)\n"
        "std::vector<uint32_t> encode_lattice(const uint8_t* ptr, size_t len) {\n"
        "    if (ptr == nullptr || len == 0) return {};\n"
        "    uint64_t addr = 0xdeadbeefcafe0123ULL;\n"
        "    double pi = 3.141592653589793;\n"
        "    int64_t population = 1234567890;\n"
        "    return result;\n"
        "}\n"
        '{"url": "https://example.org/api/v2/models", "status": 200, "latency_ms": 14.250}\n'
    ) * 35

    multilingual = (
        "人工智能与大型语言模型的分词器设计至关重要。日本語の形態素解析とサブワード分割。"
        "التعلم العميق ومعالجة اللغات الطبيعية. Современные языковые модели и токенизация. "
        "한국어 자연어 처리와 토큰화 기술. नमस्ते दुनिया, भाषा मॉडल! "
        "Emojis & ZWJ: 🚀🔥🧠 👨‍👩‍👧‍👦 🏳️‍🌈 👩🏽‍🔬 ✨\n"
    ) * 25

    return prose + code + multilingual


class TestPrismTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = build_training_corpus()
        cls.tok = PrismTokenizer.train(
            cls.corpus,
            vocab_size=4096,
            em_iterations=5,
            enable_case_morphism=True,
            enable_numeric_alignment=True,
            enable_superwords=True,
        )

    def test_01_basic_roundtrip_all_domains(self) -> None:
        samples = [
            "",
            "a",
            "Z",
            "Hello, World!",
            "   \n\n\t   \r\n  ",
            self.corpus[:15000],
            "Photosynthesis and PHOTOSYNTHESIS and photosynthesis!",
            "HTTPServerConnectionError vs http_server_connection_error",
            "Arithmetic: 1234567 + 89567 = 1324134, pi = 3.1415926, hex = 0xdeadbeef01",
            "Multilingual: 量子计算與深度學習 🚀 👨‍👩‍👧‍👦 café naïve résumé αβγδ ∑∫∂√∞",
        ]
        for s in samples:
            ids = self.tok.encode(s)
            self.assertLessEqual(len(ids), len(s.encode("utf-8")), "Invariant len(tokens) <= len(bytes) violated!")
            dec = self.tok.decode(ids)
            self.assertEqual(dec, s)

    def test_02_case_morphism_stem_sharing(self) -> None:
        # " photosynthesis" appeared only lowercase in training corpus!
        lower_ids = self.tok.encode(" photosynthesis")
        title_ids = self.tok.encode(" Photosynthesis")
        upper_ids = self.tok.encode(" PHOTOSYNTHESIS")

        self.assertEqual(self.tok.decode(lower_ids), " photosynthesis")
        self.assertEqual(self.tok.decode(title_ids), " Photosynthesis")
        self.assertEqual(self.tok.decode(upper_ids), " PHOTOSYNTHESIS")

        # Verify lowercase is 1 single stem token, and TitleCase / UPPERCASE reuse that EXACT stem token via <|cap|> / <|upper|>!
        self.assertEqual(len(lower_ids), 1, f"Expected 1 token for lowercase stem, got {self.tok.inspect(' photosynthesis')}")
        stem_id = lower_ids[0]
        self.assertEqual(title_ids, [TOK_CAP, stem_id], f"Expected [<|cap|>, stem], got {self.tok.inspect(' Photosynthesis')}")
        self.assertEqual(upper_ids, [TOK_UPPER, stem_id], f"Expected [<|upper|>, stem], got {self.tok.inspect(' PHOTOSYNTHESIS')}")

    def test_03_decimal_anchored_radix_and_hex_alignment(self) -> None:
        # Train a V=8192 model so all 000..999 radix-1000 atoms are seeded
        tok8k = PrismTokenizer.train(self.corpus, vocab_size=8192, em_iterations=4)

        t_a = [tok8k.token_repr(i) for i in tok8k.encode("1234567")]
        t_b = [tok8k.token_repr(i) for i in tok8k.encode("89567")]
        self.assertEqual(t_a, ["1", "234", "567"], f"Right-aligned integer failed: {t_a}")
        self.assertEqual(t_b, ["89", "567"], f"Right-aligned integer failed: {t_b}")
        # Trailing ones-place radix-1000 token ID is 100% invariant regardless of prefix length or leading space!
        self.assertEqual(tok8k.encode("1234567")[-1], tok8k.encode(" 89567")[-1])

        # Decimal fractions left-align away from '.'!
        t_dec = [tok8k.token_repr(i) for i in tok8k.encode("3.1415926")]
        self.assertEqual(t_dec, ["3", ".", "141", "592", "6"], f"Decimal-anchored fraction failed: {t_dec}")

        # Hex literals align on 2-nibble byte boundaries after '0x'!
        hex_pieces = []
        # Reconstruct rendered pieces respecting morphisms
        dec_bytes = tok8k.decode_bytes(tok8k.encode("0xdeadbeef"))
        self.assertEqual(dec_bytes, b"0xdeadbeef")
        # Check fences prevented crossing '0x' or mixing >2 nibbles
        for tid, rep, _ in tok8k.inspect("0x1a2b3c4d"):
            if tid not in (TOK_CAP, TOK_UPPER):
                self.assertLessEqual(len(rep), 2, f"Hex byte alignment exceeded 2 chars: {rep}")

        # Code identifier with <=3 digit suffix stays mergeable
        self.assertEqual(tok8k.decode(tok8k.encode("uint32_t")), "uint32_t")

    def test_04_arbitrary_binary_and_malformed_utf8_fuzz(self) -> None:
        rng = random.Random(20261207)

        # Every single byte 0x00..0xFF individually and concatenated
        all_256 = bytes(range(256))
        ids = self.tok.encode_bytes(all_256)
        self.assertEqual(self.tok.decode_bytes(ids), all_256)

        # 300 random binary & adversarial UTF-8/ASCII/number mixes
        for step in range(300):
            mode = step % 4
            if mode == 0:
                ln = rng.randint(0, 2500)
                blob = rng.randbytes(ln)
            elif mode == 1:
                # Adversarial case patterns: McDonald, iPhone, HTTPSConnection, XMLParser, A, AB, aB, AbC
                alphabet = ["A", "B", "a", "b", " ", "\n", "_", "0", "9", ".", "0x", "Photosynthesis", "HTTP"]
                blob = "".join(rng.choices(alphabet, k=rng.randint(1, 300))).encode("utf-8")
            elif mode == 2:
                # Broken UTF-8 lead/continuation bytes mixed with valid emoji & NUL bytes
                parts = [b"\x00\xff\xfe\xc0\xaf\xed\xa0\x80", "🚀👨‍👩‍👧‍👦日本語".encode("utf-8"), b"12345.67890"]
                blob = b"".join(rng.choices(parts, k=40))
            else:
                # Multi-chunk > 4KB mixed buffer
                blob = (self.corpus[:1800].encode("utf-8") + rng.randbytes(300)) * 3

            enc1 = self.tok.encode_bytes(blob, num_threads=1)
            enc_mt = self.tok.encode_bytes(blob, num_threads=8)
            self.assertEqual(enc1, enc_mt, f"1-thread vs multi-thread mismatch at step {step}")
            self.assertLessEqual(len(enc1), len(blob))
            out = self.tok.decode_bytes(enc1)
            self.assertEqual(out, blob, f"Binary roundtrip mismatch at step {step}")

    def test_05_random_token_id_stream_totality(self) -> None:
        rng = random.Random(999)
        v = self.tok.vocab_size
        for _ in range(100):
            seq = [rng.randint(0, v - 1) for _ in range(rng.randint(1, 250))]
            # Inject tricky sequences: consecutive morphisms, morphism at EOF, control tokens
            seq.extend([TOK_CAP, TOK_CAP, TOK_UPPER, TOK_BOS, TOK_EOS, TOK_CAP])
            cpu_bytes = self.tok.decode_bytes(seq, device="cpu")
            self.assertIsInstance(cpu_bytes, bytes)
            if gpu_available():
                gpu_bytes = self.tok.decode_bytes(seq, device="gpu")
                self.assertEqual(cpu_bytes, gpu_bytes, "CPU vs GPU decode mismatch on random ID stream!")

    def test_06_streaming_decoder_utf8_and_morphisms(self) -> None:
        text = "Photosynthesis in 日本語 🚀👨‍👩‍👧‍👦 and HTTP_SERVER 0xdeadbeef 3.14159!"
        ids = self.tok.encode(text)
        # Also test forced single-byte UTF-8 splitting by encoding raw UTF-8 bytes as IDs 0..255!
        raw_byte_ids = list(text.encode("utf-8"))

        for seq in (ids, raw_byte_ids):
            sd = self.tok.stream_decoder()
            chunks = []
            for tid in seq:
                piece = sd.push(tid)
                # Ensure replacement char U+FFFD was never spuriously emitted from split valid UTF-8!
                self.assertNotIn("\ufffd", piece, "StreamDecoder emitted U+FFFD on split valid UTF-8!")
                chunks.append(piece)
            chunks.append(sd.flush())
            self.assertEqual("".join(chunks), text)

    def test_07_save_load_and_batch_encode(self) -> None:
        texts = [
            "First batch document with Photosynthesis and 1234567.",
            "Second document with std::vector<uint32_t> and 0xCAFEBABE!",
            "Third document: 量子力学と機械学習 🚀✨",
            "",
        ]
        batch_res = self.tok.encode_batch(texts, num_threads=4)
        for t, ids in zip(texts, batch_res):
            self.assertEqual(ids, self.tok.encode(t))

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "test_model.prsm"
            self.tok.save(model_path)
            loaded = PrismTokenizer.load(model_path)
            self.assertEqual(loaded.vocab_size, self.tok.vocab_size)
            for t in texts:
                self.assertEqual(loaded.encode(t), self.tok.encode(t))

    def test_08_gpu_blackwell_bit_exact_parity(self) -> None:
        if not gpu_available():
            self.skipTest("CUDA GPU not available")
        print(f"\n  [GPU Detected] {gpu_device_name()}")

        # Test multi-megabyte diverse payload across hundreds of canonical chunks
        rng = random.Random(42)
        payload = (
            self.corpus.encode("utf-8") * 6
            + b"\nPhotosynthesis PHOTOSYNTHESIS McDonald HTTPServer 123456789.987654321 0xdeadbeef\n" * 200
            + rng.randbytes(8192)
        )
        cpu_ids = self.tok.encode_bytes(payload, device="cpu", num_threads=12)
        gpu_ids = self.tok.encode_bytes(payload, device="gpu")
        self.assertEqual(
            cpu_ids,
            gpu_ids,
            "GPU Viterbi Lattice output differed from CPU Viterbi Lattice output!",
        )

        gpu_decoded = self.tok.decode_bytes(gpu_ids, device="gpu")
        self.assertEqual(gpu_decoded, payload, "GPU parallel decode roundtrip failed!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
