"""
PRISM: Place-aligned Reversible Information-theoretic Subword Morphism Tokenizer
Hybrid C++23 (AVX-512) + CUDA (Blackwell GPU) SOTA LLM Tokenizer SDK.
"""

from __future__ import annotations

import array
import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_void_p,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Union


# Reserved token constants
TOK_PAD     = 256
TOK_BOS     = 257
TOK_EOS     = 258
TOK_EOT     = 259
TOK_FIM_PRE = 260
TOK_FIM_SUF = 261
TOK_CAP     = 262
TOK_UPPER   = 263
NUM_RESERVED = 264

SPECIAL_NAMES = {
    TOK_PAD:     "<|pad|>",
    TOK_BOS:     "<|bos|>",
    TOK_EOS:     "<|eos|>",
    TOK_EOT:     "<|eot|>",
    TOK_FIM_PRE: "<|fim_pre|>",
    TOK_FIM_SUF: "<|fim_suf|>",
    TOK_CAP:     "<|cap|>",
    TOK_UPPER:   "<|upper|>",
}


class _PrismTrainConfig(Structure):
    _fields_ = [
        ("vocab_size", c_uint32),
        ("min_pair_freq", c_uint32),
        ("em_iterations", c_uint32),
        ("pmi_threshold", c_float),
        ("Candidate_oversample", c_float),
        ("enable_case_morphism", c_int),
        ("enable_numeric_alignment", c_int),
        ("enable_superwords", c_int),
        ("num_threads", c_uint32),
    ]


class _PrismStats(Structure):
    _fields_ = [
        ("vocab_size", c_uint32),
        ("max_token_bytes", c_uint32),
        ("num_superwords", c_uint32),
        ("num_numeric_tokens", c_uint32),
        ("enable_case_morphism", c_int),
        ("enable_numeric_alignment", c_int),
    ]


@dataclass(frozen=True)
class TokenizerStats:
    vocab_size: int
    max_token_bytes: int
    num_superwords: int
    num_numeric_tokens: int
    enable_case_morphism: bool
    enable_numeric_alignment: bool


def _load_lib() -> ctypes.CDLL:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "lib" / "libprism.so",
        Path.cwd() / "lib" / "libprism.so",
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _bind_signatures(lib)
            return lib
    raise FileNotFoundError(
        f"Could not find libprism.so in {[str(c) for c in candidates]}. Run `make` first."
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.prism_default_train_config.argtypes = [POINTER(_PrismTrainConfig)]
    lib.prism_default_train_config.restype = None

    lib.prism_train_from_bytes.argtypes = [POINTER(c_uint8), c_size_t, POINTER(_PrismTrainConfig)]
    lib.prism_train_from_bytes.restype = c_void_p

    lib.prism_train_from_file.argtypes = [c_char_p, POINTER(_PrismTrainConfig)]
    lib.prism_train_from_file.restype = c_void_p

    lib.prism_load.argtypes = [c_char_p]
    lib.prism_load.restype = c_void_p

    lib.prism_save.argtypes = [c_void_p, c_char_p]
    lib.prism_save.restype = c_int

    lib.prism_free.argtypes = [c_void_p]
    lib.prism_free.restype = None

    lib.prism_get_stats.argtypes = [c_void_p, POINTER(_PrismStats)]
    lib.prism_get_stats.restype = None

    lib.prism_vocab_size.argtypes = [c_void_p]
    lib.prism_vocab_size.restype = c_uint32

    lib.prism_token_cost.argtypes = [c_void_p, c_uint32]
    lib.prism_token_cost.restype = c_uint16

    lib.prism_token_bytes.argtypes = [c_void_p, c_uint32, POINTER(POINTER(c_uint8)), POINTER(c_uint32)]
    lib.prism_token_bytes.restype = c_int

    lib.prism_Piece_to_id.argtypes = [c_void_p, POINTER(c_uint8), c_uint32]
    lib.prism_Piece_to_id.restype = c_int64

    lib.prism_encode.argtypes = [c_void_p, POINTER(c_uint8), c_size_t, POINTER(c_uint32), c_size_t, c_uint32]
    lib.prism_encode.restype = c_size_t

    lib.prism_encode_batch.argtypes = [
        c_void_p,
        POINTER(POINTER(c_uint8)),
        POINTER(c_size_t),
        c_size_t,
        POINTER(c_uint32),
        c_size_t,
        POINTER(c_size_t),
        c_uint32,
    ]
    lib.prism_encode_batch.restype = c_size_t

    lib.prism_decode.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, POINTER(c_uint8), c_size_t]
    lib.prism_decode.restype = c_size_t

    lib.prism_stream_decoder_create.argtypes = [c_void_p]
    lib.prism_stream_decoder_create.restype = c_void_p

    lib.prism_stream_decoder_reset.argtypes = [c_void_p]
    lib.prism_stream_decoder_reset.restype = None

    lib.prism_stream_decoder_free.argtypes = [c_void_p]
    lib.prism_stream_decoder_free.restype = None

    lib.prism_stream_decoder_push.argtypes = [c_void_p, c_uint32, POINTER(c_uint8), c_size_t]
    lib.prism_stream_decoder_push.restype = c_size_t

    lib.prism_stream_decoder_flush.argtypes = [c_void_p, POINTER(c_uint8), c_size_t]
    lib.prism_stream_decoder_flush.restype = c_size_t

    # GPU bindings
    lib.prism_gpu_available.argtypes = []
    lib.prism_gpu_available.restype = c_int

    lib.prism_gpu_device_name.argtypes = [ctypes.c_char_p, c_size_t]
    lib.prism_gpu_device_name.restype = c_int

    lib.prism_gpu_create.argtypes = [c_void_p]
    lib.prism_gpu_create.restype = c_void_p

    lib.prism_gpu_free.argtypes = [c_void_p]
    lib.prism_gpu_free.restype = None

    lib.prism_gpu_encode.argtypes = [
        c_void_p, POINTER(c_uint8), c_size_t, POINTER(c_uint32), c_size_t, POINTER(c_double)
    ]
    lib.prism_gpu_encode.restype = c_size_t

    lib.prism_gpu_benchmark_vram_encode.argtypes = [
        c_void_p, POINTER(c_uint8), c_size_t, c_uint32, POINTER(c_double)
    ]
    lib.prism_gpu_benchmark_vram_encode.restype = c_size_t

    lib.prism_gpu_decode.argtypes = [
        c_void_p, POINTER(c_uint32), c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_double)
    ]
    lib.prism_gpu_decode.restype = c_size_t

    lib.prism_gpu_benchmark_vram_decode.argtypes = [
        c_void_p, POINTER(c_uint32), c_size_t, c_uint32, POINTER(c_double)
    ]
    lib.prism_gpu_benchmark_vram_decode.restype = c_size_t


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def gpu_available() -> bool:
    return bool(_get_lib().prism_gpu_available())


def gpu_device_name() -> Optional[str]:
    lib = _get_lib()
    buf = ctypes.create_string_buffer(256)
    if lib.prism_gpu_device_name(buf, 256):
        return buf.value.decode("utf-8", errors="replace")
    return None


class StreamDecoder:
    """Stateful token-by-token streaming UTF-8 + Case-Morphism decoder for LLM generation."""

    def __init__(self, tokenizer: "PrismTokenizer") -> None:
        self._lib = _get_lib()
        self._tok = tokenizer  # keep alive
        self._handle = self._lib.prism_stream_decoder_create(tokenizer._handle)
        if not self._handle:
            raise RuntimeError("Failed to create PrismStreamDecoder")
        self._buf = (c_uint8 * 256)()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.prism_stream_decoder_free(self._handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.prism_stream_decoder_reset(self._handle)

    def push_bytes(self, token_id: int) -> bytes:
        n = self._lib.prism_stream_decoder_push(self._handle, c_uint32(token_id), self._buf, 256)
        return bytes(self._buf[:n])

    def push(self, token_id: int) -> str:
        return self.push_bytes(token_id).decode("utf-8", errors="replace")

    def flush_bytes(self) -> bytes:
        n = self._lib.prism_stream_decoder_flush(self._handle, self._buf, 256)
        return bytes(self._buf[:n])

    def flush(self) -> str:
        return self.flush_bytes().decode("utf-8", errors="replace")


class PrismTokenizer:
    """
    PRISM SOTA LLM Tokenizer.
    Combines:
      1. Exact Minimum Description Length (MDL) Viterbi Lattice Segmentation
      2. Reversible Single-Lookback Case Morphisms (<|cap|>, <|upper|>)
      3. Decimal-Anchored Radix-1000 & Hex-Byte Place-Value Factorization
      4. PMI-Gated Cross-Boundary Superwords & Dead-Bridge Pruning (0% dead tokens)
      5. Bit-Identical C++23 AVX-512 CPU + CUDA Blackwell GPU Execution
    """

    def __init__(self, handle: int) -> None:
        if not handle:
            raise ValueError("Null PrismTokenizer handle")
        self._lib = _get_lib()
        self._handle = c_void_p(handle)
        self._gpu_ctx: Optional[c_void_p] = None

    def __del__(self) -> None:
        if getattr(self, "_gpu_ctx", None):
            self._lib.prism_gpu_free(self._gpu_ctx)
            self._gpu_ctx = None
        if getattr(self, "_handle", None):
            self._lib.prism_free(self._handle)
            self._handle = None

    @classmethod
    def train(
        cls,
        corpus: Union[str, bytes],
        vocab_size: int = 16384,
        *,
        min_pair_freq: int = 2,
        em_iterations: int = 5,
        pmi_threshold: float = 4.5,
        candidate_oversample: float = 1.65,
        enable_case_morphism: bool = True,
        enable_numeric_alignment: bool = True,
        enable_superwords: bool = True,
        num_threads: int = 0,
    ) -> "PrismTokenizer":
        lib = _get_lib()
        raw = corpus.encode("utf-8") if isinstance(corpus, str) else bytes(corpus)
        cfg = _PrismTrainConfig()
        lib.prism_default_train_config(byref(cfg))
        cfg.vocab_size = vocab_size
        cfg.min_pair_freq = min_pair_freq
        cfg.em_iterations = em_iterations
        cfg.pmi_threshold = pmi_threshold
        cfg.Candidate_oversample = candidate_oversample
        cfg.enable_case_morphism = 1 if enable_case_morphism else 0
        cfg.enable_numeric_alignment = 1 if enable_numeric_alignment else 0
        cfg.enable_superwords = 1 if enable_superwords else 0
        cfg.num_threads = num_threads

        arr = (c_uint8 * len(raw)).from_buffer_copy(raw) if raw else (c_uint8 * 1)()
        handle = lib.prism_train_from_bytes(arr, len(raw), byref(cfg))
        if not handle:
            raise RuntimeError("PRISM training failed")
        return cls(handle)

    @classmethod
    def train_file(
        cls,
        path: Union[str, Path],
        vocab_size: int = 16384,
        *,
        min_pair_freq: int = 2,
        em_iterations: int = 5,
        pmi_threshold: float = 4.5,
        candidate_oversample: float = 1.65,
        enable_case_morphism: bool = True,
        enable_numeric_alignment: bool = True,
        enable_superwords: bool = True,
        num_threads: int = 0,
    ) -> "PrismTokenizer":
        lib = _get_lib()
        cfg = _PrismTrainConfig()
        lib.prism_default_train_config(byref(cfg))
        cfg.vocab_size = vocab_size
        cfg.min_pair_freq = min_pair_freq
        cfg.em_iterations = em_iterations
        cfg.pmi_threshold = pmi_threshold
        cfg.Candidate_oversample = candidate_oversample
        cfg.enable_case_morphism = 1 if enable_case_morphism else 0
        cfg.enable_numeric_alignment = 1 if enable_numeric_alignment else 0
        cfg.enable_superwords = 1 if enable_superwords else 0
        cfg.num_threads = num_threads

        handle = lib.prism_train_from_file(str(path).encode("utf-8"), byref(cfg))
        if not handle:
            raise RuntimeError(f"PRISM file training failed on {path}")
        return cls(handle)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PrismTokenizer":
        lib = _get_lib()
        handle = lib.prism_load(str(path).encode("utf-8"))
        if not handle:
            raise FileNotFoundError(f"Failed to load PRISM model from {path}")
        return cls(handle)

    def save(self, path: Union[str, Path]) -> None:
        ok = self._lib.prism_save(self._handle, str(path).encode("utf-8"))
        if not ok:
            raise IOError(f"Failed to save PRISM model to {path}")

    @property
    def vocab_size(self) -> int:
        return int(self._lib.prism_vocab_size(self._handle))

    def stats(self) -> TokenizerStats:
        st = _PrismStats()
        self._lib.prism_get_stats(self._handle, byref(st))
        return TokenizerStats(
            vocab_size=int(st.vocab_size),
            max_token_bytes=int(st.max_token_bytes),
            num_superwords=int(st.num_superwords),
            num_numeric_tokens=int(st.num_numeric_tokens),
            enable_case_morphism=bool(st.enable_case_morphism),
            enable_numeric_alignment=bool(st.enable_numeric_alignment),
        )

    def token_bytes(self, token_id: int) -> bytes:
        ptr = POINTER(c_uint8)()
        length = c_uint32(0)
        ok = self._lib.prism_token_bytes(self._handle, c_uint32(token_id), byref(ptr), byref(length))
        if not ok or length.value == 0:
            return b""
        return ctypes.string_at(ptr, length.value)

    def token_repr(self, token_id: int) -> str:
        if token_id in SPECIAL_NAMES:
            return SPECIAL_NAMES[token_id]
        raw = self.token_bytes(token_id)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return "".join(f"\\x{b:02x}" for b in raw)

    def token_cost_bits(self, token_id: int) -> float:
        return float(self._lib.prism_token_cost(self._handle, c_uint32(token_id))) / 256.0

    def piece_to_id(self, piece: Union[str, bytes]) -> Optional[int]:
        raw = piece.encode("utf-8") if isinstance(piece, str) else bytes(piece)
        arr = (c_uint8 * len(raw)).from_buffer_copy(raw) if raw else (c_uint8 * 1)()
        res = int(self._lib.prism_Piece_to_id(self._handle, arr, len(raw)))
        return res if res >= 0 else None

    def _ensure_gpu(self) -> c_void_p:
        if self._gpu_ctx is None:
            ctx = self._lib.prism_gpu_create(self._handle)
            if not ctx:
                raise RuntimeError("CUDA GPU context unavailable")
            self._gpu_ctx = c_void_p(ctx)
        return self._gpu_ctx

    def encode_bytes(
        self,
        data: bytes,
        *,
        device: str = "cpu",
        num_threads: int = 1,
    ) -> List[int]:
        n_bytes = len(data)
        if n_bytes == 0:
            return []
        in_arr = (c_uint8 * n_bytes).from_buffer_copy(data)
        out_arr = (c_uint32 * n_bytes)()
        if device == "gpu" or device == "cuda":
            ctx = self._ensure_gpu()
            ms = c_double(0.0)
            n_tok = self._lib.prism_gpu_encode(ctx, in_arr, n_bytes, out_arr, n_bytes, byref(ms))
        else:
            n_tok = self._lib.prism_encode(
                self._handle, in_arr, n_bytes, out_arr, n_bytes, c_uint32(num_threads)
            )
        return list(out_arr[:n_tok])

    def encode(
        self,
        text: Union[str, bytes],
        *,
        device: str = "cpu",
        num_threads: int = 1,
    ) -> List[int]:
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        return self.encode_bytes(raw, device=device, num_threads=num_threads)

    def encode_batch(
        self,
        texts: Sequence[Union[str, bytes]],
        *,
        num_threads: int = 0,
    ) -> List[List[int]]:
        n = len(texts)
        if n == 0:
            return []
        raws = [t.encode("utf-8") if isinstance(t, str) else bytes(t) for t in texts]
        total_cap = sum(len(r) for r in raws)
        if total_cap == 0:
            return [[] for _ in texts]

        bufs = [(c_uint8 * max(1, len(r))).from_buffer_copy(r) if r else (c_uint8 * 1)() for r in raws]
        ptrs = (POINTER(c_uint8) * n)(*[ctypes.cast(b, POINTER(c_uint8)) for b in bufs])
        lens = (c_size_t * n)(*[len(r) for r in raws])
        offsets = (c_size_t * (n + 1))()
        flat_out = (c_uint32 * total_cap)()

        self._lib.prism_encode_batch(
            self._handle, ptrs, lens, n, flat_out, total_cap, offsets, c_uint32(num_threads)
        )
        return [list(flat_out[offsets[i] : offsets[i + 1]]) for i in range(n)]

    def encode_array(
        self,
        data: Union[str, bytes],
        *,
        device: str = "cpu",
        num_threads: int = 1,
    ) -> "array.array[int]":
        """Zero-boxing fast path returning a contiguous C uint32 `array.array('I')` buffer."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        n_bytes = len(raw)
        out = array.array("I")
        if n_bytes == 0:
            return out
        in_arr = (c_uint8 * n_bytes).from_buffer_copy(raw)
        out_arr = (c_uint32 * n_bytes)()
        if device in ("gpu", "cuda"):
            ctx = self._ensure_gpu()
            ms = c_double(0.0)
            n_tok = self._lib.prism_gpu_encode(ctx, in_arr, n_bytes, out_arr, n_bytes, byref(ms))
        else:
            n_tok = self._lib.prism_encode(
                self._handle, in_arr, n_bytes, out_arr, n_bytes, c_uint32(num_threads)
            )
        out.frombytes(ctypes.string_at(out_arr, n_tok * 4))
        return out

    def decode_bytes(self, ids: Union[Sequence[int], "array.array[int]"], *, device: str = "cpu") -> bytes:
        n_ids = len(ids)
        if n_ids == 0:
            return b""
        if isinstance(ids, array.array) and ids.typecode == "I":
            id_arr = (c_uint32 * n_ids).from_buffer_copy(ids)
        else:
            id_arr = (c_uint32 * n_ids)(*ids)
        if device == "gpu" or device == "cuda":
            ctx = self._ensure_gpu()
            needed = self._lib.prism_decode(self._handle, id_arr, n_ids, None, 0)
            if needed == 0:
                return b""
            out_buf = (c_uint8 * needed)()
            ms = c_double(0.0)
            written = self._lib.prism_gpu_decode(ctx, id_arr, n_ids, out_buf, needed, byref(ms))
            return bytes(out_buf[:written])

        needed = self._lib.prism_decode(self._handle, id_arr, n_ids, None, 0)
        if needed == 0:
            return b""
        out_buf = (c_uint8 * needed)()
        written = self._lib.prism_decode(self._handle, id_arr, n_ids, out_buf, needed)
        return bytes(out_buf[:written])

    def decode(self, ids: Sequence[int], *, device: str = "cpu", errors: str = "replace") -> str:
        return self.decode_bytes(ids, device=device).decode("utf-8", errors=errors)

    def stream_decoder(self) -> StreamDecoder:
        return StreamDecoder(self)

    def inspect(self, text: Union[str, bytes]) -> List[Tuple[int, str, float]]:
        ids = self.encode(text)
        return [(tid, self.token_repr(tid), round(self.token_cost_bits(tid), 2)) for tid in ids]

    def benchmark_gpu_vram(
        self,
        data: Union[str, bytes],
        iterations: int = 20,
    ) -> dict:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        ctx = self._ensure_gpu()
        in_arr = (c_uint8 * len(raw)).from_buffer_copy(raw)
        enc_ms = c_double(0.0)
        n_tok = int(
            self._lib.prism_gpu_benchmark_vram_encode(ctx, in_arr, len(raw), c_uint32(iterations), byref(enc_ms))
        )

        ids = self.encode_bytes(raw, device="gpu")
        id_arr = (c_uint32 * len(ids))(*ids)
        dec_ms = c_double(0.0)
        n_bytes = int(
            self._lib.prism_gpu_benchmark_vram_decode(ctx, id_arr, len(ids), c_uint32(iterations), byref(dec_ms))
        )
        mb = len(raw) / (1024.0 * 1024.0)
        return {
            "tokens": n_tok,
            "decoded_bytes": n_bytes,
            "encode_kernel_ms": enc_ms.value,
            "encode_vram_mb_s": mb / (enc_ms.value / 1000.0) if enc_ms.value > 0 else 0.0,
            "decode_kernel_ms": dec_ms.value,
            "decode_vram_mb_s": mb / (dec_ms.value / 1000.0) if dec_ms.value > 0 else 0.0,
        }
