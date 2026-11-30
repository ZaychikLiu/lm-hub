"""Small tokenizer contract; third-party implementations are loaded on demand."""
from __future__ import annotations

import hashlib
import json
from numbers import Integral


class ByteTokenizer:
    """UTF-8 bytes 0..255, followed by BOS=256, EOS=257 and PAD=258.

    Special tokens represent zero source bytes. ``decode_bytes`` is lossless even
    for slices that split a UTF-8 code point; ``decode`` defaults to strict UTF-8.
    """

    bos_id = bos_token_id = 256
    eos_id = eos_token_id = 257
    pad_id = pad_token_id = 258
    bos_token, eos_token, pad_token = "<bos>", "<eos>", "<pad>"

    def __init__(self, vocab_size: int = 259):
        if vocab_size != 259:
            raise ValueError("ByteTokenizer has exactly 259 tokens; set model vocab_size accordingly")
        self.vocab_size = vocab_size

    @property
    def sha256_fingerprint(self) -> str:
        return hashlib.sha256(b"lmhub-byte-v1:utf8:0-255:bos256:eos257:pad258").hexdigest()

    @property
    def fingerprint(self) -> str:
        return self.sha256_fingerprint

    def encode(self, text: str | bytes, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, (str, bytes)):
            raise TypeError("encode expects str or bytes")
        ids = list(text.encode("utf-8") if isinstance(text, str) else text)
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def _validate(self, token: int) -> int:
        if not isinstance(token, Integral) or not 0 <= token < self.vocab_size:
            raise ValueError(f"Invalid byte token ID: {token!r}")
        return int(token)

    def bytes_per_token(self, token_ids):
        """Exact source-byte lengths: integer for one ID, list for an iterable."""
        if isinstance(token_ids, Integral):
            return int(self._validate(token_ids) < 256)
        return [int(self._validate(t) < 256) for t in token_ids]

    def decode_bytes(self, token_ids, *, skip_special_tokens: bool = True) -> bytes:
        out = bytearray()
        for token in token_ids:
            token = self._validate(token)
            if token < 256:
                out.append(token)
            elif not skip_special_tokens:
                out.extend((self.bos_token, self.eos_token, self.pad_token)[token - 256].encode())
        return bytes(out)

    def decode(self, token_ids, *, skip_special_tokens: bool = True, errors: str = "strict") -> str:
        return self.decode_bytes(token_ids, skip_special_tokens=skip_special_tokens).decode("utf-8", errors)


class _TiktokenTokenizer:
    def __init__(self, encoding):
        self.encoding = encoding
        self.vocab_size = encoding.n_vocab
        self.eos_id = self.eos_token_id = encoding.eot_token
        self.bos_id = self.bos_token_id = None
        self.pad_id = self.pad_token_id = None
        # Hash the actual mapping, not a mutable model alias or package version.
        mapping = sorted((key.hex(), value) for key, value in encoding._mergeable_ranks.items())
        canonical = json.dumps([mapping, encoding._special_tokens, encoding._pat_str], sort_keys=True)
        self.sha256_fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        self.fingerprint = self.sha256_fingerprint

    def encode(self, text, *, add_bos=False, add_eos=False):
        if add_bos:
            raise ValueError("This tiktoken encoding has no BOS token")
        ids = self.encoding.encode_ordinary(text)
        return ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids, **kwargs):
        return self.encoding.decode(ids, **kwargs)

    def bytes_per_token(self, token_ids):
        special = set(self.encoding._special_tokens.values())
        def length(token):
            return 0 if token in special else len(self.encoding.decode_single_token_bytes(int(token)))
        return length(token_ids) if isinstance(token_ids, Integral) else [length(t) for t in token_ids]


def load_tokenizer(kind: str = "byte", name_or_path: str | None = None):
    """Load byte, tiktoken encoding, or a Hugging Face AutoTokenizer.

    HF tokenizers retain their native API. For exact BPB provide source-byte
    metadata with evaluation batches: arbitrary HF token decoding is not additive.
    Loading an HF tokenizer may download files when they are not cached.
    """
    if kind == "byte":
        if name_or_path is not None:
            raise ValueError("ByteTokenizer does not take a name_or_path")
        return ByteTokenizer()
    if kind == "tiktoken":
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("tiktoken tokenizer requires optional package 'tiktoken' (pip install tiktoken)") from exc
        return _TiktokenTokenizer(tiktoken.get_encoding(name_or_path or "cl100k_base"))
    if kind == "hf":
        if not name_or_path:
            raise ValueError("HF tokenizer requires name_or_path")
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError("HF tokenizer requires optional package 'transformers' (pip install transformers)") from exc
        return AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=False)
    raise ValueError(f"Unknown tokenizer kind: {kind!r}")
