import hashlib
import re
import tempfile
import unicodedata

import numpy as np

KANA = re.compile("[ぁ-ゖァ-ヺｦ-ﾝ]")
BAD = re.compile("[\ufffd\ue000-\uf8ff\U000f0000-\U0010fffd]")
URL = re.compile(r"https?://\S+")
COEFF = np.random.default_rng(42).integers(1, 2**64, (80, 1), dtype=np.uint64) | 1


def normalize(text):
    text = text.translate({0: None, 0xfeff: None, 0x200b: None})
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def quality(text):
    if len(text) < 50 or BAD.search(text) or "〓" in text:
        return False
    body = URL.sub("", text)
    return len(body) > len(text)/2 and len(KANA.findall(body)) > .15 * len(text)


def signature(text):
    # Polynomial 5-grams, then independent odd multipliers modulo 2**64.
    chars = np.frombuffer(text.encode("utf-32le"), "<u4").astype(np.uint64)
    grams = chars[:-4].copy()
    for i in range(1, 5):
        grams *= 1000003
        grams += chars[i:i+len(grams)]
    mins = np.full(80, 2**64-1, np.uint64)
    for start in range(0, len(grams), 4096):
        np.minimum(mins, (COEFF * grams[start:start+4096]).min(axis=1), out=mins)
    return mins.reshape(16, 5)


def shingles(text):
    return {text[i:i+5] for i in range(len(text)-4)}


class Index:
    def __init__(self):
        self.exact = set()
        self.bands = [{} for _ in range(16)]
        self.file = tempfile.TemporaryFile()

    def duplicate(self, text, sig):
        digest = hashlib.sha256(text.encode()).digest()
        if digest in self.exact:
            return True
        keys = [band.tobytes() for band in sig]
        hits = set()
        for band, key in zip(self.bands, keys):
            hits.update(band.get(key, ()))
        if hits:
            a = shingles(text)
            for pos, size in hits:
                self.file.seek(pos)
                b = shingles(self.file.read(size).decode())
                if len(a & b) >= .8 * len(a | b):
                    return True
        pos = self.file.seek(0, 2)
        size = self.file.write(text.encode())
        self.exact.add(digest)
        for band, key in zip(self.bands, keys):
            band.setdefault(key, []).append((pos, size))
        return False
