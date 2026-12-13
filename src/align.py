from collections import Counter
import unicodedata as ud

from rapidfuzz.distance import Levenshtein

GLYPHS = ("口ロ", "力カ", "夕タ", "二ニ", "工エ", "一ー", "八ハ", "日曰", "未末", "土士", "人入", "目日")
VOICED = {chr(n): ud.decomposition(chr(n)).split()[0]
          for n in range(0x3040, 0x3100) if ud.decomposition(chr(n)).endswith(("3099", "309A"))}


def category(a, b):
    if a in VOICED or b in VOICED or b in "ﾞﾟ":
        return "voicing"
    if ud.category(a).startswith("P") or ud.category(b).startswith("P") or abs(ord(a)-ord(b)) == 65248:
        return "punct_width"
    if any(a in group and b in group for group in GLYPHS):
        return "similar_glyph"
    return "other"


def align(ref, draft):
    if not ref or abs(len(ref)-len(draft)) > .15 * len(ref):
        return
    ops = Levenshtein.editops(ref, draft)
    if len(ops) > .25 * len(ref):
        return
    replacements = [(i, j) for tag, i, j in ops if tag == "replace"]
    spans = []
    for i, j in replacements:
        if spans and spans[-1][1] == i and spans[-1][3] == j:
            spans[-1][1] += 1
            spans[-1][3] += 1
        else:
            spans.append([i, i+1, j, j+1])
    errors = []
    for a, b, c, d in spans:
        mode = "isolated" if b-a == 1 else "adjacent"
        kind = Counter(category(x, y) for x, y in zip(ref[a:b], draft[c:d])).most_common(1)[0][0]
        errors.append([a, b, mode + ":" + kind, draft[c:d]])
    # Source boundaries map to draft boundaries even across insertions and deletions.
    mapping = [0] * (len(ref)+1)
    for tag, i, end, j, stop in ops.as_opcodes():
        for k in range(i, end+1):
            mapping[k] = min(stop, j+k-i)
    mapping[0], mapping[-1] = 0, len(draft)
    return dict(errors=errors, mapping=mapping, draft=draft, edits=len(ops))


def profile(rows):
    lengths, matrix = Counter(), Counter()
    chars = edits = 0
    for row in rows:
        if row["split"] != "train":
            continue
        chars += len(row["text"])
        edits += row["edits"]
        for a, b, _, wrong in row["errors"]:
            lengths[b-a] += 1
            matrix.update(x + "→" + y for x, y in zip(row["text"][a:b], wrong))
    if not chars:
        raise ValueError("No aligned training pages")
    return dict(split="train", chars=chars, error_density=edits/chars,
                span_lengths=lengths, confusions=matrix,
                frequent=sorted({k[0] for k, count in matrix.most_common(256) if count >= 2}))
