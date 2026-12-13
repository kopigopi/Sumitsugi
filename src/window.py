import bisect
import re
import string

from src.align import VOICED


def pattern(frequent):
    chars = string.punctuation + "、。・「」『』【】〜…！？｡､｢｣･ﾞﾟ" + "".join(VOICED) + "".join(frequent)
    return re.compile("[" + re.escape(chars) + "！-／：-＠［-｀｛-～]")


def windows(text, offsets, size=2048, overlap=256):
    starts = [a for a, _ in offsets]
    boundaries = [bisect.bisect_left(starts, m.end()) for m in re.finditer(r"\n+", text)]
    lo = 0
    while lo < len(offsets):
        hi = min(len(offsets), lo+size)
        if hi < len(offsets):
            n = bisect.bisect_right(boundaries, hi)
            if n and boundaries[n-1] >= hi-overlap:
                hi = boundaries[n-1]
            while hi > lo and starts[hi] == starts[hi-1]:
                hi -= 1
        yield lo, hi
        if hi == len(offsets):
            break
        target = hi-overlap
        n = bisect.bisect_left(boundaries, target)
        nearby = boundaries[max(0, n-1):n+1]
        lo = min(nearby, key=lambda k: abs(k-target), default=target)
        if abs(lo-target) > overlap//2:
            lo = target
        while lo and starts[lo] == starts[lo-1]:
            lo -= 1


def project(offsets, start, end):
    left = bisect.bisect_right(offsets, start, key=lambda p: p[1])
    right = bisect.bisect_left(offsets, end, key=lambda p: p[0])
    return left, right


def chunks(row, tokenizer, confusable, audit=None):
    text = row["text"]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if 5 in ids:
        raise ValueError(row["doc_id"])
    for lo, hi in windows(text, offsets):
        part = offsets[lo:hi]
        a, b = part[0][0], part[-1][1]
        errors, types, originals = [], [], []
        for start, end, kind, _ in row.get("errors", []):
            if start < b and end > a:
                left, right = project(part, max(start, a), min(end, b))
                errors.append([left, right])
                types.append(kind)
                originals.append(text[max(start, a):min(end, b)])
        draft = []
        if "draft" in row:
            mapping = row["mapping"]
            draft = tokenizer.encode(row["draft"][mapping[a]:mapping[b]], add_special_tokens=False)
        indices = [i for i, (x, y) in enumerate(part) if confusable.search(text, x, y)]
        result = {key: row[key] for key in ("doc_id", "book_id", "source")}
        if audit is not None:
            audit.write(json_line(row["doc_id"], originals))
        yield dict(result, input_ids=ids[lo:hi], confusable_token_indices=indices,
                   real_error_spans=errors, error_types=types, ocr_draft_ids=draft)


def json_line(doc, originals):
    import json
    return json.dumps([doc, originals], ensure_ascii=False) + "\n"
