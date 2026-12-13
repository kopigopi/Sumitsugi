"""Token and exact-span recovery for deterministic OCR masks."""
import numpy as np


class Recovery:
    def __init__(self):
        self.hits = []
        self.confidence = []
        self.groups = {name: [] for name in
                       ("overall", "isolated", "adjacent", "punct_width", "voicing")}

    def update(self, labels, predictions, confidence, spans, kinds):
        positions = np.flatnonzero(labels != -100)
        matches = predictions == labels[positions, None]
        hits = np.column_stack((matches[:, 0], matches.any(axis=1)))
        self.hits.extend(hits)
        self.confidence.extend(confidence)
        # Multiple character errors can project to the same token.
        for (left, right), kind in zip(spans, kinds, strict=True):
            start, end = positions.searchsorted([left, right])
            if end-start != right-left or start == end:
                raise ValueError((left, right))
            exact = hits[start:end].all(axis=0)
            self.groups["overall"].append(exact)
            for tag in kind.split(":"):
                if tag in self.groups:
                    self.groups[tag].append(exact)

    def report(self):
        def rates(values):
            one, five = np.mean(values, axis=0).tolist() if values else (None, None)
            return dict(count=len(values), top1=one, top5=five)

        correct = np.asarray(self.hits)[:, 0]
        prob = np.asarray(self.confidence, dtype=float)
        good = float(prob[correct].mean()) if correct.any() else None
        bad = float(prob[~correct].mean()) if not correct.all() else None
        bins = np.minimum((prob*10).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=prob-correct)).sum()/len(prob)
        return dict(token=rates(self.hits),
                    span={k: rates(v) for k, v in self.groups.items()},
                    mean_p_correct=good, mean_p_wrong=bad, ece=float(ece),
                    separation=good-bad if None not in (good, bad) else None)
