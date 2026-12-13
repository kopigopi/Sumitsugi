"""Online absorbing-state corruption for unpadded ModernBERT Japanese windows."""
import numpy as np


def masked_slots(labels, capacity):
    """Pack flattened batch targets on CPU before device transfer."""
    positions = np.flatnonzero(labels != -100)
    if len(positions) > capacity:
        raise ValueError(f"{len(positions)} targets exceed capacity {capacity}")
    slots = np.zeros(capacity, dtype=np.int64)
    targets = np.full(capacity, -100, dtype=np.int64)
    slots[:len(positions)] = positions
    targets[:len(positions)] = labels.ravel()[positions]
    return slots, targets


class Collator:
    def __init__(self, seed=42, profile=None, max_length=None, noise=0):
        self.rng = np.random.default_rng(seed)
        self.max_length = max_length
        self.noise = noise
        profile = profile or {}
        self.density = np.clip(profile.get("error_density", .035), .002, .25)
        hist = profile.get("span_lengths") or {1: 7, 2: 2, 3: 1}
        self.lengths = list(map(int, hist))
        self.probs = np.array(list(hist.values()), float)
        self.probs /= self.probs.sum()

    def sample(self, row, mode):
        n = len(row["input_ids"][:self.max_length])
        rng = self.rng
        if mode == "wide":
            return rng.choice(n, max(1, round(n*rng.uniform(.05, .6))), replace=False)
        mask = np.zeros(n, bool)
        for a, b in row["real_error_spans"]:
            mask[a:b] = True
        if mode == "real":
            return np.flatnonzero(mask)
        if self.max_length:
            low = max(1, int(np.ceil(.01*n)))
            high = max(1, int(.15*n))
            target = int(np.clip(mask.sum(), low, high)) if mask.any() else rng.integers(low, high+1)
            if mask.sum() > target:
                indices = np.flatnonzero(mask)
                start = rng.integers(len(indices)-target+1)
                mask[:] = False
                mask[indices[start:start+target]] = True
        else:
            target = mask.sum() or max(1, round(n*self.density))
        if mask.sum() < target:
            candidates = [i for i in row["confusable_token_indices"] if i < n]
            while mask.sum() < target:
                if candidates and rng.random() < .7:
                    start = candidates[rng.integers(len(candidates))]
                else:
                    start = rng.integers(n)
                length = min(target-mask.sum(), rng.choice(self.lengths, p=self.probs))
                mask[start:start+length] = True
        indices = np.flatnonzero(mask)
        if mode == "partial":
            indices = rng.choice(indices, max(1, int(len(indices)*rng.uniform(.2, .8))), replace=False)
        return indices

    def __call__(self, rows, mode=None):
        shape = len(rows), self.max_length or max(len(row["input_ids"]) for row in rows)
        inputs = np.full(shape, 3, dtype=np.int32)
        labels = np.full(shape, -100, dtype=np.int32)
        attention = np.zeros(shape, dtype=np.int32)
        for i, row in enumerate(rows):
            ids = row["input_ids"][:self.max_length]
            inputs[i, :len(ids)] = ids
            attention[i, :len(ids)] = 1
            kind = mode or self.rng.choice(["ocr", "partial", "wide"], p=[.5, .25, .25])
            indices = self.sample(row, kind)
            labels[i, indices] = inputs[i, indices]
            inputs[i, indices] = 5
            if self.noise and self.rng.random() < self.noise:
                candidates = [j for j in row["confusable_token_indices"]
                              if j < len(ids) and ids[j] > 6]
                for j in self.rng.permutation(candidates):
                    if labels[i, j] != -100:
                        continue
                    alternatives = [ids[k] for k in candidates if ids[k] != ids[j]]
                    if alternatives:
                        inputs[i, j] = self.rng.choice(alternatives)
                        break
        return dict(input_ids=inputs, labels=labels, attention_mask=attention)
