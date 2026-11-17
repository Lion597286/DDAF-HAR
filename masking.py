import torch

from randomness import restore_rng, state_rng

_graphs = {}


def draw_missing_mask(batch, nodes, low, high, device):
    levels = torch.arange(low, high + 1, device=device)
    counts = levels.repeat((batch + len(levels) - 1) // len(levels))[:batch]
    counts = counts[torch.randperm(batch, device=device)]
    order = torch.stack([torch.randperm(nodes, device=device) for _ in range(batch)])
    mask = torch.zeros(batch, nodes, dtype=torch.bool, device=device)
    mask.scatter_(1, order, torch.arange(nodes, device=device)[None, :] < counts[:, None])
    return mask


class MaskGraph:
    def __init__(self, draw_mask):
        before = state_rng()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    draw_mask()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = draw_mask()
            torch.cuda.synchronize()
        finally:
            restore_rng(before)

    def __call__(self):
        self.graph.replay()
        return self.output.clone()


def missing_mask(batch, nodes, low, high, device):
    key = ('spatial', batch, nodes, low, high, str(device))
    if key not in _graphs:
        _graphs[key] = MaskGraph(lambda: draw_missing_mask(batch, nodes, low, high, device))
    return _graphs[key]()


def spatial_mask_limit(cfg, progress):
    if cfg['dataset'] == 'realdisp':
        return 1 if progress < 0.5 else 2
    if progress < 0.34:
        return 1
    if progress < 0.67:
        return 2
    return cfg['pretrain_spatial_mask_max']


def mask_devices(windows, maximum):
    batch, _, nodes, _ = windows.shape
    mask = missing_mask(batch, nodes, 1, maximum, windows.device)
    return windows.masked_fill(mask[:, None, :, None], 0.0), mask


def draw_temporal_mask(batch, steps, ratio, span_ratio, device):
    length = min(max(1, int(steps * ratio)), steps)
    span = min(max(1, int(length * span_ratio)), length)
    remain = length - span
    starts, permutations = [], []
    for _ in range(batch):
        starts.append(torch.randint(0, steps - span + 1, (1,), device=device))
        if remain:
            permutations.append(torch.randperm(steps - span, device=device))
    starts = torch.stack(starts).reshape(batch, 1)
    times = torch.arange(steps, device=device)[None, :]
    mask = (times >= starts) & (times < starts + span)
    if remain:
        candidates = torch.arange(steps - span, device=device)[None, :].expand(batch, -1)
        candidates = candidates + (candidates >= starts).long() * span
        selected = candidates.gather(1, torch.stack(permutations)[:, :remain])
        mask.scatter_(1, selected, True)
    return mask


def mask_time(sequence, token, ratio, span_ratio):
    batch, steps, _ = sequence.shape
    device = sequence.device
    key = ('temporal', batch, steps, ratio, span_ratio, str(device))
    if key not in _graphs:
        _graphs[key] = MaskGraph(lambda: draw_temporal_mask(batch, steps, ratio, span_ratio, device))
    mask = _graphs[key]()
    return torch.where(mask[:, :, None], token, sequence), mask
