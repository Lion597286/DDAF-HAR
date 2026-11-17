import torch


def padded_forward(forward, inputs, batch_size):
    length = len(inputs)
    if length < batch_size:
        padding = inputs.new_zeros((batch_size - length, *inputs.shape[1:]))
        inputs = torch.cat([inputs, padding])
    return forward(inputs)[:length]


@torch.no_grad()
def cache_features(model, cfg, data, device):
    nodes, batch = cfg['dataset_cfg']['node_num'], cfg['batch_size']
    raw = data[0][0].to(device)
    bits = 2 ** torch.arange(nodes, device=device)
    bank = torch.empty(1 << nodes, len(raw), model.head.in_features, device=device)
    for subset in range(1, 1 << nodes):
        keep = ((subset & bits) != 0).to(raw.dtype).reshape(1, 1, nodes, 1)
        for first in range(0, len(raw), batch):
            x = raw[first:first + batch]
            masked = (x.unflatten(-1, (nodes, -1)) * keep).flatten(-2)
            bank[subset, first:first + len(x)] = padded_forward(model.encode, masked, batch)
    valid = torch.cat([padded_forward(model.encode, x.to(device), batch) for x in data[1][0].split(batch)])
    return bank, valid
