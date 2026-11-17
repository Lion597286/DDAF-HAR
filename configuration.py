import json
from pathlib import Path


DATASETS = ('opp', 'realworld', 'realdisp')
SEEDS = (42, 43, 44, 45, 46)


def load_config(dataset, seed, data_root):
    path = Path(__file__).with_name('configs') / f'{dataset}.json'
    cfg = json.loads(path.read_text(encoding='utf-8'))
    cfg.update(dataset=dataset, data_root=str(data_root.resolve()), seed=seed, split_seed=1,
               batch_size=128, fine_epoch=500)
    return cfg
