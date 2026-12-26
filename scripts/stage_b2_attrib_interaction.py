import json
from pathlib import Path
import numpy as np

W = Path(__file__).resolve().parent.parent / 'stage_b2_results'
y = np.load(W / 'attrib/b2c_attn3_test_probs.npz')['y']
arr = {}
for key, name in [('a2','b2_full_allbranch_hardneg_kl'), ('a3','b2c_attn3'), ('m2','b2c_mlp2'), ('m3','b2_full_allbranch_hardneg_kl_mlp')]:
    f = W / ('attrib' if name in ('b2c_attn3','b2c_mlp2') else '') / f'{name}_test_probs.npz'
    arr[key] = np.load(f)['probs'].argmax(1) == y
rng = np.random.default_rng(42); n = len(y); vals = np.empty(2000)
for i in range(2000):
    idx = rng.integers(0, n, n)
    vals[i] = (arr['m3'][idx].mean() - arr['a3'][idx].mean()) - (arr['m2'][idx].mean() - arr['a2'][idx].mean())
ci = np.percentile(vals, [2.5, 97.5]).tolist()
out = {
    'interaction_pp': float(vals.mean()*100),
    'interaction_ci95_pp': [float(ci[0]*100), float(ci[1]*100)],
    'main_effect_mlp_avg_pp': float(((arr['m2'].mean()-arr['a2'].mean()) + (arr['m3'].mean()-arr['a3'].mean()))/2*100),
    'main_effect_epoch_avg_pp': float(((arr['a3'].mean()-arr['a2'].mean()) + (arr['m3'].mean()-arr['m2'].mean()))/2*100),
}
# verify same training IDs for all four cells
ids = {}
for key, fn in [('a2','train_b2_full_allbranch_hardneg_kl.json'), ('a3','attrib/train_b2c_attn3.json'), ('m2','attrib/train_b2c_mlp2.json'), ('m3','train_b2_full_allbranch_hardneg_kl_mlp.json')]:
    d = json.loads((W/fn).read_text())
    ids[key] = set(d['info']['train_sample_ids'])
out['all_four_train_ids_identical'] = (len(set(map(frozenset, ids.values()))) == 1)
out['n_train_ids'] = len(ids['a3'])
(W/'attrib/attribution_interaction.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
