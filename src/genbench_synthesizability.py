"""Frozen PU-CGCNN supplementary inference on actual qualified N1 endpoints.

No generator/physics reruns; no mutation of Y or historical clocks. Native
network, Gaussian expansion and collator are imported from the pinned release.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

NAMES = dict(cdvae='CDVAE', diffcsp='DiffCSP', mattergen='MatterGen', flowmm='FlowMM',
             crystalflow='CrystalFlow', omatg='OMatG', crystaldit='CrystalDiT',
             crystalite='Crystalite', crystalformer='CrystalFormer', symmbfn='SymmBFN',
             crystallm='CrystaLLM', symmcd='SymmCD')


def pin(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return dict(path=str(path), sha256=h.hexdigest())


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def native(root):
    modules = []
    for filename in ['data_PU_learning.py', 'model_PU_learning.py']:
        spec = importlib.util.spec_from_file_location('cgb_native_' + filename[:-3],
                   Path(root) / 'cgcnn' / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def checkpoint(path):
    # Old public checkpoints include a NumPy scalar. Permit only its numeric types.
    scalar = __import__('importlib').import_module('numpy.core.multiarray').scalar
    with torch.serialization.safe_globals([(scalar, 'numpy.core.multiarray.scalar'),
            np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]):
        return torch.load(path, map_location='cpu', weights_only=True)


def graph(structure, atom_init, data_module):
    """Same 8-A/12-neighbour construction as native CIFData, without CIF rounding."""
    if not structure.is_ordered or len(structure) < 1:
        raise ValueError('unordered or empty input')
    ari = data_module.AtomCustomJSONInitializer(str(atom_init))
    atom = np.vstack([ari.get_atom_fea(s.specie.number) for s in structure])
    near = [sorted(n, key=lambda x: x[1])
            for n in structure.get_all_neighbors(8.0, include_index=True)]
    indices, distances, padded = [], [], 0
    for n in near:
        chosen = n[:12]
        missing = 12 - len(chosen)
        padded += missing
        indices.append([x[2] for x in chosen] + [0] * missing)
        distances.append([x[1] for x in chosen] + [9.0] * missing)
    distance = data_module.GaussianDistance(dmin=0, dmax=8.0, step=0.2)
    return (atom.astype(np.float32), distance.expand(np.array(distances)).astype(np.float32),
            np.array(indices, dtype=np.int64), padded)


def save_graphs(path, graphs):
    counts = np.array([len(g[0]) for g in graphs], dtype=np.int64)
    np.savez_compressed(path, atom=np.concatenate([g[0] for g in graphs]),
        neighbor=np.concatenate([g[1] for g in graphs]),
        indices=np.concatenate([g[2] for g in graphs]),
        ptr=np.concatenate([[0], np.cumsum(counts)]),
        padded=np.array([g[3] for g in graphs], dtype=np.int64))


def load_graphs(path):
    with np.load(path, allow_pickle=False) as f:
        atom = torch.from_numpy(f['atom'])
        neighbor = torch.from_numpy(f['neighbor'])
        indices = torch.from_numpy(f['indices'])
        ptr = f['ptr']
    return [((atom[a:b], neighbor[a:b], indices[a:b]), torch.tensor([0.]), str(i))
            for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:]))]


def configure():
    torch.set_num_threads(2)
    torch.manual_seed(20261206)
    np.random.seed(20261206)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def predict(root, weights, graphs, output, device='cpu', batch_size=128, bags=100):
    configure()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dm, mm = native(root)
    start = time.perf_counter()
    # Build batches once. Keep native pooling and forward arithmetic unchanged.
    batches = [dm.collate_pool(graphs[j:j + batch_size])[0]
               for j in range(0, len(graphs), batch_size)]
    scores = np.empty((len(graphs), bags), dtype=np.float32)
    weight_pins = []
    for b in range(1, bags + 1):
        p = Path(weights) / f'checkpoint_bag_{b}.pth.tar'
        weight_pins.append(pin(p))
        cp = checkpoint(p)
        a = cp['args']
        model = mm.CrystalGraphConvNet(graphs[0][0][0].shape[-1], graphs[0][0][1].shape[-1],
            atom_fea_len=a['atom_fea_len'], n_conv=a['n_conv'], h_fea_len=a['h_fea_len'],
            n_h=a['n_h'], classification=True).to(device)
        model.load_state_dict(cp['state_dict'], strict=True)
        model.eval()
        offset = 0
        with torch.inference_mode():
            for x in batches:
                y = model(x[0].to(device), x[1].to(device), x[2].to(device),
                          [v.to(device) for v in x[3]])
                probability = y.exp()[:, 1].cpu().numpy()
                if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
                    raise ValueError('invalid score')
                scores[offset:offset + len(probability), b - 1] = probability
                offset += len(probability)
        assert offset == len(graphs)
        dump(output / 'PROGRESS.json', dict(completed_bags=b, bags=bags, n=len(graphs),
             elapsed_seconds=time.perf_counter() - start, updated_unix=time.time()))
        if b % 10 == 0 or b == bags:
            print(f'{b}/{bags} bags; n={len(graphs)}; elapsed={time.perf_counter()-start:.2f}s', flush=True)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    np.save(output / 'bag_scores.npy', scores, allow_pickle=False)
    receipt = dict(status='PASS', n=len(graphs), bags=bags, device=device, batch_size=batch_size,
        elapsed_seconds=time.perf_counter()-start, weights=weight_pins,
        native_sources=[pin(Path(root)/'cgcnn'/f) for f in ['data_PU_learning.py','model_PU_learning.py']],
        software=dict(torch=torch.__version__, numpy=np.__version__),
        score_file=pin(output/'bag_scores.npy'), script=pin(__file__),
        aggregation='arithmetic mean of 100 positive-class probabilities in float64',
        screening_only=True, formal_benchmark_E_changed=False)
    dump(output/'COMPLETE.json', receipt)
    return scores


def aggregate_scores(scores, thresholds=(0.4, 0.5, 0.6)):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != 100:
        raise ValueError('100 complete bags required')
    complete = np.isfinite(scores).all(axis=1)
    if ((scores[np.isfinite(scores)] < 0) | (scores[np.isfinite(scores)] > 1)).any():
        raise ValueError('out-of-range probabilities')
    means = np.full(len(scores), np.nan)
    means[complete] = scores[complete].mean(axis=1)
    summary = []
    for t in thresholds:
        passed = int(np.sum(means > t))
        n = len(scores)
        missing = int((~complete).sum())
        summary.append(dict(threshold=t, N=n, N_scored=int(complete.sum()), N_NA=missing,
            N_syn=passed, R_syn=passed/n if n and not missing else None,
            R_lower_bound=passed/n if n else None,
            R_upper_bound=(passed+missing)/n if n else None,
            Y_syn=passed/10240 if not missing else None))
    return means, summary


def worker(args):
    graph_pin = pin(args.graphs)
    input_manifest = json.loads(Path(args.manifest).read_text())
    expected = input_manifest['shards'][args.shard]['graph']
    if graph_pin['sha256'] != expected['sha256']:
        raise ValueError('graph transfer hash mismatch')
    graphs = load_graphs(args.graphs)
    if len(graphs) != input_manifest['shards'][args.shard]['N']:
        raise ValueError('graph cardinality changed')
    admitted = json.loads(Path(args.admission).read_text())
    if admitted['status'] != 'PASS' or admitted['selected_weights'] != Path(args.weights).name:
        raise ValueError('checkpoint admission missing')
    for row in admitted['weight_pins']:
        if pin(Path(args.weights)/Path(row['path']).name)['sha256'] != row['sha256']:
            raise ValueError('checkpoint transfer hash mismatch')
    predict(args.native, args.weights, graphs, args.output, args.device, args.batch_size)
    dump(Path(args.output)/'INPUT_PINS.json', dict(graph=graph_pin, manifest=pin(args.manifest),
         admission=pin(args.admission), shard=args.shard))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--native', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--graphs', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--admission', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--shard', type=int, required=True)
    worker(p.parse_args())


if __name__ == '__main__':
    main()
