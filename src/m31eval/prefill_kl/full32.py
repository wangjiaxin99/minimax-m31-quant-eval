"""Full32: share of prompts whose greedy continuation equals the reference model's for the first N tokens.

Inputs are ``gen`` outputs made with greedy sampling (one answer per prompt), e.g.
``gen --answers 1 --max-tokens 128 --sampling '{"temperature": 0, "presence_penalty": 0}'``. Greedy output is
reproducible only when the batch schedule does not depend on timing: run ``gen`` with the engine in the calling
process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``, all prompts in one call) or with ``--batch-size 1``. Give each model
two or more runs to check that.

For each model and N:
  match@N   both continuations reach N tokens and agree on the first N; if either ends (EOS) before N, they match
            only if they are identical
Also: run-to-run repeatability, mean leading-match length, a prompt bootstrap stratified by domain (95% intervals,
which model pairs it separates) and, with per-question accuracy, the pairwise agreement with accuracy (the QDA
paper's rule: pairs whose accuracies differ by less than 0.05 points are dropped). NumPy only.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from m31eval.prefill_kl.analyze import _named, load_accuracy, pairwise_agreement

LENS = (8, 16, 32, 64, 128)


def load(path) -> dict[str, tuple[str, list[int]]]:
    """id -> (domain, answer token ids) of a greedy ``gen`` output (draw 0 only)."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get('draw', 0) == 0:
                out[r['id']] = (r['domain'], r['answer_token_ids'])
    return out


def match_at(a: list[int], b: list[int], n: int) -> bool:
    if len(a) >= n and len(b) >= n:
        return a[:n] == b[:n]
    return a == b


def leading(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def domain_weights(ids: list[str], dom: dict[str, str], boot: int, rng) -> np.ndarray:
    """(boot, prompts) bootstrap weights, prompts drawn with replacement within each domain."""
    W = np.zeros((boot, len(ids)))
    for d in sorted(set(dom.values())):
        idx = np.array([k for k, i in enumerate(ids) if dom[i] == d])
        draws = rng.integers(0, len(idx), (boot, len(idx)))
        for b in range(boot):
            W[b, idx] += np.bincount(draws[b], minlength=len(idx))
    return W


def full32(reference: list[Path], runs: dict[str, list[Path]], lens=LENS, boot: int = 4000,
           accuracy: dict[str, Path] | None = None, min_gap: float = 0.05) -> dict:
    ref_runs = [load(p) for p in reference]
    ref = ref_runs[0]
    ids = sorted(ref)
    dom = {i: ref[i][0] for i in ids}
    W = domain_weights(ids, dom, boot, np.random.default_rng(0))
    res = {'prompts': len(ids), 'lens': list(lens), 'boot': boot, 'models': list(runs), 'reference': {
        'runs': len(ref_runs), 'repeat_identical': min((sum(ref[i][1] == r[i][1] for i in ids)
                                                        for r in ref_runs[1:]), default=None)}}
    mats, rows = {}, {}
    for m, paths in runs.items():
        rr = [load(p) for p in paths]
        missing = [i for i in ids if i not in rr[0]]
        if missing:
            raise SystemExit(f'{m}: {len(missing)} reference prompts missing, e.g. {missing[0]}')
        mat = np.array([[match_at(ref[i][1], rr[0][i][1], n) for n in lens] for i in ids], dtype=float)
        mats[m] = mat
        b = (W @ mat) / W.sum(1, keepdims=True)
        rows[m] = {'runs': len(rr),
                   'repeat_identical': min((sum(rr[0][i][1] == r[i][1] for i in ids) for r in rr[1:]), default=None),
                   'match': {n: float(100 * mat[:, j].mean()) for j, n in enumerate(lens)},
                   'ci': {n: [float(100 * np.percentile(b[:, j], q)) for q in (2.5, 97.5)] for j, n in enumerate(lens)},
                   'mean_leading_match': float(np.mean([leading(ref[i][1], rr[0][i][1]) for i in ids]))}
    res['by_model'] = rows
    res['pairs'] = {}
    for j, n in enumerate(lens):
        ps = {}
        for a, b in itertools.combinations(runs, 2):
            d = (W @ (mats[a][:, j] - mats[b][:, j])) / W.sum(1)
            lo, hi = np.percentile(d, [2.5, 97.5])
            ps[f'{a}|{b}'] = {'diff_pts': float(100 * (mats[a][:, j].mean() - mats[b][:, j].mean())),
                              'ci_pts': [float(100 * lo), float(100 * hi)], 'sig': bool(lo > 0 or hi < 0)}
        res['pairs'][n] = {'separated': int(sum(v['sig'] for v in ps.values())), 'pairs': len(ps), 'detail': ps}
    if accuracy:
        acc = {m: 100 * float(np.mean([np.mean(v) for v in load_accuracy(p).values()])) for m, p in accuracy.items()}
        common = [m for m in runs if m in acc]
        res['accuracy'] = {m: acc[m] for m in common}
        res['agreement'] = {n: pairwise_agreement({m: rows[m]['match'][n] for m in common}, acc, min_gap)
                            for n in lens}
    return res


def report(res: dict) -> str:
    lens, names = res['lens'], res['models']
    out = [f"# Full32 (greedy prefix match with the reference)\n\n{res['prompts']} prompts; bootstrap {res['boot']} "
           f"over prompts, stratified by domain. Reference runs: {res['reference']['runs']}"
           + (f", identical in {res['reference']['repeat_identical']}/{res['prompts']} prompts"
              if res['reference']['repeat_identical'] is not None else '') + '.\n',
           '| Model | ' + ' | '.join(f'N={n}' for n in lens) + ' | 95% interval (N=32) | mean leading match | repeats |',
           '|---' * (len(lens) + 4) + '|']
    for m in names:
        r = res['by_model'][m]
        ci32 = r['ci'].get(32) or r['ci'][lens[len(lens) // 2]]
        rep = f"{r['repeat_identical']}/{res['prompts']} ({r['runs']} runs)" if r['repeat_identical'] is not None else '-'
        out.append(f'| {m} | ' + ' | '.join(f"{r['match'][n]:.1f}%" for n in lens)
                   + f" | [{ci32[0]:.1f}, {ci32[1]:.1f}] | {r['mean_leading_match']:.1f} | {rep} |")
    out += ['', '| | ' + ' | '.join(f'N={n}' for n in lens) + ' |', '|---' * (len(lens) + 1) + '|',
            '| pairs separated | ' + ' | '.join(f"{res['pairs'][n]['separated']}/{res['pairs'][n]['pairs']}"
                                                for n in lens) + ' |']
    if 'agreement' in res:
        out.append('| pairwise agreement with accuracy | '
                   + ' | '.join(f"{res['agreement'][n]['agree']}/{res['agreement'][n]['pairs']}" for n in lens) + ' |')
    return '\n'.join(out) + '\n'


def _runs(items) -> dict[str, list[Path]]:
    return {m: [Path(x) for x in str(p).split(',')] for m, p in _named(items).items()}


def cmd_full32(args) -> None:
    res = full32([Path(x) for x in args.reference.split(',')], _runs(args.run),
                 lens=[int(x) for x in args.lens.split(',')], boot=args.boot, accuracy=_named(args.accuracy),
                 min_gap=args.min_acc_gap)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + '.json').write_text(json.dumps(res, indent=1, default=float))
    Path(str(out) + '.md').write_text(report(res))
    print(report(res))
