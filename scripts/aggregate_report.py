#!/usr/bin/env python3
"""Aggregate parallel Kaggle outputs (zips/folders or W&B) into CSVs, paired CIs & LaTeX tables.

Usage:
  1. From downloaded results_light_*.zip or unpacked folders:
     python scripts/aggregate_report.py --from-dir ./collected_results --out-dir ./thesis_report
  2. Directly from Weights & Biases:
     python scripts/aggregate_report.py --from-wandb <entity>/<project> --out-dir ./thesis_report
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np


KEY_METRICS = [
    ('psnr', 'PSNR (dB)', True, 2),
    ('ssim', 'SSIM', True, 4),
    ('final_y_ssim', "Y' SSIM", True, 4),
    ('ciede2000', 'CIEDE2000', False, 3),
    ('sam_deg', 'SAM (deg)', False, 3),
    ('chroma_mae', 'Chroma MAE', False, 4),
    ('ergas', 'ERGAS', False, 2),
]


def load_run_bundle(path):
    """Load final_experiment_summary.json, stress_test.json, per_image.csv, metrics.jsonl from dir or zip."""
    path = Path(path)
    tmp = None
    if path.is_file() and path.suffix.lower() == '.zip':
        tmp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(path) as zf:
            zf.extractall(tmp.name)
        root = Path(tmp.name)
    else:
        root = path

    def find_one(name):
        matches = list(root.rglob(name))
        return matches[0] if matches else None

    summary_p = find_one('final_experiment_summary.json')
    if summary_p is None:
        if tmp:
            tmp.cleanup()
        return None

    data = {
        'summary': json.loads(summary_p.read_text()),
        'stress': None,
        'per_image': None,
        'history': [],
    }
    stress_p = find_one('stress_test.json')
    if stress_p:
        data['stress'] = json.loads(stress_p.read_text())
    per_img_p = find_one('per_image.csv')
    if per_img_p:
        with open(per_img_p) as f:
            data['per_image'] = {r['id']: {k: float(v) for k, v in r.items() if k != 'id'}
                                 for r in csv.DictReader(f)}
    hist_p = find_one('metrics.jsonl')
    if hist_p:
        data['history'] = [json.loads(line) for line in hist_p.read_text().splitlines() if line.strip()]
    if tmp:
        tmp.cleanup()
    return data


def collect_from_dir(root_dir):
    root = Path(root_dir)
    runs = []
    # Check zip files first
    for z in sorted(root.rglob('results_light_*.zip')):
        item = load_run_bundle(z)
        if item:
            runs.append(item)
    # Also check unpacked folders with final_experiment_summary.json
    seen_tags = {r['summary']['run_tag'] for r in runs if 'run_tag' in r['summary']}
    for s in sorted(root.rglob('final_experiment_summary.json')):
        item = load_run_bundle(s.parent)
        if item and item['summary'].get('run_tag') not in seen_tags:
            runs.append(item)
            seen_tags.add(item['summary'].get('run_tag'))
    return runs


def collect_from_wandb(entity_project, cache_dir):
    import wandb
    api = wandb.Api()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    runs = []
    for run in api.runs(entity_project):
        for art in run.logged_artifacts():
            if art.type == 'evaluation':
                dest = cache / run.name
                art.download(root=str(dest))
                item = load_run_bundle(dest)
                if item:
                    runs.append(item)
    return runs


def paired_bootstrap_ci(per_a, per_b, metric, n_boot=5000, seed=42):
    """Compute paired bootstrap 95% CI of mean(B - A) across shared image IDs."""
    ids = sorted(set(per_a) & set(per_b))
    if not ids:
        return None
    diffs = np.array([per_b[i][metric] - per_a[i][metric] for i in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'n': len(ids), 'mean_diff': float(diffs.mean()), 'ci95_lo': float(lo), 'ci95_hi': float(hi)}


def write_main_table(runs, out_dir):
    # Group by (experiment, checkpoint_epoch) to aggregate multi-seed runs cleanly
    groups = {}
    for r in runs:
        s = r['summary']
        key = (s['experiment'], s['checkpoint_epoch'])
        groups.setdefault(key, []).append(r)

    rows = []
    for (exp, ep), items in sorted(groups.items()):
        s0 = items[0]['summary']
        row = {
            'experiment': exp,
            'arch': s0.get('arch', ''),
            'epochs': ep,
            'seeds': len(items),
            'params_M': round((s0.get('active_parameters') or 0) / 1e6, 3),
        }
        for mkey, _, _, dec in KEY_METRICS:
            vals = [it['summary']['test_metrics'][mkey] for it in items if mkey in it['summary']['test_metrics']]
            if vals:
                row[f'{mkey}_mean'] = round(float(np.mean(vals)), dec)
                row[f'{mkey}_sd'] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, dec)
        maas = [it['summary']['negative_alteration']['mean_absolute_alteration_maa']
                for it in items if it['summary'].get('negative_alteration')]
        if maas:
            row['clean_maa_mean'] = round(float(np.mean(maas)), 5)
            row['clean_maa_sd'] = round(float(np.std(maas, ddof=1)) if len(maas) > 1 else 0.0, 5)
        rows.append(row)

    out_csv = out_dir / 'summary_comparison.csv'
    if rows:
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Also write LaTeX booktabs table
    tex_lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Capacity-Matched Comparison on MRSHaze Test Set (2,000 images).}',
        r'\begin{tabular}{lrrrrrrrr}',
        r'\toprule',
        r'Experiment & Ep & Seeds & Params (M) & PSNR $\uparrow$ & Y\textquotesingle{} SSIM $\uparrow$ & $\Delta E_{00}$ $\downarrow$ & Chroma MAE $\downarrow$ & Clean MAA $\downarrow$ \\',
        r'\midrule',
    ]
    for r in rows:
        def fmt(base, dec):
            m = r.get(f'{base}_mean')
            sd = r.get(f'{base}_sd', 0.0)
            if m is None:
                return '--'
            return f'{m:.{dec}f}' + (f' $\\pm$ {sd:.{dec}f}' if r['seeds'] > 1 else '')
        exp_tex = r['experiment'].replace('_', r'\_')
        tex_lines.append(
            f"{exp_tex} & {r['epochs']} & {r['seeds']} & {r['params_M']:.2f} & "
            f"{fmt('psnr', 2)} & {fmt('final_y_ssim', 4)} & {fmt('ciede2000', 3)} & "
            f"{fmt('chroma_mae', 4)} & {fmt('clean_maa', 5)} \\\\"
        )
    tex_lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    (out_dir / 'table_main.tex').write_text('\n'.join(tex_lines) + '\n')
    return rows


def write_stress_table(runs, out_dir):
    rows = []
    for r in runs:
        st = r.get('stress')
        if not st:
            continue
        s = r['summary']
        for cname, deltas in st.get('deltas_vs_clean_sar', {}).items():
            cond = st['conditions'][cname]
            rows.append({
                'experiment': s['experiment'],
                'seed': s['seed'],
                'epochs': s['checkpoint_epoch'],
                'condition': cname,
                'psnr': round(cond['psnr'], 3),
                'delta_psnr': round(deltas['delta_psnr'], 3),
                'ciede2000': round(cond['ciede2000'], 3),
                'delta_ciede2000': round(deltas['delta_ciede2000'], 3),
                'final_y_ssim': round(cond['final_y_ssim'], 4),
                'delta_final_y_ssim': round(deltas['delta_final_y_ssim'], 4),
            })
    if rows:
        with open(out_dir / 'stress_test_comparison.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-dir', help='Directory containing results_light_*.zip or unpacked result folders')
    parser.add_argument('--from-wandb', help='W&B entity/project string to pull logged evaluation artifacts')
    parser.add_argument('--out-dir', default='./aggregated_report')
    parser.add_argument('--compare-a', help='Experiment tag A for paired bootstrap 95% CI (e.g., e1_sar_rgb_s42)')
    parser.add_argument('--compare-b', help='Experiment tag B for paired bootstrap 95% CI (e.g., e_final_s42)')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    if args.from_dir:
        runs.extend(collect_from_dir(args.from_dir))
    if args.from_wandb:
        runs.extend(collect_from_wandb(args.from_wandb, out_dir / 'wandb_cache'))
    if not runs:
        raise SystemExit('No experiment runs found.')

    rows = write_main_table(runs, out_dir)
    write_stress_table(runs, out_dir)
    print(f'Aggregated {len(runs)} runs into {out_dir}/summary_comparison.csv, table_main.tex, stress_test_comparison.csv')

    if args.compare_a and args.compare_b:
        lookup = {r['summary']['run_tag']: r for r in runs}
        if args.compare_a in lookup and args.compare_b in lookup:
            pa, pb = lookup[args.compare_a]['per_image'], lookup[args.compare_b]['per_image']
            if pa and pb:
                ci_report = {
                    m: paired_bootstrap_ci(pa, pb, m)
                    for m in ('psnr', 'final_y_ssim', 'ciede2000', 'chroma_mae', 'sam_deg')
                }
                (out_dir / f'paired_ci_{args.compare_b}_vs_{args.compare_a}.json').write_text(
                    json.dumps(ci_report, indent=2) + '\n')
                print('Paired Bootstrap 95% CI (B - A):', json.dumps(ci_report, indent=2))


if __name__ == '__main__':
    main()
