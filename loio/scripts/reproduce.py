"""Reproduce source-pooled centered T4 models and fixed calibrations."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, subprocess, sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
SCRIPT_DIR = Path(__file__).resolve().parent
LOIO = SCRIPT_DIR.parent
REPO = LOIO.parent
NAMES = ('fusion2', 'fusion3', 'lumos1', 'qe_hf3', 'qe_hf4', 'qe_plus')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def context_key(sources):
    return '__'.join((x for x in NAMES if x in sources))

def specs(phase, context):
    rows = []
    if phase in ('inner', 'both'):
        for sources in itertools.combinations(NAMES, 4):
            key = context_key(sources)
            if context in (None, 'all', key):
                rows.append(('inner', key, list(sources), [x for x in NAMES if x not in sources]))
    if phase in ('outer', 'both'):
        for target in NAMES:
            if context in (None, 'all', target):
                rows.append(('outer', target, [x for x in NAMES if x != target], [target]))
    if not rows:
        raise ValueError('No context matched --phase/--context')
    return rows

def read_inputs(raw_dir, instruments):
    result = {}
    for name in instruments:
        frame = pd.read_csv(raw_dir / f'{name}_peptide_auc.csv', index_col=0, float_precision='round_trip')
        frame.index = frame.index.astype(str)
        frame.columns = [str(x).replace('_1_AUC', '') for x in frame.columns]
        array = frame.to_numpy(np.float64)
        good = pd.read_csv(raw_dir / f'{name}_good_samples.csv').iloc[:, 0].astype(str).str.replace('_iFOT', '', regex=False)
        if not frame.index.is_unique or not frame.columns.is_unique or frame.shape[1] != 120 or np.isinf(array).any() or (np.nanmin(array) < 0) or (not good.is_unique) or (not set(good).issubset(frame.columns)):
            raise ValueError(f'Invalid raw input: {name}')
        values = array[:, frame.columns.isin(good)]
        result[name] = {'frame': frame, 'good': good.tolist(), 'observed': pd.Series(np.sum(~np.isnan(values), axis=1), index=frame.index), 'positive': pd.Series(np.any(values > 0, axis=1), index=frame.index)}
    return result

def artifact_dir(work, phase, key):
    return work / 'artifacts' / phase / key

def prepare(args):
    raw_dir = args.raw_dir.resolve()
    work = args.work_dir.resolve()
    for phase, key, sources, queries in specs(args.phase, args.context):
        data = read_inputs(raw_dir, sources)
        output = artifact_dir(work, phase, key)
        record_path = output / 'context.json'
        if record_path.exists():
            raise RuntimeError(f'Context already exists; use a new work directory: {output}')
        if output.exists():
            raise RuntimeError(f'Partial context exists: {output}')
        pooled = work / 'pooled_inputs' / phase / key
        pooled.mkdir(parents=True)
        good = [sid for name in sources for sid in data[name]['good']]
        observed = pd.concat([data[name]['observed'] for name in sources], axis=1).fillna(0).sum(axis=1)
        positive = pd.concat([data[name]['positive'] for name in sources], axis=1).fillna(False).astype(bool).any(axis=1)
        possible = sorted(observed.index[(observed / len(good) > 0.9) & positive.reindex(observed.index)])
        assert possible
        combined = pd.concat([data[name]['frame'].reindex(possible) for name in sources], axis=1)
        assert combined.shape == (len(possible), 120 * len(sources))
        combined.to_csv(pooled / 'source_peptide_auc.csv', na_rep='NA')
        pd.DataFrame({'sample_id': good}).to_csv(pooled / 'source_good_samples.csv', index=False)
        rscript = shutil.which(args.rscript)
        if rscript is None:
            raise FileNotFoundError(f'Rscript not found: {args.rscript}')
        command = [rscript, str(SCRIPT_DIR / 'prepare_centered.R'), '--input-dir', str(pooled), '--output-dir', str(output), '--n-source', str(120 * len(sources))]
        for query in queries:
            command += ['--query-input', str(raw_dir / f'{query}_peptide_auc.csv')]
        completed = subprocess.run(command, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(completed.stdout)
        record = {'phase': phase, 'key': key, 'sources': sources, 'queries': queries, 'n_source': 120 * len(sources), 'n_good': len(good), 'candidate_peptides': len(possible), 'reference_sha256': sha(output / 'reference.rds'), 'source_features_sha256': sha(output / 'source/missingness_features.csv'), 'source_labels_sha256': sha(output / 'source/sample_labels.csv'), 'query_sha256': {name: sha(output / 'queries' / f'{name}.csv') for name in queries}}
        dump(record_path, record)
        print('PREPARED', phase, key)

def load_local_model():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import model
    return model

def train(args):
    work = args.work_dir.resolve()
    api = load_local_model()
    for phase, key, sources, queries in specs(args.phase, args.context):
        context = artifact_dir(work, phase, key)
        record = json.loads((context / 'context.json').read_text())
        if (record.get('phase'), record.get('key'), record.get('sources'), record.get('queries')) != (phase, key, sources, queries):
            raise RuntimeError(f'Context identity mismatch: {context}')
        expected_context_hashes = {
            context / 'reference.rds': record['reference_sha256'],
            context / 'source/missingness_features.csv': record['source_features_sha256'],
            context / 'source/sample_labels.csv': record['source_labels_sha256'],
            **{context / 'queries' / f'{name}.csv': digest for name, digest in record['query_sha256'].items()},
        }
        if any(sha(path) != digest for path, digest in expected_context_hashes.items()):
            raise RuntimeError(f'Context artifact mismatch: {context}')
        if phase == 'inner' and args.seed not in (None, 100):
            raise ValueError('Inner reproduction uses only seed 100')
        seeds = (100,) if phase == 'inner' else ((args.seed,) if args.seed is not None else (42, 100, 2026))
        source = pd.read_csv(context / 'source/missingness_features.csv', index_col=0)
        labels = pd.read_csv(context / 'source/sample_labels.csv').set_index('sample_id').loc[source.index, 'quality_label']
        y = labels.map({'good': 0, 'bad': 1}).to_numpy(np.int64)
        for seed in seeds:
            run = context / f'seed{seed}'
            completion = run / 'completion.json'
            if completion.exists():
                done = json.loads(completion.read_text())
                if (done['phase'], done['context'], int(done['seed'])) != (phase, key, seed):
                    raise RuntimeError(f'Completion identity mismatch: {completion}')
                if done['sources'] != sources or done['queries'] != queries or done['reference_sha256'] != record['reference_sha256']:
                    raise RuntimeError(f'Completion dependency mismatch: {completion}')
                if sha(run / 'model.pt') != done['model_sha256'] or sha(run / 'source_scores.csv') != done['source_scores_sha256'] or any((sha(run / name) != digest for name, digest in done['prediction_sha256'].items())):
                    raise RuntimeError(f'Completion artifact mismatch: {completion}')
                print('TRAINED', phase, key, seed, '(verified existing)')
                continue
            if run.exists():
                raise RuntimeError(f'Partial run exists: {run}')
            run.mkdir()
            vae, mlp, metadata = api.train_model(source.to_numpy(np.float32), y, seed, args.device)
            artifact = {'candidate': 'centered', 'normalization': 'per_run_log2_median_centered', 'input_channel': 'both', 'feature_columns': source.columns.tolist(), 'sources': sources, 'context_key': key, 'phase': phase, 'panel_reference_sha256': sha(context / 'reference.rds')}
            api.save_checkpoint(run / 'model.pt', vae, mlp, metadata, artifact)
            source_logits = api.predict_logits(vae, mlp, source.to_numpy(np.float32), args.device)
            pd.DataFrame({'sample_id': source.index, 'y_source': y, 'logit': source_logits.astype(np.float64)}).to_csv(run / 'source_scores.csv', index=False)
            prediction_hashes = {}
            for query in queries:
                query_frame = pd.read_csv(context / 'queries' / f'{query}.csv', index_col=0)
                logits = api.predict_logits(vae, mlp, query_frame.to_numpy(np.float32), args.device)
                path = run / f'{query}_predictions.csv'
                pd.DataFrame({'query': query, 'sample_id': query_frame.index, 'logit': logits}).to_csv(path, index=False)
                prediction_hashes[path.name] = sha(path)
            dump(completion, {'phase': phase, 'context': key, 'seed': seed, 'sources': sources, 'queries': queries, 'model_sha256': sha(run / 'model.pt'), 'reference_sha256': sha(context / 'reference.rds'), 'source_scores_sha256': sha(run / 'source_scores.csv'), 'prediction_sha256': prediction_hashes, 'target_labels_used': False})
            print('TRAINED', phase, key, seed)

def label_for(raw_dir, instrument, ids):
    good = set(pd.read_csv(raw_dir / f'{instrument}_good_samples.csv').iloc[:, 0].astype(str).str.replace('_iFOT', '', regex=False))
    return np.asarray([0 if x in good else 1 for x in ids], np.int64)

def calibrate(args):
    from thresholds import fit_fixed
    work = args.work_dir.resolve()
    raw = args.raw_dir.resolve()
    caldir = work / 'calibration'
    caldir.mkdir(parents=True, exist_ok=True)
    for target in NAMES:
        sources = [x for x in NAMES if x != target]
        groups = []
        for query in sources:
            trained = [x for x in sources if x != query]
            key = context_key(trained)
            context = artifact_dir(work, 'inner', key)
            record = json.loads((context / 'context.json').read_text())
            if record['phase'] != 'inner' or record['key'] != key or record['sources'] != trained or target in trained or query in trained or set(record['queries']) != {target, query}:
                raise RuntimeError(f'Inner calibration context mismatch: {key}')
            run = context / 'seed100'
            done = json.loads((run / 'completion.json').read_text())
            if done['sources'] != trained or done['queries'] != record['queries'] or done['reference_sha256'] != record['reference_sha256'] or sha(run / 'model.pt') != done['model_sha256'] or sha(run / 'source_scores.csv') != done['source_scores_sha256'] or sha(run / f'{query}_predictions.csv') != done['prediction_sha256'][f'{query}_predictions.csv']:
                raise RuntimeError(f'Inner calibration completion mismatch: {key}')
            pred = pd.read_csv(run / f'{query}_predictions.csv', float_precision='round_trip')
            source = pd.read_csv(run / 'source_scores.csv', float_precision='round_trip')
            native_source = source.logit.to_numpy(np.float32).astype(np.float64)
            source_y = source.y_source.to_numpy(np.int64)
            g = np.median(native_source[source_y == 0])
            b = np.median(native_source[source_y == 1])
            gap = b - g
            if not np.isfinite(gap) or gap <= 0:
                raise ValueError(f'Nonpositive source gap: {key}')
            groups.append({'instrument': query, 'scores': (pred.logit.to_numpy(np.float32).astype(np.float64) - g) / gap, 'y': label_for(raw, query, pred.sample_id)})
        fitted = fit_fixed(groups)
        for seed in (42, 100, 2026):
            context = artifact_dir(work, 'outer', target)
            record = json.loads((context / 'context.json').read_text())
            if record['phase'] != 'outer' or record['key'] != target or record['sources'] != sources or record['queries'] != [target] or target in record['sources']:
                raise RuntimeError(f'Outer calibration context mismatch: {target}')
            run = context / f'seed{seed}'
            done = json.loads((run / 'completion.json').read_text())
            if done['sources'] != sources or done['queries'] != [target] or done['reference_sha256'] != record['reference_sha256'] or sha(run / 'model.pt') != done['model_sha256'] or sha(run / 'source_scores.csv') != done['source_scores_sha256']:
                raise RuntimeError(f'Outer calibration completion mismatch: {target}/seed{seed}')
            source = pd.read_csv(run / 'source_scores.csv', float_precision='round_trip')
            native_source = source.logit.to_numpy(np.float32).astype(np.float64)
            source_y = source.y_source.to_numpy(np.int64)
            g = np.median(native_source[source_y == 0])
            b = np.median(native_source[source_y == 1])
            gap = b - g
            if not np.isfinite(gap) or gap <= 0:
                raise ValueError(f'Nonpositive outer source gap: {target}/seed{seed}')
            calibration_path = caldir / f'{target}_seed{seed}.json'
            if calibration_path.exists():
                raise FileExistsError(f'Refusing to overwrite calibration: {calibration_path}')
            calibration = {'format': 'loio_fixed_threshold_v1', 'target': target, 'seed': seed, 'source_instruments': sources, 'model_sha256': sha(run / 'model.pt'), 'reference_sha256': sha(artifact_dir(work, 'outer', target) / 'reference.rds'), 'source_scale': {'good_median': float(g), 'bad_minus_good_gap': float(gap)}, 'source_threshold': {'rule': 'fixed', 'c': float(fitted['c'])}, 'target_labels_used': False, 'target_distribution_used': False}
            dump(calibration_path, calibration)
        print('CALIBRATED', target)

def evaluate(args):
    from thresholds import classify
    script = SCRIPT_DIR / 'evaluate.py'
    if not script.exists():
        raise RuntimeError('scripts/evaluate.py is not installed')
    work = args.work_dir.resolve()
    raw = args.raw_dir.resolve()
    api = load_local_model()
    decision_rows = []
    for target in NAMES:
        context = artifact_dir(work, 'outer', target)
        query = pd.read_csv(context / 'queries' / f'{target}.csv', index_col=0)
        for seed in (42, 100, 2026):
            run = context / f'seed{seed}'
            calibration = json.loads(
                (work / 'calibration' / f'{target}_seed{seed}.json').read_text()
            )
            if (calibration.get('format') != 'loio_fixed_threshold_v1'
                    or calibration.get('target') != target
                    or int(calibration.get('seed')) != seed
                    or calibration.get('source_instruments') != [name for name in NAMES if name != target]
                    or calibration.get('model_sha256') != sha(run / 'model.pt')
                    or calibration.get('reference_sha256') != sha(context / 'reference.rds')):
                raise RuntimeError(f'Calibration identity mismatch: {target}/seed{seed}')
            vae, mlp, _ = api.load_checkpoint(run / 'model.pt', args.device)
            logits = api.predict_logits(
                vae, mlp, query.to_numpy(np.float32), args.device
            )
            threshold, predicted, _ = classify(logits, calibration)
            standardized = (
                logits.astype(np.float32).astype(np.float64)
                - calibration['source_scale']['good_median']
            ) / calibration['source_scale']['bad_minus_good_gap']
            decision_rows.append(pd.DataFrame({
                'target': target, 'seed': seed, 'sample_id': query.index,
                'logit': logits.astype(np.float64), 'y_pred': predicted, 'standardized_score': standardized,
                'threshold_native_logit': threshold,
            }))
    results = work / 'results'
    if results.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation results: {results}')
    results.mkdir(parents=True, exist_ok=True)
    decisions_path = results / 'decisions_unlabeled.csv'
    decisions = pd.concat(decision_rows, ignore_index=True)
    decisions.to_csv(decisions_path, index=False)
    dump(results / 'decisions_lock.json', {
        'decisions_sha256': sha(decisions_path), 'n_decisions': len(decisions),
        'target_labels_read': False,
    })

    # Target truth enters only after every fixed-source decision is frozen.
    from sklearn.model_selection import StratifiedKFold
    evaluated = []
    for target, group in decisions.groupby('target', sort=False):
        ids = group[group.seed == 42].sample_id
        y = label_for(raw, target, ids)
        membership = np.zeros(120, dtype=np.int64)
        for reporting_group, (_, indices) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=42).split(
                np.zeros((120, 1)), y
            ), 1
        ):
            membership[indices] = reporting_group
        label_map = dict(zip(ids, y))
        group_map = dict(zip(ids, membership))
        group = group.copy()
        group['y_true'] = group.sample_id.map(label_map).astype(np.int64)
        group['evaluation_group'] = group.sample_id.map(group_map).astype(np.int64)
        evaluated.append(group)
    predictions = results / 'predictions.csv'
    pd.concat(evaluated, ignore_index=True).to_csv(predictions, index=False)
    command = [sys.executable, str(script), '--predictions', str(predictions),
               '--output-dir', str(results)]
    subprocess.run(command, check=True, cwd=REPO)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'calibrate', 'evaluate', 'all'))
    parser.add_argument('--raw-dir', type=Path, default=REPO / 'data/raw/dda')
    parser.add_argument('--work-dir', type=Path, default=LOIO / 'data/reproduction')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--phase', choices=('inner', 'outer', 'both'), default='both')
    parser.add_argument('--context', default='all')
    parser.add_argument('--seed', type=int, choices=(42, 100, 2026))
    parser.add_argument('--rscript', default='Rscript')
    args = parser.parse_args()
    work = args.work_dir.resolve()
    loio = LOIO.resolve()
    default_work = (LOIO / 'data/reproduction').resolve()
    if work == loio or work in loio.parents:
        parser.error('--work-dir cannot be the loio release root or one of its parents')
    if loio in work.parents and not (work == default_work or default_work in work.parents):
        parser.error('Paths inside loio must be under loio/data/reproduction')
    partial = args.phase != 'both' or args.context != 'all' or args.seed is not None
    if args.stage in ('calibrate', 'evaluate', 'all') and partial:
        parser.error(f'{args.stage} requires --phase both --context all and no --seed')
    if args.stage == 'prepare' and args.seed is not None:
        parser.error('--seed applies only to train')
    if args.stage in ('prepare', 'all'):
        prepare(args)
    if args.stage in ('train', 'all'):
        train(args)
    if args.stage in ('calibrate', 'all'):
        calibrate(args)
    if args.stage in ('evaluate', 'all'):
        evaluate(args)
if __name__ == '__main__':
    main()
