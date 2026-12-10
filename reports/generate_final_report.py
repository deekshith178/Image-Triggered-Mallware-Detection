"""Run available evaluation harnesses and report their returns without fallback metrics."""
import argparse
import importlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def jobs():
    matched = 'data/processed/manifest_test.csv'
    spatial = 'models/spatial_srnet.pt'
    result = [('classical', 'app.classical.benchmark.evaluate_classical_detectors',
               matched, None, {'manifest_path': str(ROOT / matched)})]
    for label, manifest, tiled in [
        ('spatial_plain', matched, True),
        ('spatial_b64', 'data/processed/manifest_test_b64.csv', True),
        ('spatial_zip', 'data/processed/manifest_test_zip.csv', True),
        ('spatial_single_crop', matched, False),
    ]:
        result.append((label, 'app.spatial_dl.eval.evaluate_spatial_model', manifest,
                       spatial, {'test_manifest': str(ROOT / manifest),
                                 'model_path': str(ROOT / spatial), 'tiled': tiled,
                                 'num_workers': 0}))
    result.extend([
        ('ensemble', 'app.ensemble.eval_ensemble.evaluate_ensemble_system', matched,
         spatial, {'test_manifest': str(ROOT / matched)}),
        ('jpeg', 'app.jpeg_dl.eval.evaluate_jpeg_model', matched, 'models/jpeg_dl.pt',
         {'test_manifest': str(ROOT / matched),
          'model_path': str(ROOT / 'models/jpeg_dl.pt'), 'num_workers': 0}),
    ])
    return result


def collect(output_dir):
    records = {}
    for name, producer, manifest, checkpoint, kwargs in jobs():
        record = {'producer': producer, 'manifest': manifest, 'checkpoint': checkpoint}
        missing = [p for p in (manifest, checkpoint) if p and not (ROOT / p).is_file()]
        if missing:
            record.update(status='not measured', reason='Missing: ' + ', '.join(missing))
        else:
            try:
                module, function = producer.rsplit('.', 1)
                directory = output_dir / name
                directory.mkdir(parents=True, exist_ok=True)
                result = getattr(importlib.import_module(module), function)(
                    output_dir=str(directory), **kwargs)
                if not result or result.get('skipped'):
                    record.update(status='not measured', reason=(result or {}).get(
                        'reason', 'Harness returned no measurements'), result=result)
                else:
                    record.update(status='measured', result=result)
            except Exception as exc:
                record.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        records[name] = record
    return records


def cell(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return 'not measured'
    if isinstance(value, float):
        return f'{value:.6g}'
    return str(value).replace('|', '\\|').replace('\n', ' ')


def metric_table(rows):
    keys = ['accuracy', 'tpr', 'fpr', 'f1', 'auc', 'p_e']
    lines = ['| Group | Accuracy % | TPR % | FPR % | F1 | AUC | P_E | Majority baseline % |',
             '|---|---|---|---|---|---|---|---|']
    for name, metrics, baseline in rows:
        lines.append('| ' + ' | '.join([cell(name)] + [cell(metrics.get(k)) for k in keys]
                                      + [cell(baseline)]) + ' |')
    return lines


def baseline_for(metrics):
    clean, stego = metrics.get('clean_samples'), metrics.get('stego_samples')
    if clean is None or stego is None or clean + stego == 0:
        return None
    return max(clean, stego) / (clean + stego) * 100


def render(records):
    lines = ['# StegoShield evaluation report', '',
             f'Generated {datetime.now(timezone.utc).isoformat()}.', '',
             'This report is incomplete when required branches are not measured or failed. '
             'It is not evidence that training or contest evaluation is complete.', '',
             'Scope: RGB PNG images with LSB-replacement script/reconnaissance payloads. '
             'JPEG-domain detection requires separate JPEG data and weights.', '']
    for name, record in records.items():
        lines += [f'## {name}', '', f'Status: **{record["status"]}**.', '']
        if record['status'] != 'measured':
            lines += [cell(record.get('reason')), '']
            continue
        result = record['result']
        rows = []
        if 'overall' in result:
            rows.append(('overall', result['overall'], result.get('majority_baseline_pct')))
        for family, metrics in result.get('per_payload', result.get('per_algorithm', {})).items():
            rows.append((family, metrics, baseline_for(metrics)))
        for metrics in result.get('combined', []):
            rows.append((metrics['detector'], metrics, baseline_for(result)))
        if rows:
            lines += metric_table(rows) + ['']
        if result.get('degraded'):
            lines += ['**Degraded:** these are not full trained-system results.', '']
        if result.get('subsampled'):
            lines += ['**Subsampled:** these are not full-dataset results.', '']
        lines += ['Full harness return (includes configuration, counts, and any per-group data):',
                  '', '```json', json.dumps(result, indent=2, ensure_ascii=False), '```', '']
    lines += ['## Interpretation and limitations', '',
              'Top-left training crops preserve evidence for sequentially embedded short '
              'payloads that centre crops can miss. Tiled inference scores the whole image '
              'and explains the highest-scoring tile. Historical payload-placement measurements '
              'are documented in PROGRESS.md; restore their artifacts before quoting exact counts.', '',
              'Compare tiled and single-crop TPR and FPR; additional tiles can increase false alarms. '
              'Choose thresholds on validation data, never test data. Compare b64/zip with plain '
              'while accounting for payload density. Neither superiority of deep learning nor an '
              'information-theoretic detection limit follows from missing or near-chance results.', '',
              '## Provenance', '', '| Section | Producer | Manifest | Raw artifact |',
              '|---|---|---|---|']
    for name, record in records.items():
        lines.append(f'| {name} | `{record["producer"]}` | `{record["manifest"]}` | '
                     f'final_report_results.json → {name} |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'reports')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = collect(output)
    (output / 'final_report_results.json').write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    (output / 'final_report.md').write_text(render(records), encoding='utf-8')
    for name, record in records.items():
        print(f'{name}: {record["status"]}')
    return int(any(record['status'] == 'failed' for record in records.values()))


if __name__ == '__main__':
    raise SystemExit(main())
