from reports import generate_final_report as report


def test_missing_inputs_are_reported_without_loading_models(tmp_path, monkeypatch):
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(report.importlib, 'import_module', lambda name: (_ for _ in ()).throw(
        AssertionError('No harness may run without inputs')))
    results = report.collect(tmp_path / 'output')
    assert len(results) == 7
    assert all(r['status'] == 'not measured' for r in results.values())
    assert all('Missing:' in r['reason'] for r in results.values())
    text = report.render(results)
    assert '| overall |' not in text
    assert 'not measured' in text


def test_report_uses_returned_values_and_preserves_undefined_auc():
    records = {'example': {
        'status': 'measured', 'producer': 'example.evaluate', 'manifest': 'test.csv',
        'result': {'overall': {'accuracy': 62.3, 'tpr': 71.2, 'fpr': 11.4,
                               'f1': 0.61, 'auc': None, 'p_e': 0.201},
                   'majority_baseline_pct': 75, 'degraded': True, 'subsampled': True}}}
    text = report.render(records)
    assert '| overall | 62.3 | 71.2 | 11.4 | 0.61 | not measured | 0.201 | 75 |' in text
    assert '**Degraded:**' in text
    assert '**Subsampled:**' in text
    assert 'example.evaluate' in text


def test_harness_failure_is_not_a_measurement(tmp_path, monkeypatch):
    (tmp_path / 'manifest.csv').write_text('exists')
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(report, 'jobs', lambda: [
        ('broken', 'no_such_harness.run', 'manifest.csv', None, {})])
    results = report.collect(tmp_path / 'output')
    assert results['broken']['status'] == 'failed'
    assert 'ModuleNotFoundError' in results['broken']['reason']
