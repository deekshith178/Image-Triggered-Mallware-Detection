"""Local checks for the notebook; these do not claim TPU execution."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    return json.loads((ROOT / 'StegoShield_Colab_TPU.ipynb').read_text(encoding='utf-8'))


def test_notebook_cells_compile_and_source_snapshot_matches():
    nb = notebook()
    assert nb['nbformat'] == 4
    assert nb['metadata']['accelerator'] == 'TPU'
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            code = ''.join(cell['source'])
            compile(code, cell['id'], 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None
            if code.startswith('PROJECT_SOURCES ='):
                sources = ast.literal_eval(ast.parse(code).body[0].value)
                for relative, source in sources.items():
                    assert source == (ROOT / relative).read_text(encoding='utf-8')
                    compile(source, relative, 'exec')


def _run_epoch_definitions():
    """The engine cell's imports plus `ranking_metrics` and `run_epoch`, nothing that runs.

    The cell also holds checkpoint/resume code that needs Drive paths, so it is not executed
    whole; `run_epoch` is located by name rather than by being the cell's first statement.
    """
    code = next(''.join(c['source']) for c in notebook()['cells']
                if c['cell_type'] == 'code' and 'def run_epoch(' in ''.join(c['source']))
    tree = ast.parse(code)
    wanted = {'ranking_metrics', 'run_epoch'}
    body = [node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == 'sklearn.metrics'
            or isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {n.name for n in body if isinstance(n, ast.FunctionDef)} == wanted
    return ast.Module(body=body, type_ignores=[])


@pytest.mark.parametrize('training', [False, True])
def test_epoch_counts_only_real_examples_and_updates_when_training(training):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    function = _run_epoch_definitions()
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    steps = []
    namespace = dict(torch=torch, F=F, np=np, model=model, optimizer=optimizer,
        CONFIG={'batch_size': 4, 'bf16': False}, device=torch.device('cpu'),
        weights=torch.tensor([2., .5]),
        xm=SimpleNamespace(optimizer_step=lambda opt: opt.step(), mark_step=lambda: steps.append(1)))
    exec(compile(function, 'notebook_run_epoch', 'exec'), namespace)
    images = torch.randn(6, 3, 4, 4)
    labels = torch.tensor([0, 0, 1, 1, 1, 1])
    loader = DataLoader(TensorDataset(images, labels, torch.zeros(6)), batch_size=4)
    before = model[1].weight.detach().clone()
    with torch.no_grad():
        logits = model(images)
        expected_loss = F.cross_entropy(logits, labels, weight=namespace['weights']).item()
        expected_acc = (logits.argmax(1) == labels).float().mean().item() * 100
        expected_probs = torch.softmax(logits, dim=1)[:, 1].numpy()
    loss, accuracy, count, extra = namespace['run_epoch'](loader, training)
    assert count == 6  # padded final batch must not inflate denominator to eight
    assert len(steps) == 2
    if training:
        assert not torch.equal(before, model[1].weight)
        assert extra == {}
    else:
        assert torch.equal(before, model[1].weight)
        assert loss == pytest.approx(expected_loss, rel=1e-5)
        assert accuracy == pytest.approx(expected_acc, abs=1e-5)
        # Ranking metrics are computed over the 6 real examples only (padding masked out).
        assert extra['val_auc'] == pytest.approx(roc_auc_score(labels.numpy(), expected_probs))
        assert extra['val_prob_std'] == pytest.approx(float(expected_probs.std()), rel=1e-5)
        pred = expected_probs >= 0.5
        assert extra['val_tpr'] == pytest.approx(pred[labels.numpy() == 1].mean() * 100)
        assert extra['val_tnr'] == pytest.approx((~pred[labels.numpy() == 0]).mean() * 100)
