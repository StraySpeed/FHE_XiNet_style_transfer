"""Regression checks for independent factors, provenance and failure reporting."""
import copy
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from ablation.common import arms, parse_arm, required_level
from ablation.export import partial_fold, load_unfolded
from ablation.report import summarize
from fhe_xinet.student import make_model
from fhe_xinet.activations import AESPAHerPN, Polynomial


@pytest.fixture
def model():
    torch.set_num_threads(2)
    m = make_model("aespa_herpn").double().eval().requires_grad_(False)
    for layer in m.modules():
        if isinstance(layer, AESPAHerPN):
            # Nontrivial independent BN statistics reveal omitted shifts/scales.
            for i, bn in enumerate(layer.norms):
                bn.num_batches_tracked.fill_(100)
                bn.running_mean.fill_(.13*(i+1))
                bn.running_var.fill_(.7+.2*i)
            layer.gamma.fill_(.7)
            layer.beta.fill_(.04)
    for block in m.body:
        block.conv2.bias.fill_(.031)
    return m


def test_factorial_and_depth():
    assert len(arms()) == len(set(arms())) == 16
    assert parse_arm("B0D1H1G0") == dict(bsgs=0, delay=1, herpn_fold=1, gain_fold=0)
    assert [required_level(h, g) for h, g in [(0,0),(0,1),(1,0),(1,1)]] == [50,47,32,29]
    with pytest.raises(ValueError):
        parse_arm("B0D1H1G2")


def test_partial_folds_are_independent_and_equivalent(model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    generator = torch.Generator().manual_seed(103)
    x = .1*torch.randn(1, 3, 128, 128, generator=generator, dtype=torch.float64)
    reference = model(x)
    for h in (0,1):
        for g in (0,1):
            m = partial_fold(model, h, g)
            assert isinstance(m.act32, Polynomial if h else AESPAHerPN)
            assert m.body[0].gain == (1 if g else .1)
            assert torch.allclose(m.body[0].conv2.bias, before['body.0.conv2.bias']*(.1 if g else 1))
            assert torch.allclose(m(x), reference, atol=1e-11, rtol=1e-11)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_bn_folding_each_channel(model):
    m = model.act32
    z = torch.linspace(-8,8,2048,dtype=torch.float64).reshape(1,1,1,-1).expand(1,64,1,-1)
    assert torch.allclose(m(z), m.folded()(z), atol=1e-12, rtol=1e-12)


def test_folded_checkpoint_is_rejected(tmp_path):
    p = tmp_path / 'final.pt'
    torch.save({'model': {'act32.a': torch.zeros(1)}, 'kind': 'exported'}, p)
    with pytest.raises(ValueError, match='UNFOLDED'):
        load_unfolded(p)


def test_transition_loader_requires_completed_blend(model, tmp_path):
    names = [name for name, m in model.named_modules() if isinstance(m, AESPAHerPN)]
    weights = {}
    for k,v in model.state_dict().items():
        name = next((name for name in names if k.startswith(name+'.')), None)
        weights[k.replace(name+'.', name+'.herpn.', 1) if name else k] = v
    state = dict(model=weights, config=dict(width='c64'), transition_alpha=.5)
    p = tmp_path/'last.pt';torch.save(state,p)
    with pytest.raises(ValueError, match='alpha=1'):
        load_unfolded(p)
    state['transition_alpha'] = 1.;torch.save(state,p)
    loaded,_ = load_unfolded(p)
    assert isinstance(loaded.act32,AESPAHerPN)


def test_report_keeps_failed_precision_and_missing(tmp_path):
    run = tmp_path/'runs'/'bad';run.mkdir(parents=True)
    metric = dict(server_seconds=4., online_segment_seconds=2., preparation_seconds=2.,
                  peak_rss_kib=1000, final_level=2, precision_pass=False,
                  vs_variant_fp64=dict(max_abs_pixels=.4,rmse_pixels=.2))
    (run/'metrics.json').write_text(json.dumps(metric))
    protocol = dict(arms=['B0D0H0G0','B1D1H1G1'],scope='act32',jobs=[
        dict(id='bad',arm='B0D0H0G0',sample='a',repeat=0,status='failed'),
        dict(id='skip',arm='B1D1H1G1',sample='a',repeat=0,status='skipped')])
    a,b=summarize(protocol,tmp_path)
    assert a['measured']==1 and a['precision_passes']==0
    assert a['max_abs_pixels']==.4 and 'online_speedup_vs_0000' not in a
    assert b['measured']==0 and 'server_seconds_median' not in b
