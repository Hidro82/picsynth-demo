"""CPU-only invariance, recipe and queue tests. No training or downloads."""
from argparse import Namespace
import copy
import csv
import json
from pathlib import Path
import subprocess

import pytest
import torch
import yaml

from picsynth.__main__ import main, training_command
from picsynth import ablations
from picsynth.model.architecture import LayoutInputAdapter, LayoutGenerator, StyleConfig, generator_from_config
from picsynth.model.input_modes import RESEARCH_MODES
from picsynth.model.tensor import ORDER

ROOT = Path(__file__).resolve().parents[1]
KEEP = {
    "full": set(range(22)), "semantic": set(range(8)),
    "semantic_grating": set(range(8)) | set(range(16, 20)),
    "full_no_grating": set(range(16)) | {20, 21},
    "full_no_grating_no_edges": set(range(8)) | set(range(12, 16)) | {20, 21},
    "full_no_grating_no_die": set(range(12)) | {20, 21},
    "full_no_grating_no_position": set(range(16)),
}


@pytest.mark.parametrize("mode", RESEARCH_MODES)
def test_named_channels_and_fractional_coverage(mode):
    names = tuple(reversed(ORDER))
    raw = torch.randn(2, 22, 5, 7)
    before = raw.clone()
    got = LayoutInputAdapter(22, mode, names)(raw)
    kept = {ORDER[i] for i in KEEP[mode]}
    for i, name in enumerate(names):
        assert torch.equal(got[:, i], raw[:, i] if name in kept else torch.zeros_like(raw[:, i]))
    assert torch.equal(raw, before)


@pytest.mark.parametrize("mode", RESEARCH_MODES)
def test_fixed_weights_and_no_hidden_conditioning_leak(mode):
    torch.set_num_threads(1)
    cfg = dict(layout_channels=22, base_channels=4, style_config=StyleConfig(numeric_features=6, appearance_dim=2), layout_channel_names=ORDER)
    torch.manual_seed(42)
    full = LayoutGenerator(**cfg).eval()
    torch.manual_seed(42)
    model = LayoutGenerator(**cfg, layout_input_mode=mode).eval()
    assert full.state_dict().keys() == model.state_dict().keys()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in full.state_dict().items())
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in model.parameters())
    raw = torch.rand(1, 22, 32, 32)
    disabled = sorted(set(range(22)) - KEEP[mode])
    altered = raw.clone(); altered[:, disabled] = 99
    projected = raw.clone(); projected[:, disabled] = 0
    ids = torch.zeros(1, dtype=torch.long)
    style = (ids, ids, ids, torch.zeros(1, 6), torch.ones(1, 6), torch.zeros(1, 2))
    conditions = []
    hooks = [m.register_forward_pre_hook(lambda m, a: conditions.append(a[1].clone()))
             for m in model.modules() if type(m).__name__ == "SpadeNorm"]
    with torch.inference_mode():
        actual = model(raw, *style)
        assert torch.equal(actual, model(altered, *style))
        assert torch.equal(actual, full(projected, *style))
    for h in hooks: h.remove()
    assert conditions
    assert all(torch.count_nonzero(c[:, disabled]) == 0 for c in conditions)
    restored = generator_from_config({**cfg, "style_config": vars(cfg["style_config"]), "layout_input_mode": mode})
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.layout_input.mode == mode
    if mode not in ("full", "semantic"):
        with pytest.raises(ValueError, match="every SPADE path"):
            LayoutGenerator(**cfg, layout_input_mode=mode, spade_layout_mode="union")


@pytest.fixture
def args(tmp_path):
    manifest = tmp_path / "manifest.json"
    frames = {f"f{i}": {"width": 256, "height": 256} for i in range(10)}
    manifest.write_text(json.dumps({"channels": {"order": list(ORDER)}, "frames": frames,
        "splits": {"train": list(frames)[:8], "validation": list(frames)[8:]}}), encoding="utf-8")
    return Namespace(suite=str(ROOT / 'recipes/ablations_demo.yaml'), manifest=str(manifest),
        out=str(tmp_path/'runs'), seeds=None, device='cpu', workers=None, batch=None, epochs=None,
        resume=False, execute=False)


def test_suites_and_single_recipes_are_matched(args):
    plan, jobs = ablations.build_plan(args)
    assert len(jobs) == 4
    assert [j['mode'] for j in jobs] == ['full', 'full_no_grating', 'full_no_grating_no_edges', 'semantic']
    common = [{k:v for k,v in j['training'].items() if k not in ['layout_input_mode','out']} for j in jobs]
    assert all(x==common[0] for x in common)
    args.suite=str(ROOT/'recipes/ablations_research.yaml')
    plan, jobs=ablations.build_plan(args)
    assert len(jobs)==21 and plan['seeds']==[0,7,42]
    for mode in RESEARCH_MODES:
        recipe=yaml.safe_load((ROOT/f'recipes/{mode}.yaml').read_text(encoding='utf-8'))
        base=yaml.safe_load((ROOT/'recipes/full.yaml').read_text(encoding='utf-8'))
        assert recipe['training']==base['training']
        assert recipe['architecture']==mode


def test_dry_run_never_spawns_or_writes(args, monkeypatch):
    monkeypatch.setattr(ablations.subprocess,'run',lambda *a,**k:pytest.fail('Started a subprocess'))
    ablations.run_suite(args)
    assert not Path(args.out).exists()


def save_fake_run(job, plan, epoch):
    out=Path(job['out']);(out/'checkpoints').mkdir(parents=True,exist_ok=True)
    model={'layout_input_mode':job['mode']}
    (out/'train_config.json').write_text(json.dumps({'model':model,'training':job['training'],'manifest_sha256':plan['manifest_sha256']}),encoding='utf-8')
    torch.save({'model_config':model,'manifest_sha256':plan['manifest_sha256'],'channel_names':plan['channels'],'epoch':epoch},out/'checkpoints/latest.pt')
    (out/'checkpoints/best.pt').write_bytes(b'unit-test-placeholder')
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['epoch']);w.writerows([[i] for i in range(1,epoch+1)])


def test_interrupted_queue_resumes_and_skips_completed(args, monkeypatch):
    plan,jobs=ablations.build_plan(args)
    calls=[]
    def interrupted(command,**kwargs):
        calls.append(command);save_fake_run(jobs[0],plan,1)
        raise subprocess.CalledProcessError(1,command)
    monkeypatch.setattr(ablations.subprocess,'run',interrupted)
    args.execute=True
    with pytest.raises(subprocess.CalledProcessError):ablations.run_suite(args)
    assert Path(args.out,'ablation_plan.json').exists()
    with pytest.raises(ValueError,match='add --resume'):ablations.run_suite(args)
    def finish(command,**kwargs):
        calls.append(command)
        job=next(j for j in jobs if j['out']==command[command.index('--out')+1])
        save_fake_run(job,plan,job['training']['epochs'])
    monkeypatch.setattr(ablations.subprocess,'run',finish)
    args.resume=True;ablations.run_suite(args)
    assert '--resume' in calls[1]
    assert all('--resume' not in c for c in calls[2:])
    assert len(calls)==5
    ablations.run_suite(args)
    assert len(calls)==5
    args.epochs=31
    with pytest.raises(ValueError,match='Frozen ablation plan changed'):ablations.run_suite(args)


def test_wrong_seed_checkpoint_or_history_rejected(args):
    plan,jobs=ablations.build_plan(args);job=jobs[0]
    save_fake_run(job,plan,1)
    assert ablations.run_state(job,plan)=='resume'
    config_path=Path(job['out'])/'train_config.json'
    d=json.loads(config_path.read_text());d['training']['seed']=7;config_path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='recipe or manifest'):ablations.run_state(job,plan)
    save_fake_run(job,plan,1)
    with (Path(job['out'])/'metrics.csv').open('a') as f:f.write('2\n')
    with pytest.raises(ValueError,match='history disagree'):ablations.run_state(job,plan)


def test_single_demo_override_and_pix2pix_rejection(args):
    opts=Namespace(**vars(args),recipe=str(ROOT/'recipes/demo.yaml'),seed=0,layout_input_mode='full_no_grating')
    command=training_command(opts)
    assert command[command.index('--layout-input-mode')+1]=='full_no_grating'
    opts.recipe=str(ROOT/'recipes/pix2pix.yaml')
    with pytest.raises(ValueError,match='not pix2pix'):training_command(opts)


def test_nonempty_unowned_root_and_duplicate_seeds(args):
    Path(args.out).mkdir();Path(args.out,'note.txt').write_text('existing output')
    with pytest.raises(ValueError,match='no frozen'):ablations.run_suite(args)
    args.seeds=[0,0]
    with pytest.raises(ValueError,match='distinct nonnegative'):ablations.build_plan(args)
