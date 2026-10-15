"""Real safetensors IO and public engine calls, without model-sized fixtures."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file, load_file
from cmm_core.model import UnifiedModel
from cmm_core.bake_options import BakeOptions
from cmm_core.precision import configure_save_precision
from cmm_core.lora_engine import pluslora, darelora
from cmm_core.lora_merge import merge_loras_only
from cmm_core import lora_engine


def checkpoint(n):
    return {f"model.diffusion_model.blocks.{i}.self_attn.q_proj.weight": torch.ones(2, 2)
            for i in range(n)}


def lora(n):
    tensors = {}
    for i in range(n):
        key = f"transformer.core.transformer_blocks.{i}.attn1.to_q"
        tensors[key + ".lora_A.weight"] = torch.full((1, 2), .05)
        tensors[key + ".lora_B.weight"] = torch.full((2, 1), .05)
    return tensors


@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16", "int8"])
def test_precision_round_trip(tmp_path, precision):
    original = checkpoint(28)
    model = UnifiedModel.from_theta(original, clone_tensors=True)
    args = SimpleNamespace(save_precision=precision)
    configure_save_precision(args)
    output = str(tmp_path / "saved.safetensors")
    model.save(output, save_half=args.save_half, save_bhalf=args.save_bhalf, save_int8=args.save_int8)
    actual = UnifiedModel.from_file(output, verify_hash=False, int8_compute_dtype="fp32")
    assert actual.theta.keys() == original.keys()
    for key in original:
        assert torch.allclose(actual.theta[key].float(), original[key], atol=.01)


@pytest.mark.parametrize("dare", [False, True])
@pytest.mark.parametrize("source,target", [(28, 28), (28, 40), (40, 28), (40, 40)])
def test_bake_reads_and_writes_real_safetensors(tmp_path, monkeypatch, dare, source, target):
    save_file(checkpoint(target), str(tmp_path / "base.safetensors"))
    save_file(lora(source), str(tmp_path / "lora.safetensors"))
    monkeypatch.setattr(lora_engine, "base_path", lambda *_args: str(tmp_path))
    out = str(tmp_path / "out.safetensors")
    options = BakeOptions(no_metadata=True, bake_norm="none", bake_guard="none", bake_guard_skip=0)
    args = ([("lora.safetensors", "1")], "base.safetensors", out, str(tmp_path))
    if dare:
        darelora("lora.safetensors", *args, options=options)
    else:
        pluslora(*args, options=options)
    actual = load_file(out)
    assert len(actual) == target
    assert sum(bool(torch.any(value != 1)) for value in actual.values()) >= min(source, target) - 2
    if not dare and source == target:
        for value in actual.values():
            assert torch.allclose(value, torch.full((2, 2), 1.0025), atol=1e-6)


def test_sdxl_fused_dare_initializes_factors_before_use(tmp_path, monkeypatch):
    # Regression for a pre-existing branch that accessed up/down/ratio before
    # loading them. Only the q slice of the fused projection may change.
    key = "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight"
    cp = checkpoint(28)
    cp[key] = torch.ones(6, 2)
    lo = {"lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_A.weight": torch.ones(1, 2) * .05,
          "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_B.weight": torch.ones(2, 1) * .05}
    fake_cp = SimpleNamespace(theta=cp, arch={"XL": True}, sha256="", metadata={})
    fake_lora = SimpleNamespace(theta=lo, sha256="", release_tensors=lambda: None)
    monkeypatch.setattr(lora_engine, "base_path", lambda *_args: str(tmp_path))
    monkeypatch.setattr(lora_engine, "_load_umodel", lambda *_a, **_kw: fake_cp)
    monkeypatch.setattr(lora_engine, "_load_lora", lambda *_a, **_kw: (fake_lora, {}, False))
    monkeypatch.setattr(lora_engine, "_make_checkpoint_model", lambda theta, *_a, **_kw: theta)
    captured = {}
    def save(theta, output, **_kw):
        captured.update({k: v.clone() for k, v in theta.items()})
        open(output, "wb").close()
    monkeypatch.setattr(lora_engine, "_save_umodel", save)
    darelora("L", [("L", "1")], "base", str(tmp_path / "out"), str(tmp_path), options=BakeOptions())
    assert torch.any(captured[key][:2] != 1)
    assert torch.equal(captured[key][2:], torch.ones(4, 2))
