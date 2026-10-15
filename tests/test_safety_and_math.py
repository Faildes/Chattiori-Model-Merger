"""Regression cases for output preservation and architecture-specific arithmetic."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import load_file
from cmm_core.model import UnifiedModel
from cmm_core.model_io import _build_output_path
from cmm_core.lora_zimage import apply_zimage_lora_to_weight
from merge_modes import similarity_add_difference
@pytest.mark.parametrize('format',['safetensors','ckpt'])
def test_failed_save_preserves_existing_file(tmp_path,monkeypatch,format):
    out=tmp_path/f'model.{format}';out.write_bytes(b'previous model')
    model=UnifiedModel.from_theta({'weight':torch.ones(2,2)})
    def fail(path,*args,**kwargs):
        Path(path).write_bytes(b'partial output');raise OSError('disk full')
    monkeypatch.setattr(model,'_save_'+format,fail)
    with pytest.raises(OSError,match='disk full'):model.save(str(out))
    assert out.read_bytes()==b'previous model'
    assert list(tmp_path.iterdir())==[out]

def test_force_does_not_delete_output_before_merge(tmp_path):
    out=tmp_path/'saved.safetensors';out.write_bytes(b'old')
    args=SimpleNamespace(model_path=str(tmp_path),output='saved',save_safetensors=True,force=True)
    assert _build_output_path(args)[2]==str(out)
    assert out.read_bytes()==b'old'

def test_successful_save_replaces_existing_file(tmp_path):
    out=tmp_path/'saved.safetensors';out.write_bytes(b'old')
    UnifiedModel.from_theta({'weight':torch.ones(2,2)}).save(str(out))
    assert torch.all(load_file(str(out))['weight']==1)
    assert list(tmp_path.iterdir())==[out]

def test_sim_constant_result_is_not_overwritten():
    a,b,c=[torch.full((3,3),x) for x in (1.,2.,3.)]
    first=similarity_add_difference(a,b,c,.4,.3);snapshot=first.clone()
    similarity_add_difference(a*3,b,c,.8,.6)
    assert torch.equal(first,snapshot)

@pytest.mark.parametrize('part,index',[('q',0),('k',1),('v',2)])
@pytest.mark.parametrize('transposed',[False,True])
def test_qkv_updates_only_selected_slice(part,index,transposed):
    up=torch.tensor([[1.,2.],[3.,4.]]);down=torch.tensor([[1.,2.,3.,4.],[5.,6.,7.,8.]])
    w=torch.zeros(4,6) if transposed else torch.zeros(6,4)
    result=apply_zimage_lora_to_weight(w,part,up,down,2,.5)
    expected=torch.zeros(6,4);expected[index*2:index*2+2]=.5*(up@down)
    assert torch.equal(result,expected.T if transposed else expected)

def test_invalid_qkv_shape_fails_before_mutation():
    w=torch.zeros(5,4)
    with pytest.raises(ValueError,match='Unsupported fused'):apply_zimage_lora_to_weight(w,'k',torch.ones(2,1),torch.ones(1,4),1,1)
    assert torch.all(w==0)

@pytest.mark.parametrize('flags',[[],['--dare'],['--merge_loras']])
def test_empty_lora_list_has_actionable_error(tmp_path,flags):
    from cmm_core.lora_cli import main
    with pytest.raises(SystemExit) as exc:main([str(tmp_path),'base','']+flags)
    assert exc.value.code==2

@pytest.mark.parametrize('norm,expected',[('none',1.04),('mean',1.02),('sqrt',1.+.04/(2**.5))])
def test_zimage_bake_honors_normalization_and_scale(tmp_path,monkeypatch,norm,expected):
    from safetensors.torch import save_file
    from cmm_core import lora_engine
    from cmm_core.bake_options import BakeOptions
    key='model.diffusion_model.layers.0.attention.qkv.weight'
    save_file({key:torch.ones(6,2),'model.diffusion_model.cap_embedder.weight':torch.ones(2,2)},str(tmp_path/'base.safetensors'))
    lo='diffusion_model.layers.0.attention.to_q'
    save_file({lo+'.lora_A.weight':torch.full((1,2),.1),lo+'.lora_B.weight':torch.full((2,1),.1)},str(tmp_path/'lora.safetensors'))
    monkeypatch.setattr(lora_engine,'base_path',lambda *_:str(tmp_path))
    out=str(tmp_path/'out.safetensors')
    lora_engine.pluslora([('lora.safetensors','1')]*2,'base.safetensors',out,str(tmp_path),options=BakeOptions(bake_norm=norm,bake_scale=2.,bake_guard='none',bake_guard_skip=0))
    result=load_file(out)[key]
    assert torch.allclose(result[:2],torch.full((2,2),expected))
    assert torch.all(result[2:]==1)

def test_merge_save_failure_is_not_reported_as_success(tmp_path,monkeypatch):
    from safetensors.torch import save_file
    from cmm_core import merge_runtime as runtime
    key='model.diffusion_model.blocks.0.self_attn.q_proj.weight'
    save_file({key:torch.ones(2,2)},str(tmp_path/'A.safetensors'))
    out=tmp_path/'out.safetensors';out.write_bytes(b'previous output')
    monkeypatch.setattr(runtime,'base_path',lambda *_:str(tmp_path))
    def fail(*args,**kwargs):raise OSError('save failed')
    monkeypatch.setattr(runtime,'_save_umodel',fail)
    with pytest.raises(OSError,match='save failed'):
        runtime.main(['NoIn',str(tmp_path),'A.safetensors','--save_safetensors','--output','out','--force','--delete_source','--cpu_threads','1'])
    assert out.read_bytes()==b'previous output'
    assert (tmp_path/'A.safetensors').exists()

def test_delete_source_never_deletes_the_new_output(tmp_path,monkeypatch):
    from safetensors.torch import save_file
    from cmm_core import merge_runtime as runtime
    key='model.diffusion_model.blocks.0.self_attn.q_proj.weight'
    save_file({key:torch.ones(2,2)},str(tmp_path/'A.safetensors'))
    monkeypatch.setattr(runtime,'base_path',lambda *_:str(tmp_path))
    runtime.main(['NoIn',str(tmp_path),'A.safetensors','--save_safetensors','--output','A','--force','--delete_source','--cpu_threads','1'])
    assert torch.all(load_file(str(tmp_path/'A.safetensors'))[key]==1)
