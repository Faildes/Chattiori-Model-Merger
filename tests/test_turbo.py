"""Numerical invariants and real CLI coverage for Turbo delta transfer."""
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from safetensors.torch import save_file, load_file
from cmm_core.turbo import turbo_convert_inplace
KEY='model.diffusion_model.blocks.0.self_attn.q_proj.weight'
def convert(a,b,c,strength=1.,**kw):
    return turbo_convert_inplace(a,b,c,lambda k:(0,strength,None),deturbo=kw.pop('deturbo',False),vae_key='vae',bake_vae_enabled=False,**kw)
@pytest.mark.parametrize('strength',[0.,.3,1.,-1.])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16,torch.float64])
def test_delta_formula_and_inverse(strength,dtype):
    a={KEY:torch.tensor([[1.,2.],[3.,4.]],dtype=dtype)}
    b={KEY:torch.full((2,2),3.,dtype=dtype)};c={KEY:torch.ones(2,2,dtype=dtype)}
    original=a[KEY].clone();rb=b[KEY].clone();rc=c[KEY].clone()
    convert(a,b,c,strength)
    assert torch.allclose(a[KEY].float(),original.float()+2*strength,atol=.025)
    convert(a,b,c,strength,deturbo=True)
    assert torch.allclose(a[KEY].float(),original.float(),atol=.025)
    assert torch.equal(b[KEY],rb) and torch.equal(c[KEY],rc)
    assert a[KEY].dtype==dtype

def test_zero_needs_no_donor_and_does_not_inject_keys():
    a={KEY:torch.ones(2,2)};original=a[KEY]
    convert(a,{'extra':torch.ones(2,2)},{},0)
    assert a.keys()=={KEY} and a[KEY] is original

def test_exclusions_protected_state_and_mismatches():
    keys=[KEY,'vae.weight','model_ema.weight','alphas_cumprod','counter','excluded','missing','shape']
    a={k:torch.ones(2,2) for k in keys};a['counter']=torch.ones(2,2,dtype=torch.int64)
    b={k:torch.full((2,2),3.) for k in keys};c={k:torch.ones(2,2) for k in keys}
    b.pop('missing');b['shape']=torch.ones(3,2);b['donor_only']=torch.ones(2,2)
    report={}
    turbo_convert_inplace(a,b,c,lambda k:None if k=='excluded' else(0,1,None),deturbo=False,vae_key='vae',bake_vae_enabled=False,report=report)
    assert torch.all(a[KEY]==3)
    for k in keys[1:]:assert torch.all(a[k]==1),k
    assert 'donor_only' not in a
    assert report['updated']==1 and report['shape_mismatch']==1 and report['missing_reference']==1

@pytest.mark.parametrize('strength',[float('nan'),float('inf')])
def test_nonfinite_strength_preflight(strength):
    a={KEY:torch.ones(2,2),'second':torch.ones(2,2)}
    with pytest.raises(ValueError,match='Non-finite'):
        turbo_convert_inplace(a,a,a,lambda k:(0,1 if k==KEY else strength,None),deturbo=False,vae_key='vae',bake_vae_enabled=False)
    assert torch.all(a[KEY]==1)

def test_no_compatible_targets_fails():
    with pytest.raises(ValueError,match='No compatible'):convert({KEY:torch.ones(2,2)},{},{})

def test_nonfinite_result_fails():
    with pytest.raises(FloatingPointError):convert({KEY:torch.ones(2,2)},{KEY:torch.full((2,2),float('inf'))},{KEY:torch.ones(2,2)})

def test_legacy_opt_in_matches_historical_engine():
    from cmm_core.turbo_legacy import turbo_convert_inplace as old
    torch.manual_seed(7)
    a={KEY:torch.randn(3,3)};b={KEY:torch.randn(3,3)};c={KEY:torch.randn(3,3)}
    expected=old({k:v.clone() for k,v in a.items()},b,c,lambda k:(0,.4,None),deturbo=True,vae_key='vae',bake_vae_enabled=False)
    assert torch.equal(convert(a,b,c,.4,deturbo=True,method='legacy')[KEY],expected[KEY])

@pytest.mark.parametrize('mode,flag,strength',[('WS','--turbo',None),('AD','--turbo','.5'),('SIM','--deturbo','.5'),('NoIn','--turbo','0'),('WS','--deturbo','1'),('WS','--turbo','.2')])
def test_real_cli_keeps_reference_models(tmp_path,mode,flag,strength):
    for name,value in [('A',2.),('B',4.),('C',1.)]:save_file({KEY:torch.full((2,2),value)},str(tmp_path/f'{name}.safetensors'))
    root=Path(__file__).resolve().parents[1]
    cmd=[sys.executable,str(root/'merge.py'),mode,str(tmp_path),'A.safetensors','B.safetensors','C.safetensors',flag,'--save_safetensors','--output','out','--cpu_threads','1']
    if strength is not None:cmd+=['--alpha',strength]
    result=subprocess.run(cmd,cwd=tmp_path,capture_output=True,text=True,timeout=40)
    assert result.returncode==0,result.stdout+result.stderr
    value=2+(-1 if flag=='--deturbo' else 1)*float(strength or 1)*3
    assert torch.allclose(load_file(str(tmp_path/'out.safetensors'))[KEY],torch.full((2,2),value))
    assert '[turbo-report]' in result.stdout
    assert torch.all(load_file(str(tmp_path/'B.safetensors'))[KEY]==4)

@pytest.mark.parametrize('flags',[['--turbo','--deturbo'],['--turbo','--use_dif_21'],['--turbo','--cosine0'],['--turbo','--rebasin','1']])
def test_invalid_combinations_fail_before_loading(flags):
    from cmm_core.merge_runtime import main
    with pytest.raises(SystemExit) as exc:main(['WS','/missing','A','B','C']+flags)
    assert exc.value.code==2

@pytest.mark.parametrize('family',['anima40','flux'])
def test_cli_block_weights_fit_target_topology(tmp_path,monkeypatch,family):
    from cmm_core import merge_runtime as runtime
    if family=='anima40':
        def state(n,value):return {f'model.diffusion_model.blocks.{i}.self_attn.q_proj.weight':torch.full((2,2),value) for i in range(n)}
        a=state(40,2.);b=state(28,4.);c=state(28,1.)
        strength=','.join(['.25']*30)
    else:
        key='model.diffusion_model.single_blocks.37.linear1.weight'
        a={key:torch.full((2,2),2.)};b={key:torch.full((2,2),4.)};c={key:torch.ones(2,2)}
        strength=','.join(['.25']*61)
    for name,theta in [('A',a),('B',b),('C',c)]:save_file(theta,str(tmp_path/f'{name}.safetensors'))
    monkeypatch.setattr(runtime,'base_path',lambda *_:str(tmp_path))
    runtime.main(['NoIn',str(tmp_path),'A.safetensors','B.safetensors','C.safetensors','--turbo','--alpha',strength,'--save_safetensors','--output','out','--cpu_threads','1'])
    actual=load_file(str(tmp_path/'out.safetensors'))
    assert actual.keys()==a.keys()
    assert all(torch.allclose(value,torch.full_like(value,2.75)) for value in actual.values())

def test_cli_elemental_strengths_override_global_zero(tmp_path,monkeypatch):
    from cmm_core import merge_runtime as runtime
    second=KEY.replace('blocks.0.','blocks.1.')
    for name,value in [('A',2.),('B',4.),('C',1.)]:save_file({KEY:torch.full((2,2),value),second:torch.full((2,2),value)},str(tmp_path/f'{name}.safetensors'))
    monkeypatch.setattr(runtime,'base_path',lambda *_:str(tmp_path))
    runtime.main(['WS',str(tmp_path),'A.safetensors','B.safetensors','C.safetensors','--turbo','--alpha','0,L00:q_proj:0.5','--save_safetensors','--output','out','--cpu_threads','1'])
    result=load_file(str(tmp_path/'out.safetensors'))
    assert torch.all(result[KEY]==3.5) and torch.all(result[second]==2)
