import sys, unittest, tempfile, os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora_bake as b
from cmm_core import lora_engine as engine
from Utils import ANIMA28_TO_40, ANIMA29_INSERTED_TO_SOURCE

D='self_attn.q_proj'

def checkpoint(n):
    return {f'model.diffusion_model.blocks.{i}.{D}.weight': torch.ones(2,2) for i in range(n)}

def lora(n, fmt='diffusers'):
    d={}
    for i in range(n):
        if fmt == 'diffusers':
            k=f'transformer.core.transformer_blocks.{i}.attn1.to_q'
        elif fmt=='kohya':
            k=f'lora_unet_blocks_{i}_self_attn_q_proj'
        else:
            k=f'diffusion_model.blocks.{i}.{D}'
        d[k+'.lora_A.weight']=torch.ones(1,2)*0.05
        d[k+'.lora_B.weight']=torch.ones(2,1)*0.05
    return d

class TestAnimaBake(unittest.TestCase):
    def test_detection(self):
        self.assertEqual(b.detect_anima_lora_source_depth(lora(28))[0],28)
        self.assertEqual(b.detect_anima_lora_source_depth(lora(40))[0],40)
        self.assertEqual(b.detect_anima_lora_source_depth(lora(28,'kohya'))[0],28)
        self.assertEqual(b.detect_anima_lora_source_depth(lora(28,'direct'))[0],28)
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            b.detect_anima_lora_source_depth(lora(10))
        self.assertEqual(b.detect_anima_lora_source_depth(lora(10),{'anima_lora_source_blocks':'28'})[0],28)
        self.assertEqual(b.detect_anima_lora_source_depth(lora(10),requested='40')[0],40)
        with self.assertRaises(ValueError):
            b.detect_anima_lora_source_depth(lora(40),requested='28')
        with self.assertRaises(ValueError):
            b.detect_anima_lora_source_depth(lora(28),{'anima_lora_source_blocks': '40'},requested='28')
        self.assertEqual(b.detect_anima_lora_source_depth({'lora_te_layers_0_foo.lora_A.weight':torch.empty(1)}), (None,'root-only LoRA (no main blocks)'))

    def test_all_spine_mapping(self):
        sd=checkpoint(40)
        lo=lora(28)
        ctx=b.prepare_anima_bake_compat(lo,{},sd)
        for old,new in ANIMA28_TO_40.items():
            k=f'transformer.core.transformer_blocks.{old}.attn1.to_q.lora_A.weight'
            out=b.anima_resolve_targets_compatible(k,sd,ctx)
            self.assertEqual(out,[(f'model.diffusion_model.blocks.{new}.{D}.weight',1.0)])
        self.assertEqual(len(set(ANIMA28_TO_40.values())),28)
    def test_expanded_mapping(self):
        sd=checkpoint(40); ctx=b.prepare_anima_bake_compat(lora(28),{},sd,inserted='expanded',inserted_scale=0.4)
        k='transformer.core.transformer_blocks.1.attn1.to_q.lora_A.weight'
        self.assertEqual(b.anima_resolve_targets_compatible(k,sd,ctx),[(f'model.diffusion_model.blocks.{ANIMA28_TO_40[1]}.{D}.weight',1.0),('model.diffusion_model.blocks.2.self_attn.q_proj.weight',0.4)])
    def test_reverse_mapping(self):
        sd=checkpoint(28); ctx=b.prepare_anima_bake_compat(lora(40),{},sd)
        for old,new in ANIMA28_TO_40.items():
            k=f'lora_unet_blocks_{new}_self_attn_q_proj.lora_A.weight'
            self.assertEqual(b.anima_resolve_targets_compatible(k,sd,ctx), [(f'model.diffusion_model.blocks.{old}.{D}.weight',1.0)])
        self.assertEqual(b.anima_resolve_targets_compatible('lora_unet_blocks_2_self_attn_q_proj.lora_A.weight',sd,ctx),[])
    def test_same_topology_and_formats(self):
        sd=checkpoint(28)
        for fmt in ('diffusers','kohya','direct'):
            lo=lora(28,fmt)
            ctx=b.prepare_anima_bake_compat(lo,{},sd)
            for k in (x for x in lo if x.endswith('lora_A.weight')):
                self.assertEqual(len(b.anima_resolve_targets_compatible(k,sd,ctx)),1)
    def test_plan_dare(self):
        sd=checkpoint(40);lo=lora(28)
        ctx=b.prepare_anima_bake_compat(lo,{},sd,inserted='expanded',inserted_scale=0.3)
        plan=b.build_apply_plan(lo,arch={'AM':True},mlv2=False,keymap={},theta_0=sd,anima_compat=ctx)
        self.assertEqual(len(plan),40)
        for item in plan: self.assertEqual(len(item),7)
        self.assertEqual(len({item[4] for item in plan}),40)

    def test_shape_guard(self):
        sd=checkpoint(40)
        lo=lora(28)
        ctx=b.prepare_anima_bake_compat(lo,{},sd)
        k='transformer.core.transformer_blocks.0.attn1.to_q.lora_A.weight'
        target=b.anima_resolve_targets_compatible(k,sd,ctx)[0][0]
        b.validate_anima_bake_shapes([(target,k,k.replace('lora_A','lora_B'))],lo,sd)
        lo[k]=torch.ones(1,3)
        with self.assertRaisesRegex(ValueError,'tensor shape mismatch'):
            b.validate_anima_bake_shapes([(target,k,k.replace('lora_A','lora_B'))],lo,sd)

    def test_dare_reverse_plan(self):
        sd=checkpoint(28);lo=lora(40)
        ctx=b.prepare_anima_bake_compat(lo,{},sd)
        plan=b.build_apply_plan(lo,arch={'AM':True},mlv2=False,keymap={},theta_0=sd,anima_compat=ctx)
        self.assertEqual(len(plan),28)
        self.assertEqual(len({item[4] for item in plan}),28)

    def test_full_bake_normal_and_dare(self):
        for dare in (False,True):
            for expanded in (False,True):
                with self.subTest(dare=dare,expanded=expanded):
                    cp=checkpoint(40)
                    lo=lora(28)
                    fake_cp=SimpleNamespace(theta=cp,arch={'AM':True,'AM29':True},sha256='x',metadata={})
                    fake_lo=SimpleNamespace(theta=lo,sha256='y',release_tensors=lambda:None)
                    captured={}
                    cfg={'no_metadata':True,'memo':None,'bake_norm':'none','bake_scale':1,'bake_clip_scale':1,
                         'bake_guard':'none','bake_delta_cap':0,'bake_guard_skip':0.25,
                         'bake_guard_cap':0.05,'bake_rank_cap':0,'bake_clamp_q':0,'bake_fp32':False,
                         'bake_unet_only':False,'bake_budget':'','bake_budget_report':False,
                         'anima_lora_source':'auto','anima_inserted':'expanded' if expanded else 'original',
                         'anima_inserted_scale':0.25}
                    def load(path, **kw):return fake_cp
                    def save(model, output, **kw):
                        captured.update({k:v.clone() for k,v in model.theta.items()})
                        Path(output).touch()
                    with tempfile.TemporaryDirectory() as tmp:
                        with patch.object(engine,'_load_umodel',side_effect=load),\
                             patch.object(engine,'_load_lora',return_value=(fake_lo,{},False)),\
                             patch.object(engine,'_make_checkpoint_model',side_effect=lambda theta,base,**kw: SimpleNamespace(theta=theta)),\
                             patch.object(engine,'_save_umodel',side_effect=save),\
                             patch.object(engine,'merge_cache_json',return_value=None),\
                             patch.object(engine,'_resolve_lora_path',side_effect=lambda name,d:name):
                            fn=b.darelora if dare else b.pluslora
                            fn([('a','1.0')], 'checkpoint.safetensors',str(Path(tmp)/'out.safetensors'),tmp, options=SimpleNamespace(**cfg)) if not dare else fn('a',[('a','1.0')], 'checkpoint.safetensors',str(Path(tmp)/'out.safetensors'),tmp, options=SimpleNamespace(**cfg))
                    self.assertEqual(len(captured),40)
                    modified_layers = 0
                    for i in range(40):
                        delta=captured[f'model.diffusion_model.blocks.{i}.{D}.weight']-1
                        if i in ANIMA29_INSERTED_TO_SOURCE and not expanded:
                            self.assertTrue(torch.all(delta==0),(dare,expanded,i))
                        elif not dare:
                            expected=.0025*(0.25 if i in ANIMA29_INSERTED_TO_SOURCE else 1)
                            self.assertTrue(torch.allclose(delta,torch.tensor(expected),atol=1e-6),(dare,expanded,i,delta))
                        else:
                            modified_layers += int(bool(torch.any(delta != 0)))
                    if dare:
                        self.assertGreaterEqual(modified_layers, 20 if not expanded else 30)

if __name__=='__main__':unittest.main(verbosity=2)
