"""Conditional QiKi and joint I2I control for the fixed SD3.5 comparison."""
from contextlib import ExitStack
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exploring-mmdit"))
from utils import create_qkv_controller, register_qkv_control, p2p_callback

REPO = "stabilityai/stable-diffusion-3.5-medium"
REVISION = "b940f670f0eda2d07fbb75229e779da1ad11eb80"
CFG = 7.0
STEPS = 28
SIDE = 512


def load_pipeline(model):
    import torch
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(
        model or REPO,
        revision=None if model else REVISION,
        local_files_only=bool(model),
        torch_dtype=torch.bfloat16,
    )
    # Normalize all component parameters, including CLIP projection weights.
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3,
                      pipe.transformer, pipe.vae):
        component.to(dtype=torch.bfloat16)
    # The single A6000 fits the bfloat16 model; avoid transferring weights per condition.
    if torch.cuda.mem_get_info()[0] >= 32 * 1024**3:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def render(pipe, default, prompts, embeddings, qiki, *, qiki_fraction=.6, seed=42,
           controller_method="qiki", configure_controller=None):
    transformer = pipe.transformer
    transformer.set_attn_processor(default.copy())
    pos, neg, pooled, neg_pooled = embeddings
    ctrl = None
    if qiki:
        ctrl = create_qkv_controller("sd3", prompts, STEPS, [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3],
                                     torch.device("cuda"), torch.bfloat16, method=controller_method, replace_steps=qiki_fraction,
                                     local_blend_words=None, t5_max_seq_len=256, height=SIDE, width=SIDE)
        register_qkv_control(pipe, ctrl)
        if configure_controller is not None:
            configure_controller(ctrl)
    callback = dict(callback_on_step_end=p2p_callback, callback_on_step_end_tensor_inputs=["latents"]) if ctrl else {}
    images = pipe(prompt_embeds=pos, negative_prompt_embeds=neg, pooled_prompt_embeds=pooled,
                  negative_pooled_prompt_embeds=neg_pooled, num_inference_steps=STEPS, guidance_scale=7.,
                  width=SIDE, height=SIDE, max_sequence_length=256,
                  generator=[torch.Generator().manual_seed(seed) for _ in prompts], **callback).images
    assert ctrl is None or ctrl.cur_step == STEPS
    return images


def encode(pipe, prompts):
    return pipe.encode_prompt(prompt=prompts,prompt_2=None,prompt_3=None,device=torch.device("cuda"),
                              do_classifier_free_guidance=True,max_sequence_length=256)


def fusion(args, seed, ratio, strength, *, policy="all", plain=False, audit=None,
           cfg_scale=CFG, style_guidance_start=0, style_guidance_end=STEPS):
    pipe, native, prompts, emb = args
    cache, pending = {}, []
    transformer = pipe.transformer
    counts = dict(empty=0, content=0, styled=0)
    idx = 0
    assert not plain or cfg_scale == CFG  # native CFG validation keeps the archived source scale
    assert 0 <= style_guidance_start <= style_guidance_end <= STEPS and 0 <= ratio <= 1
    def configure(ctrl):
        def attention(q,k,v,place,scale):
            h = ctrl.num_heads
            batch = q.shape[0]//h
            shape = (batch,h,*q.shape[1:])
            q,k,v = (x.reshape(shape) for x in (q,k,v))
            output = F.scaled_dot_product_attention(q,k,v)
            main = batch == 4
            assert main or batch == 2
            assert ctrl.cur_step == idx
            if ctrl.replace_steps[0] <= idx < ctrl.replace_steps[1]:
                n = q.shape[2] - ctrl.text_seq_len
                assert n == 1024
                if main:
                    source = torch.bmm(q[2].float(),k[2].float().transpose(1,2))*scale
                    if not plain and policy=="all":
                        cache[place] = source
                    targets = [(3,"styled")]
                    if policy=="all":
                        targets.append((1,"empty"))
                else:
                    targets = [(1,"content")] if policy=="all" else []
                    if targets:
                        source = cache.pop(place)
                for row, branch in targets:
                    target = torch.bmm(q[row].float(),k[row].float().transpose(1,2))*scale
                    mixed = ctrl._apply_attention_replacement(source,target)
                    prob = mixed.softmax(-1)
                    if audit is not None and idx==3 and place=="transformer_blocks.0":
                        old = target.softmax(-1)
                        regions = [(slice(None,n),slice(None,n)),(slice(None,n),slice(n,None)),
                                   (slice(n,None),slice(None,n)),(slice(n,None),slice(n,None))]
                        measure = lambda t: float(t.abs().max())
                        raw = [measure(mixed[:,a,b]-target[:,a,b]) for a,b in regions]
                        post = [measure(prob[:,a,b]-old[:,a,b]) for a,b in regions]
                        assert max(raw[1:])==0 and torch.equal(mixed[:,:n,:n],source[:,:n,:n])
                        assert measure(prob.sum(-1)-1)<2e-6 and torch.isfinite(prob).all()
                        audit.setdefault("regions",{})[branch]=dict(logit_max=raw,map_max=post,row_sum_error=measure(prob.sum(-1)-1))
                    output[row] = torch.bmm(prob,v[row].float()).to(output)
                    counts[branch]+=1
            if main:
                ctrl.cur_att_layer+=1
            return output
        ctrl.region_attention = attention

    def collect(module, a, kw, output):
        if plain:
            return
        extra=dict(kw,hidden_states=kw["hidden_states"][2:],timestep=kw["timestep"][2:],
                   encoder_hidden_states=kw["encoder_hidden_states"][2:3].expand_as(kw["encoder_hidden_states"][2:]),
                   pooled_projections=kw["pooled_projections"][2:3].expand_as(kw["pooled_projections"][2:]))
        if audit is not None:
            assert torch.equal(kw["hidden_states"][1],extra["hidden_states"][1])
            assert torch.equal(kw["timestep"][1],extra["timestep"][1])
        c=module.forward(**extra)[0][1:2].float()
        u,cs=output[0][1:2].float(),output[0][3:4].float()
        s=strength if style_guidance_start <= idx < style_guidance_end else cfg_scale
        split=u+cfg_scale*(c-u)+s*(cs-c)
        pending.append((split,s))
        if audit is not None:
            if s==0:
                assert torch.equal(split,u+cfg_scale*(c-u))
            if s==cfg_scale:
                e=float((split-(u+cfg_scale*(cs-u))).abs().max())
                audit.setdefault("fp32_cfg_error",[]).append(e)
                assert e < 1e-5
    step=pipe.scheduler.step
    def guided(v,*a,**kw):
        nonlocal idx
        if not plain:
            split,s=pending.pop()
            if s==cfg_scale and cfg_scale==CFG:
                # Use the native BF16 CFG evaluation order at the algebraic identity.
                if audit is not None:
                    audit.setdefault("native_bf16_roundoff",[]).append(float((split-v[1:2]).abs().max()))
            else:
                v=v.clone()
                v[1:2]=split.to(v)
        assert not cache and not pending
        idx+=1
        return step(v,*a,**kw)
    with ExitStack() as scope:
        if not plain:
            scope.enter_context(transformer.register_forward_hook(collect,with_kwargs=True))
        pipe.scheduler.step=guided
        scope.callback(setattr,pipe.scheduler,"step",step)
        images=render(*args,True,seed=seed,qiki_fraction=ratio,controller_method="I2I",configure_controller=configure)
    n=int(STEPS*ratio)*24
    assert idx==STEPS and counts==dict(styled=n,empty=n if policy=="all" else 0,content=n if policy=="all" and not plain else 0)
    return images
