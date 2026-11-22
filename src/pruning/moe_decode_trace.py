"""Independent-request autoregressive MoE routing trace; NOT a PIM speedup test."""
import argparse, hashlib, importlib.metadata, json, pathlib, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe_gating import find_gates

def record(model,model_name,out,steps=32,seed=0,prefix_tokens=128,validate_router=False,dev='cuda:0',extra=None):
 """Greedy-decode routes of an already loaded model (dense FP16, or a pruned W8A8 one with
 its activation-quantization hooks in place) into out/routes_b{1,4,16}.npz."""
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return
 torch.manual_seed(seed)
 # Same deterministic independently sampled C4 calibration windows for every B.
 import datautils
 datautils.get_tokenizer=lambda m:AutoTokenizer.from_pretrained(m,use_fast=True)
 samples,_=datautils.get_loaders('c4',nsamples=16,seed=seed,seqlen=2048,model=model_name)
 prompts=torch.cat([v[0][:,:prefix_tokens] for v in samples],dim=0)
 gates=find_gates(model);k=model.config.num_experts_per_tok;E=getattr(model.config,'num_experts',None) or model.config.num_local_experts  # Mixtral: num_local_experts
 assert len(gates)==model.config.num_hidden_layers
 enabled=[False];captured={i:[] for i in gates};handles=[]
 def hook(i):
  def record_(mod,inp,logits):
   if enabled[0]:captured[i].append(logits.reshape(-1,E).float().topk(k,dim=-1).indices.cpu().numpy())
  return record_
 for i,(_,gate) in gates.items():handles.append(gate.register_forward_hook(hook(i)))
 manifest={'model':model_name,'model_commit':getattr(model.config,'_commit_hash',None),'dtype':str(next(model.parameters()).dtype),'seed':seed,'prefix_tokens':prefix_tokens,'router_validation_requested':validate_router,'decode_steps':steps,'batches':[1,4,16],'experts':E,'top_k':k,'prompt_sha256':hashlib.sha256(prompts.numpy().tobytes()).hexdigest(),'packages':{n:importlib.metadata.version(n) for n in ['torch','transformers','datasets']},'scope':'Autoregressive greedy decode after prefill; native router unchanged. No PIM schedule or performance claim.'}
 manifest.update(extra or {})
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 summaries=[]
 try:
  with torch.inference_mode():
   for B in [1,4,16]:
    for i in captured:captured[i]=[]
    enabled[0]=False
    result=model(prompts[:B].to(dev),use_cache=True)
    cache=result.past_key_values;token=result.logits[:,-1].argmax(-1,keepdim=True)
    enabled[0]=True
    for step in range(steps):
     result=model(token,past_key_values=cache,use_cache=True,output_router_logits=validate_router)
     if validate_router:
      assert result.router_logits is not None and len(result.router_logits)==len(gates)
      for i, logits in zip(sorted(gates),result.router_logits):
       # Native OLMoE / Mixtral selection: top-k of the router logits (softmax keeps the order).
       selected=logits.reshape(-1,E).float().softmax(-1).topk(k,dim=-1).indices.cpu().numpy()
       observed=captured[i][-1]
       assert np.array_equal(np.sort(selected,axis=-1),np.sort(observed,axis=-1)), ('router mismatch',B,step,i)
     cache=result.past_key_values;token=result.logits[:,-1].argmax(-1,keepdim=True)
     print(f'B={B} decode={step+1}/{steps}',flush=True)
    enabled[0]=False
    arrays={str(i):np.stack(v) for i,v in captured.items()}
    for i,r in arrays.items():
     assert r.shape==(steps,B,k),(i,r.shape)
     unions=[len(np.unique(v)) for v in r]
     summaries.append({'batch':B,'layer':int(i),'mean_union_experts':float(np.mean(unions)),'min_union':min(unions),'max_union':max(unions),'union_over_topk':float(np.mean(unions)/k)})
    np.savez_compressed(out/f'routes_b{B}.npz',**arrays)
    del result,cache,token
    torch.cuda.empty_cache()
 finally:
  for h in handles:h.remove()
 (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
 (out/'complete.json').write_text(json.dumps({'completed_unix':time.time(),'validated_shapes':True,'router_validation_passed':validate_router})+'\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--model',default='allenai/OLMoE-1B-7B-0924');p.add_argument('--steps',type=int,default=16);p.add_argument('--seed',type=int,default=0);p.add_argument('--prefix-tokens',type=int,default=128);p.add_argument('--validate-router',action='store_true');p.add_argument('--device-map',default='cuda:0',help="'auto' spreads a model larger than one GPU over GPU and CPU (Mixtral-8x7B FP16)");a=p.parse_args()
 assert 1<=a.prefix_tokens<=2048
 if (pathlib.Path(a.output)/'complete.json').exists():return
 model=(AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float16).eval().to('cuda:0') if a.device_map=='cuda:0' else
        AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float16,device_map=a.device_map).eval())
 record(model,a.model,a.output,a.steps,a.seed,a.prefix_tokens,a.validate_router,extra={'quantization':'none','dtype':'float16'})
if __name__=='__main__':main()
