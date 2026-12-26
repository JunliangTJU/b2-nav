#!/usr/bin/env python3
"""使用 .venv-vlm 运行：离线加载本地 BF16 权重并检查仓库单图推理。"""
import importlib.metadata as md
import json
from pathlib import Path
import sys,time,traceback

import torch
from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
from qwen_vl_utils import process_vision_info

root=Path(__file__).resolve().parents[1]
output=root/'outputs/runs/vlm/environment_check.json'
output.parent.mkdir(parents=True,exist_ok=True)
report={'ok':False,'python':sys.executable,'versions':{p:md.version(p) for p in ('torch','torchvision','transformers','accelerate','qwen-vl-utils','pillow','safetensors')},
        'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
        'bf16_supported':torch.cuda.is_bf16_supported(),'simulation_coexistence_tested':False,
        'model_dir':str(root/'models/Qwen3-VL-4B-Instruct'),'attention_backend':'sdpa',
        'image':str(root/'outputs/runs/semantic/semantic_verified/rgb_0.png')}
try:
 torch.cuda.reset_peak_memory_stats()
 start=time.perf_counter()
 model=Qwen3VLForConditionalGeneration.from_pretrained(report['model_dir'],dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
 torch.cuda.synchronize()
 report['model_load_seconds']=time.perf_counter()-start
 assert all(p.device.type=='cuda' for p in model.parameters())
 assert all(p.dtype==torch.bfloat16 for p in model.parameters())
 print('MODEL_LOADED',report['model_load_seconds'],flush=True)
 processor=AutoProcessor.from_pretrained(report['model_dir'],local_files_only=True,min_pixels=65536,max_pixels=393216)
 prompt='请识别图中地面上颜色鲜明的箱体。只输出JSON，格式：{"objects":[{"color":"颜色中文","position":"左/中/右"}]}。不要把货架算作目标，不要添加看不见的物体。'
 messages=[{'role':'user','content':[{'type':'image','image':report['image']},{'type':'text','text':prompt}]}]
 report['prompt']=prompt
 text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 images,videos=process_vision_info(messages)
 inputs=processor(text=[text],images=images,videos=videos,padding=True,return_tensors='pt').to('cuda:0')
 report['input_tokens']=int(inputs.input_ids.shape[1])
 report['image_grid_thw']=inputs.image_grid_thw.tolist()
 torch.cuda.synchronize();start=time.perf_counter()
 with torch.inference_mode():
  generated=model.generate(**inputs,max_new_tokens=192,do_sample=False)
 torch.cuda.synchronize()
 report['generation_seconds']=time.perf_counter()-start
 new_tokens=generated[:,inputs.input_ids.shape[1]:]
 report['output_tokens']=int(new_tokens.shape[1])
 report['output']=processor.batch_decode(new_tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
 report['generation_tokens_per_second']=report['output_tokens']/report['generation_seconds']
 report['peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
 report['peak_reserved_gib']=torch.cuda.max_memory_reserved()/1024**3
 free,total=torch.cuda.mem_get_info();report['device_used_gib_after_generation']=(total-free)/1024**3
 report['ok']=bool(report['output'].strip())
 print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
except Exception as exc:
 report['error']=str(exc);report['traceback']=traceback.format_exc();raise
finally:
 output.write_text(json.dumps(report,ensure_ascii=False,indent=2))
