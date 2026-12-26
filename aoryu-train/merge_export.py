#!/usr/bin/env python3
"""Merge LoRA adapter e tenta exportar para GGUF.

Uso:
  python merge_export.py --base HuggingFaceTB/SmolVLM-500M-Instruct --adapter runs/aoryu-vlm-500m-v0.1/adapter --out exports/aoryu-vlm-500m-merged
"""
import argparse
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--out', required=True)
    args=ap.parse_args()
    from transformers import AutoTokenizer, AutoProcessor
    from peft import PeftModel
    import torch
    is_vision = 'vlm' in args.base.lower() or 'vision' in args.base.lower() or 'smolvlm' in args.base.lower()
    if is_vision:
        try:
            from transformers import AutoModelForImageTextToText as ModelCls
        except Exception:
            from transformers import AutoModelForCausalLM as ModelCls
        processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
        tok = processor.tokenizer if hasattr(processor,'tokenizer') else AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    else:
        from transformers import AutoModelForCausalLM as ModelCls
        tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
        processor = None
    print('Loading base...')
    model = ModelCls.from_pretrained(args.base, trust_remote_code=True, torch_dtype=torch.float16)
    print('Loading adapter...')
    model = PeftModel.from_pretrained(model, args.adapter)
    print('Merging...')
    model = model.merge_and_unload()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    if processor: processor.save_pretrained(out)
    print(f'Merged model salvo em: {out}')
    print('Para GGUF (motor nativo Aoryu, sem llama.cpp):')
    print(f'  python convert_llama_min.py {out} --outfile <nome>-f16.gguf')
    print(f'  aoryu engine quantize <nome>-f16.gguf <nome>-q4_k_m.gguf --type q4_k_m')
if __name__=='__main__':
    main()
