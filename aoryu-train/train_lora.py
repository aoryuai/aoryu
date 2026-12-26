#!/usr/bin/env python3
"""Treino LoRA/SFT para modelo Aoryu (texto + visão quando suportado).

Uso:
  python train_lora.py --config train.toml --dry-run
  python train_lora.py --config train.toml --max-steps 20
"""
import argparse, json
from pathlib import Path

def load_jsonl(path):
    rows=[]
    with open(path,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line: rows.append(json.loads(line))
    return rows

def load_cfg(path):
    try:
        import tomllib
    except Exception:
        import tomli as tomllib
    return tomllib.loads(Path(path).read_text(encoding='utf-8'))

def msg_to_text(content):
    if isinstance(content, str): return content
    if isinstance(content, list):
        return " ".join([c.get('text','') for c in content if isinstance(c,dict) and c.get('type')=='text']).strip()
    return str(content)

def format_sample(sample, tokenizer):
    msgs = []
    for m in sample.get('messages', []):
        msgs.append({'role': m.get('role','user'), 'content': msg_to_text(m.get('content',''))})
    # Se o modelo tiver chat template, use; senão fallback simples.
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception:
        parts=[]
        for m in msgs:
            parts.append(f"<|{m['role']}|>\n{m['content']}")
        return "\n".join(parts)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config', default='train.toml')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--max-steps', type=int, default=30, help='Passos de treino (demo rápida)')
    args=ap.parse_args()
    cfg = load_cfg(args.config)
    base_model = cfg.get('model',{}).get('base_model','HuggingFaceTB/SmolVLM-256M-Instruct')
    out_name = cfg.get('model',{}).get('output_name','aoryu-llm-v0.1')
    data_path = cfg.get('data',{}).get('train_file','datasets/aoryu-sft-starter.jsonl')
    rows = load_jsonl(data_path)
    print(f'Base: {base_model}')
    print(f'Dataset: {data_path} ({len(rows)} amostras)')
    print(f'Output: runs/{out_name}')

    if args.dry_run:
        print('Dry-run OK.')
        print('Amostra 0 roles:', [m.get('role') for m in rows[0].get('messages',[])])
        return

    import torch
    from datasets import Dataset
    from transformers import AutoProcessor, AutoTokenizer, TrainingArguments
    try:
        from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
    except Exception:
        try:
            from transformers import AutoModelForVision2Seq
        except Exception:
            AutoModelForVision2Seq = None
    try:
        from transformers import AutoModelForCausalLM
    except Exception:
        AutoModelForCausalLM = None
    from peft import LoraConfig, get_peft_model
    from trl import SFTTrainer, SFTConfig

    qlora = bool(cfg.get('training',{}).get('qlora', False))
    is_vision = bool(cfg.get('capabilities',{}).get('vision', False)) or 'vlm' in base_model.lower() or 'vision' in base_model.lower() or 'smolvlm' in base_model.lower()
    print(f'Vision mode: {is_vision}')
    print(f'CUDA: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})')

    if is_vision:
        processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        tokenizer = processor.tokenizer if hasattr(processor,'tokenizer') else AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        ModelCls = AutoModelForVision2Seq or AutoModelForCausalLM
        model = ModelCls.from_pretrained(
            base_model, trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        processor = None
        qlora = bool(cfg.get('training',{}).get('qlora', False))
        if qlora:
            from transformers import BitsAndBytesConfig
            bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                         bnb_4bit_compute_dtype=torch.float16,
                                         bnb_4bit_use_double_quant=True)
            print('QLoRA 4-bit (NF4 + double quant) carregando base...')
            model = AutoModelForCausalLM.from_pretrained(
                base_model, trust_remote_code=True,
                quantization_config=bnb_cfg,
                attn_implementation='sdpa',
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                base_model, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                attn_implementation='sdpa',
            )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Formata dataset como texto (SFT). Imagens: nesta fase, o texto inclui o prompt;
    # o pipeline de visão completo entra na fase C (encoder+collator multimodal).
    texts = [format_sample(r, tokenizer) for r in rows]
    ds = Dataset.from_dict({'text': texts})

    _tr = cfg.get('training', {})
    _r = int(_tr.get('lora_r', 8))
    _alpha = int(_tr.get('lora_alpha', _r * 2))
    lora = LoraConfig(r=_r, lora_alpha=_alpha, lora_dropout=float(_tr.get('lora_dropout', 0.05)), bias='none', task_type='CAUSAL_LM',
                       target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    grad_ckpt = bool(_tr.get('gradient_checkpointing', False))
    if qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if grad_ckpt:
        model.config.use_cache = False
        model.enable_input_require_grads()

    out_dir = Path('runs') / out_name
    sft_cfg = SFTConfig(
        output_dir=str(out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=int(cfg.get('training',{}).get('batch_size',1)),
        gradient_accumulation_steps=int(cfg.get('training',{}).get('grad_accum',4)),
        learning_rate=float(cfg.get('training',{}).get('lr',2e-4)),
        logging_steps=1,
        save_steps=int(cfg.get('training',{}).get('save_steps', args.max_steps)),
        report_to=[],
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={'use_reentrant': False} if grad_ckpt else None,
        dataset_text_field='text',
        max_length=int(cfg.get('training',{}).get('max_seq_len',1024)),
    )
    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=ds, processing_class=tokenizer)
    trainer.train()
    trainer.save_model(str(out_dir / 'adapter'))
    tokenizer.save_pretrained(str(out_dir / 'tokenizer'))
    print(f'\nTreino concluído. Adapter salvo em: {out_dir / "adapter"}')
    print('Proximo (motor nativo Aoryu, sem llama.cpp/Strata):')
    print(f'  1) python merge_export.py --base {base_model} --adapter runs/{out_name}/adapter --out exports/{out_name}-merged')
    print(f'  2) python convert_llama_min.py exports/{out_name}-merged --outfile exports/{out_name}-f16.gguf')
    print(f'  3) aoryu engine quantize exports/{out_name}-f16.gguf exports/{out_name}-q4_k_m.gguf --type q4_k_m')

if __name__=='__main__':
    main()
