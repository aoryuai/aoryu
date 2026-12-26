
# Minimal Llama HF->GGUF converter (F16) for Aoryu exports.
import argparse, json, os
from pathlib import Path
import numpy as np
import torch
from gguf import GGUFWriter

def load_hf(dir):
    from safetensors.torch import load_file
    st={}
    for p in sorted(Path(dir).glob('*.safetensors')):
        st.update(load_file(str(p), device='cpu'))
    if not st:
        # pytorch_model.bin fallback
        for p in sorted(Path(dir).glob('pytorch_model*.bin')):
            st.update(torch.load(str(p), map_location='cpu'))
    return st

def get_cfg(dir):
    return json.loads((Path(dir)/'config.json').read_text(encoding='utf-8'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--outfile', required=True)
    a=ap.parse_args()
    cfg=get_cfg(a.model_dir)
    st=load_hf(a.model_dir)
    arch = cfg.get('model_type','llama')
    hparams = {
        'n_ctx': int(cfg.get('max_position_embeddings',2048)),
        'n_embd': int(cfg['hidden_size']),
        'n_head': int(cfg['num_attention_heads']),
        'n_head_kv': int(cfg.get('num_key_value_heads', cfg['num_attention_heads'])),
        'n_layer': int(cfg['num_hidden_layers']),
        'n_ff': int(cfg['intermediate_size']),
        'n_vocab': int(cfg.get('vocab_size', len(st.get('model.embed_tokens.weight',[])))),
        'rope_freq_base': float(cfg.get('rope_theta',10000.0)),
        'rms_eps': float(cfg.get('rms_norm_eps',1e-5)),
    }
    gguf_arch = 'qwen2' if arch in ('qwen2','qwen2_vl') else 'llama'
    w=GGUFWriter(a.outfile, arch=gguf_arch)
    w.add_name(Path(a.model_dir).name)
    w.add_context_length(hparams['n_ctx'])
    w.add_embedding_length(hparams['n_embd'])
    w.add_block_count(hparams['n_layer'])
    w.add_feed_forward_length(hparams['n_ff'])
    w.add_rope_dimension_count(hparams['n_embd']//hparams['n_head'])
    w.add_head_count(hparams['n_head'])
    w.add_head_count_kv(hparams['n_head_kv'])
    w.add_layer_norm_rms_eps(hparams['rms_eps'])
    w.add_rope_freq_base(hparams['rope_freq_base'])
    w.add_file_type(1) # F16 mostly
    # tokenizer
    tok_path = Path(a.model_dir)/'tokenizer.json'
    if tok_path.exists():
        tok=json.loads(tok_path.read_text(encoding='utf-8'))
        vocab = tok.get('model',{}).get('vocab',{})
        # invert
        tokens = [''] * (max(vocab.values())+1)
        for t,i in vocab.items():
            if i < len(tokens): tokens[i]=t
        # merges
        merges = tok.get('model',{}).get('merges',[])
        merges = [' '.join(m) if isinstance(m,list) else m for m in merges]
        # tokens especiais entram ANTES de gravar a lista (ids >= vocab, ex. <|im_end|>)
        special = tok.get('added_tokens',[])
        for s in special:
            tid=s.get('id'); content=s.get('content','')
            if tid is None: continue
            if tid >= len(tokens):
                tokens.extend(['']*(tid-len(tokens)+1))
            if content and not tokens[tid]:
                tokens[tid]=content
        # completa ate vocab_size do config (embedding tem vocab_size linhas)
        if len(tokens) < hparams['n_vocab']:
            tokens.extend(['']*(hparams['n_vocab']-len(tokens)))
        scores = [0.0]*len(tokens)
        tok_model = 'gpt2' if gguf_arch in ('qwen2',) else 'llama'
        w.add_tokenizer_model(tok_model)
        w.add_token_list(tokens)
        w.add_token_scores(scores)
        w.add_token_types([1]*len(tokens))
        if merges: w.add_token_merges(merges)
        for s in special:
            tid=s.get('id'); content=s.get('content','')
            if content=='<s>': w.add_bos_token_id(tid)
            if content=='</s>': w.add_eos_token_id(tid)
            if content=='<unk>': w.add_unk_token_id(tid)
            if content=='<|im_end|>': w.add_eos_token_id(tid)
            if content=='<|endoftext|>': w.add_bos_token_id(tid)
    # tensors
    mapping = {
        'model.embed_tokens.weight':'token_embd.weight',
        'model.norm.weight':'output_norm.weight',
        'lm_head.weight':'output.weight',
    }
    for i in range(hparams['n_layer']):
        mapping.update({
            f'model.layers.{i}.input_layernorm.weight': f'blk.{i}.attn_norm.weight',
            f'model.layers.{i}.post_attention_layernorm.weight': f'blk.{i}.ffn_norm.weight',
            f'model.layers.{i}.self_attn.q_proj.weight': f'blk.{i}.attn_q.weight',
            f'model.layers.{i}.self_attn.k_proj.weight': f'blk.{i}.attn_k.weight',
            f'model.layers.{i}.self_attn.v_proj.weight': f'blk.{i}.attn_v.weight',
            f'model.layers.{i}.self_attn.q_proj.bias': f'blk.{i}.attn_q.bias',
            f'model.layers.{i}.self_attn.k_proj.bias': f'blk.{i}.attn_k.bias',
            f'model.layers.{i}.self_attn.v_proj.bias': f'blk.{i}.attn_v.bias',
            f'model.layers.{i}.self_attn.o_proj.weight': f'blk.{i}.attn_output.weight',
            f'model.layers.{i}.mlp.gate_proj.weight': f'blk.{i}.ffn_gate.weight',
            f'model.layers.{i}.mlp.up_proj.weight': f'blk.{i}.ffn_up.weight',
            f'model.layers.{i}.mlp.down_proj.weight': f'blk.{i}.ffn_down.weight',
        })
    for k,v in st.items():
        name = mapping.get(k)
        if not name: 
            print('skip',k); continue
        arr=v.detach().cpu().to(torch.float32).numpy()
        # norms/biases 1D stay f32; weights 2D can be f16
        if arr.ndim == 1:
            arr = arr.astype(np.float32)
        else:
            arr = arr.astype(np.float16)
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print('ok', a.outfile)
if __name__=='__main__': main()
