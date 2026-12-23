"""Create tiny deterministic inspection fixtures, not trained/executable models.

The Hugging Face bundle needs only Python's standard library. Add --gguf to
write a real mixed F32/Q8_0 GGUF file using the optional gguf package.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def safetensors(path, tensors):
    header = {'__metadata__': {'format': 'pt', 'description': 'MLMonitor synthetic inspection fixture'}}
    payload = bytearray()
    for name, shape, values in tensors:
        raw = struct.pack('<' + 'f' * len(values), *values)
        start = len(payload)
        payload.extend(raw)
        header[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [start, len(payload)]}
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * ((-len(encoded)) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


def hugging_face(output):
    directory = output / 'tiny-hf'
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        'model_type': 'llama', 'architectures': ['LlamaForCausalLM'],
        'hidden_size': 8, 'intermediate_size': 16, 'num_hidden_layers': 1,
        'num_attention_heads': 2, 'num_key_value_heads': 1, 'vocab_size': 4,
        'max_position_embeddings': 32, 'tie_word_embeddings': True,
        'torch_dtype': 'float32',
    }
    first, second = 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'
    safetensors(directory / first, [('model.embed_tokens.weight', [4, 8], [i / 32 for i in range(32)])])
    safetensors(directory / second, [('model.norm.weight', [8], [1.0] * 8)])
    index = {'metadata': {'total_size': 160}, 'weight_map': {'model.embed_tokens.weight': first, 'model.norm.weight': second}}
    (directory / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    (directory / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    print(f'{directory}: 2 shards, 40 tensor elements, 160 weight bytes (synthetic metadata fixture)')


def gguf_file(output):
    try:
        import gguf
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install the GGUF extra first: python -m pip install -e './analyzer[gguf]'") from exc
    path = output / 'tiny-quantized.gguf'
    writer = gguf.GGUFWriter(str(path), 'llama')
    writer.add_name('MLMonitor synthetic mixed-quantization fixture')
    writer.add_block_count(1)
    writer.add_embedding_length(3)
    writer.add_context_length(32)
    writer.add_tensor('token_embd.weight', np.arange(6, dtype=np.float32).reshape(2, 3))
    # A Q8_0 block stores 32 logical elements in 34 bytes: scale + quantized data.
    writer.add_tensor('blk.0.attn_q.weight', np.zeros((1, 34), dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f'{path}: F32 + Q8_0, 38 tensor elements, 58 stored weight bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'generated')
    parser.add_argument('--gguf', action='store_true', help='Also generate a GGUF fixture (requires gguf + NumPy)')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hugging_face(args.output_dir)
    if args.gguf:
        gguf_file(args.output_dir)


if __name__ == '__main__':
    main()
