"""Local Hugging Face safetensors bundles, without Transformers or remote code."""
from __future__ import annotations

import json
from pathlib import Path

from .common import AnalysisError, checked_path, node_template, report

MAX_JSON_BYTES = 16 * 1024 * 1024
CONFIG_KEYS = (
    'model_type', 'architectures', 'hidden_size', 'intermediate_size',
    'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
    'head_dim', 'vocab_size', 'max_position_embeddings', 'torch_dtype',
    'dtype', 'tie_word_embeddings', 'hidden_act', 'rope_theta',
    'num_experts_per_tok', 'num_local_experts', 'n_layer', 'n_head', 'n_embd',
)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnalysisError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _json(path):
    if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise AnalysisError(f'Missing or oversized JSON metadata: {path.name} (limit 16 MiB).')
    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique, parse_constant=lambda token: (_ for _ in ()).throw(AnalysisError(f'Invalid JSON numeric constant: {token}')))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnalysisError(f'Invalid JSON metadata in {path.name}.') from exc
    if not isinstance(value, dict):
        raise AnalysisError(f'{path.name} must contain a JSON object.')
    return value


def _within(root, name):
    if not isinstance(name, str) or not name or '\\' in name:
        raise AnalysisError('Shard paths must be relative safetensors paths inside the model directory.')
    relative = Path(name)
    target = (root / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not target.is_relative_to(root.resolve()):
        raise AnalysisError('Shard paths must stay within the model directory.')
    if relative.suffix.lower() != '.safetensors' or not target.is_file():
        raise AnalysisError(f'Missing safetensors shard: {name}')
    return target


def bundle(value):
    """Return validated tensor metadata plus locations, never tensor payloads."""
    from .formats import safetensors_header
    path = checked_path(value)
    root = path if path.is_dir() else path.parent
    index_path = None
    if path.is_file() and path.name.endswith('.safetensors.index.json'):
        index_path = path
    elif path.is_file() and path.name != 'config.json':
        raise AnalysisError('Select a Hugging Face directory, config.json, or *.safetensors.index.json.')
    else:
        canonical = root / 'model.safetensors.index.json'
        candidates = sorted(root.glob('*.safetensors.index.json'))
        if canonical.is_file():
            index_path = canonical
        elif len(candidates) == 1:
            index_path = candidates[0]
        elif len(candidates) > 1:
            raise AnalysisError('Multiple shard indexes found. Open the intended *.safetensors.index.json explicitly.')
    config_path = root / 'config.json'
    if config_path.exists() and not config_path.resolve().is_relative_to(root.resolve()):
        raise AnalysisError('config.json must stay within the model directory.')
    config = _json(config_path) if config_path.exists() else {}
    warnings = []
    if not config:
        warnings.append('No config.json is available; architecture configuration is unknown.')
    expected = None
    if index_path:
        if not index_path.resolve().is_relative_to(root.resolve()):
            raise AnalysisError('The shard index must stay within the model directory.')
        index = _json(index_path)
        expected = index.get('weight_map')
        if not isinstance(expected, dict) or not expected:
            raise AnalysisError('Hugging Face shard index must contain a nonempty weight_map object.')
        if any(not isinstance(name, str) or not name for name in expected):
            raise AnalysisError('The shard index contains an invalid tensor name.')
        if any(not isinstance(shard, str) for shard in expected.values()):
            raise AnalysisError('The shard index maps tensor names to safetensors shard filenames.')
        shard_names = sorted(set(expected.values()))
    elif (root / 'model.safetensors').is_file():
        shard_names = ['model.safetensors']
        if len(list(root.glob('*.safetensors'))) > 1:
            warnings.append('Inspected canonical model.safetensors; other unindexed safetensors files were not combined.')
    else:
        candidates = sorted(root.glob('*.safetensors'))
        if not candidates:
            raise AnalysisError('No safetensors weights found. Save the Hugging Face model with safe_serialization=True; pickle .bin bundles are not loaded.')
        if len(candidates) > 1:
            raise AnalysisError('Multiple safetensors files need a shard index to distinguish shards from alternative models.')
        shard_names = [candidates[0].name]
    records, seen = [], set()
    files = []
    for shard_name in shard_names:
        shard = _within(root, shard_name)
        _, weights, _ = safetensors_header(shard)
        files.append(shard)
        for local_index, weight in enumerate(weights):
            name = weight['name']
            if name in seen:
                raise AnalysisError(f'Duplicate tensor across shards: {name}')
            if expected is not None and expected.get(name) != shard_name:
                raise AnalysisError(f'Shard index disagrees with tensor {name} in {shard_name}.')
            seen.add(name)
            records.append({'weight': weight, 'shard': shard, 'shardName': shard_name, 'localIndex': local_index})
    if expected is not None and set(expected) != seen:
        missing = sorted(set(expected) - seen)
        raise AnalysisError(f'Shard index references missing tensor(s): {", ".join(missing[:5])}')
    if not records:
        raise AnalysisError('Hugging Face safetensors bundle contains no tensors.')
    return path, root, config, records, files, index_path, warnings


def architecture_metadata(config):
    result = {}
    for key in CONFIG_KEYS:
        value = config.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if key in config:
                result[key] = value[:512] if isinstance(value, str) else value
        elif isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) for item in value):
            result[key] = [item[:256] if isinstance(item, str) else item for item in value[:32]]
    return result


def analyze_huggingface(value):
    path, root, config, records, files, index_path, warnings = bundle(value)
    metadata = architecture_metadata(config)
    nodes = []
    for i, record in enumerate(records):
        weight = record['weight']
        attrs = {'shard': record['shardName'], 'tensorGroup': weight['name'].rsplit('.', 1)[0]}
        if i == 0 and metadata:
            attrs['model_config'] = metadata
        nodes.append(node_template(f'tensor-{i}', weight['name'], 'Parameter', outputs=[weight['name']], output_shapes=[weight['shape']], weights=[weight], attributes=attrs))
    warnings.extend([
        'Hugging Face configuration and tensor names describe stored metadata, not a recovered forward graph. Export ONNX for operation connectivity and CUDA/ROCm profiling.',
        'Stored tensor elements are counted once by name across shards. Tied or omitted weights, quantization buffers, and mixture-of-experts routing can make trainable or active parameter counts different.',
        'Inspection is local and metadata-only: Transformers, tokenizers, custom Python modules, and remote code are not loaded.',
    ])
    description = f'Local Hugging Face safetensors bundle; {len(files)} shard(s).'
    if metadata:
        description += ' Architecture configuration: ' + json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    # Avoid recursively walking an entire repository just to total selected artifacts.
    result = report(index_path or files[0], 'Hugging Face', nodes, [], [], [], warnings, [r['weight'] for r in records], description=description, can_neuron=True)
    included = files + ([index_path] if index_path else []) + ([root / 'config.json'] if (root / 'config.json').is_file() else [])
    result['model'].update(name=path.name, path=str(path), fileSizeBytes=sum(p.stat().st_size for p in set(included)))
    result['model']['metadata'] = metadata
    result['capabilities'].update(graphAvailable=False, profiling=False, reason='This Hugging Face bundle contains weights and configuration, not an executable forward graph. Export ONNX for graph inspection and accelerator profiling.')
    result['warnings'] = [w for w in result['warnings'] if not w.startswith('Activation bytes sum') and not w.startswith('MAC estimate is partial')]
    if metadata:
        result['insights'].insert(0, {'severity': 'info', 'title': 'Architecture configuration', 'detail': json.dumps(metadata, ensure_ascii=False, allow_nan=False)})
    return result


def inspect_huggingface(value, node_id, index):
    from .neurons import _index, safetensors_neuron
    _, _, _, records, _, _, _ = bundle(value)
    position = _index(node_id)
    if not 0 <= position < len(records):
        raise AnalysisError('Selected Hugging Face tensor does not exist.')
    record = records[position]
    result = safetensors_neuron(record['shard'], f"tensor-{record['localIndex']}", index)
    result['nodeId'] = node_id
    result['notes'].insert(0, f"Tensor: {record['weight']['name']}; shard: {record['shardName']}")
    return result
