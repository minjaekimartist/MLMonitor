import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mlmonitor.common import AnalysisError
from mlmonitor.huggingface import analyze_huggingface, inspect_huggingface
from mlmonitor.gguf_format import analyze_gguf


def write_safetensors(path, tensors):
    header, payload = {}, bytearray()
    for name, (shape, values) in tensors.items():
        raw = struct.pack('<' + 'f' * len(values), *values)
        start = len(payload)
        payload.extend(raw)
        header[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [start, len(payload)]}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


class HuggingFaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'config.json').write_text(json.dumps({'model_type': 'llama', 'architectures': ['LlamaForCausalLM'], 'hidden_size': 3, 'num_hidden_layers': 1, 'num_attention_heads': 1, 'vocab_size': 2}))
        self.first = 'model-00001-of-00002.safetensors'
        self.second = 'model-00002-of-00002.safetensors'
        write_safetensors(self.root / self.first, {'model.embed_tokens.weight': ([2, 3], [1, 2, 3, 4, 5, 6])})
        write_safetensors(self.root / self.second, {'model.norm.weight': ([3], [7, 8, 9])})
        self.index = self.root / 'model.safetensors.index.json'
        self.weight_map = {'model.embed_tokens.weight': self.first, 'model.norm.weight': self.second}
        self.write_index()

    def tearDown(self):
        self.temp.cleanup()

    def write_index(self):
        self.index.write_text(json.dumps({'metadata': {'total_size': 36}, 'weight_map': self.weight_map}))

    def test_sharded_bundle_metadata_and_cross_shard_rows(self):
        result = analyze_huggingface(self.root)
        self.assertEqual(result['summary']['parameters'], 9)
        self.assertEqual(result['summary']['weightBytes'], 36)
        self.assertEqual(result['model']['metadata']['model_type'], 'llama')
        self.assertEqual(result['nodes'][0]['attributes']['model_config']['hidden_size'], 3)
        self.assertFalse(result['capabilities']['graphAvailable'])
        self.assertFalse(result['capabilities']['profiling'])
        self.assertEqual(result['edges'], [])
        self.assertEqual(result['model']['fileSizeBytes'], sum(p.stat().st_size for p in self.root.iterdir()))
        row = inspect_huggingface(self.index, 'tensor-0', 1)
        self.assertEqual(row['weights']['sample'], [4.0, 5.0, 6.0])
        norm = inspect_huggingface(self.root / 'config.json', 'tensor-1', 2)
        self.assertEqual(norm['nodeId'], 'tensor-1')
        self.assertEqual(norm['weights']['sample'], [9.0])
        self.assertIn(self.second, norm['notes'][0])

    def test_direct_config_index_and_single_file(self):
        self.assertEqual(analyze_huggingface(self.index)['summary']['parameters'], 9)
        self.assertEqual(analyze_huggingface(self.root / 'config.json')['summary']['parameters'], 9)
        self.index.unlink()
        (self.root / self.second).unlink()
        (self.root / self.first).rename(self.root / 'model.safetensors')
        self.assertEqual(analyze_huggingface(self.root)['summary']['parameters'], 6)

    def test_index_must_match_payload_tensors(self):
        self.weight_map['missing.weight'] = self.first
        self.write_index()
        with self.assertRaisesRegex(AnalysisError, 'missing tensor'):
            analyze_huggingface(self.root)
        self.weight_map = {'model.embed_tokens.weight': self.second, 'model.norm.weight': self.first}
        self.write_index()
        with self.assertRaisesRegex(AnalysisError, 'disagrees'):
            analyze_huggingface(self.root)

    def test_missing_or_outside_shards_are_rejected(self):
        for bad in ['missing.safetensors', '../outside.safetensors', '/absolute.safetensors', 'C:\\outside.safetensors']:
            self.weight_map['model.embed_tokens.weight'] = bad
            self.write_index()
            with self.assertRaises(AnalysisError):
                analyze_huggingface(self.root)

    def test_duplicate_tensors_and_ambiguous_unindexed_files(self):
        write_safetensors(self.root / self.second, {'model.embed_tokens.weight': ([1], [1])})
        with self.assertRaisesRegex(AnalysisError, 'Duplicate tensor'):
            analyze_huggingface(self.root)
        self.index.unlink()
        with self.assertRaisesRegex(AnalysisError, 'shard index'):
            analyze_huggingface(self.root)

    def test_config_and_index_json_validation(self):
        (self.root / 'config.json').write_text('{"hidden_size":NaN}')
        with self.assertRaisesRegex(AnalysisError, 'numeric constant'):
            analyze_huggingface(self.root)
        (self.root / 'config.json').write_text('{}')
        self.index.write_text('{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')
        with self.assertRaisesRegex(AnalysisError, 'Duplicate JSON key'):
            analyze_huggingface(self.root)

    def test_symlink_outside_bundle_is_rejected(self):
        with tempfile.TemporaryDirectory() as other:
            external = Path(other) / 'weights.safetensors'
            write_safetensors(external, {'model.embed_tokens.weight': ([1], [1])})
            target = self.root / self.first
            target.unlink()
            try:
                target.symlink_to(external)
            except OSError:
                self.skipTest('Symlinks unavailable')
            with self.assertRaisesRegex(AnalysisError, 'within'):
                analyze_huggingface(self.root)


class GGUFBaseTests(unittest.TestCase):
    def test_header_and_missing_dependency_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.gguf'
            path.write_bytes(b'not GGUF')
            with self.assertRaisesRegex(AnalysisError, 'header'):
                analyze_gguf(path)
            path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, 0))
            with patch('mlmonitor.gguf_format.dependency', side_effect=AnalysisError('Install the gguf extra')):
                with self.assertRaisesRegex(AnalysisError, 'gguf extra'):
                    analyze_gguf(path)
            path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 1_000_001, 0))
            with self.assertRaisesRegex(AnalysisError, 'inspection limit'):
                analyze_gguf(path)


@unittest.skipUnless(importlib.util.find_spec('gguf'), 'optional GGUF package not installed')
class GGUFIntegrationTests(unittest.TestCase):
    def test_actual_float_and_quantized_storage_and_architecture(self):
        import gguf
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'tiny.gguf'
            writer = gguf.GGUFWriter(str(path), 'llama')
            writer.add_name('MLMonitor tiny GGUF')
            writer.add_block_count(1)
            writer.add_embedding_length(3)
            writer.add_context_length(32)
            writer.add_uint16('split.count', 2)
            writer.add_tensor('token_embd.weight', np.arange(6, dtype=np.float32).reshape(2, 3))
            writer.add_tensor('blk.0.attn_q.weight', np.zeros((1, 34), dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            result = analyze_gguf(path)
            self.assertEqual(result['summary']['parameters'], 38)
            self.assertEqual(result['summary']['weightBytes'], 58)
            self.assertEqual(result['summary']['dtypes'], ['F32', 'Q8_0'])
            self.assertEqual(result['model']['metadata']['general.architecture'], 'llama')
            self.assertEqual(result['model']['metadata']['llama.block_count'], 1)
            self.assertEqual(result['nodes'][0]['outputShapes'], [[3, 2]])
            self.assertFalse(result['capabilities']['graphAvailable'])
            self.assertFalse(result['capabilities']['neuronInspection'])
            self.assertTrue(any('selected file' in warning for warning in result['warnings']))
            path.write_bytes(path.read_bytes()[:-40])
            with self.assertRaises(AnalysisError):
                analyze_gguf(path)


if __name__ == '__main__':
    unittest.main()
