from pathlib import Path

from .common import node_template, report


def demo():
    def weight(name, shape):
        from math import prod
        return {'name': name, 'shape': shape, 'dtype': 'float32', 'parameters': prod(shape), 'bytes': prod(shape) * 4}
    w1, b1 = weight('encoder.weight', [784, 128]), weight('encoder.bias', [128])
    w2, b2 = weight('classifier.weight', [128, 10]), weight('classifier.bias', [10])
    nodes = [
        node_template('node-0', 'encoder / dense', 'Gemm', ['image', 'encoder.weight', 'encoder.bias'], ['hidden'], [[1, 784], [784, 128], [128]], [[1, 128]], [w1, b1], {'alpha': 1, 'beta': 1, 'transB': 0}, 784 * 128, 128 * 4),
        node_template('node-1', 'encoder / activation', 'Relu', ['hidden'], ['features'], [[1, 128]], [[1, 128]], macs=0, activation=128 * 4),
        node_template('node-2', 'classifier / dense', 'Gemm', ['features', 'classifier.weight', 'classifier.bias'], ['logits'], [[1, 128], [128, 10], [10]], [[1, 10]], [w2, b2], {'alpha': 1, 'beta': 1, 'transB': 0}, 128 * 10, 10 * 4),
        node_template('node-3', 'classifier / probabilities', 'Softmax', ['logits'], ['probabilities'], [[1, 10]], [[1, 10]], attributes={'axis': 1}, macs=0, activation=10 * 4),
    ]
    result = report(Path('__demo__'), 'Demo · ONNX architecture', nodes, [{'name': 'image', 'shape': [1, 784], 'dtype': 'float32'}], [{'name': 'probabilities', 'shape': [1, 10], 'dtype': 'float32'}], [{'source': f'node-{i}', 'target': f'node-{i+1}', 'tensor': ['hidden', 'features', 'logits'][i]} for i in range(3)], ['Illustrative 784 → 128 → 10 classifier. Structure and costs are computed from explicit dimensions; no trained artifact is loaded and no runtime results are fabricated.'], [w1, b1, w2, b2], 'ML Monitor', 'An interactive sample to explore structure, arithmetic cost, and individual weight vectors.', can_neuron=True)
    result['model']['name'] = 'Digit classifier'
    result['model']['fileSizeBytes'] = result['summary']['weightBytes']
    result['capabilities']['reason'] = 'Demonstration only. Open a real ONNX model to benchmark runtime providers.'
    return result
