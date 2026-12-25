export type Shape = Array<number | string | null>;
export interface TensorInfo { name: string; shape: Shape; dtype: string }
export interface WeightInfo extends TensorInfo { parameters: number; bytes: number }
export interface Explanation { summary: string; formula?: string; detail?: string; limitation?: string }
export interface ModelNode {
  id: string; name: string; opType: string; domain?: string;
  inputs: string[]; outputs: string[]; inputShapes: Shape[]; outputShapes: Shape[];
  parameters: number; weightBytes: number; macs: number | null; activationBytes: number | null;
  attributes: Record<string, unknown>; explanation: Explanation; weights?: WeightInfo[];
}
export interface Hardware {
  platform: string; architecture: string; cpu: string; logicalCores: number; memoryBytes: number | null;
  accelerators: Array<{ name: string; kind: string; available: boolean; detail: string }>;
  providers: string[]; notes: string[];
  backends?: Array<{ id: string; label: string; provider: string; available: boolean; detail: string }>;
  devices?: Array<{ id: string; name: string; vendor: string; backend: string; memoryBytes: number | null; driver?: string; source: string }>;
}
export interface Telemetry {
  intervalMs: number; durationMs: number; samples: number; peakRssBytes: number; notes: string[];
  cpuProcessPercent: { mean: number; max: number } | null;
  gpu: { source: string; samples: number; utilizationPercent: { mean: number; max: number } | null; memoryUsedBytes: { max: number } | null } | null;
}
export interface Profile {
  provider: string; iterations: number; warmup: number;
  latencyMs: { mean: number; median: number; p95: number; min: number; max: number };
  throughput: number; inputShapes: Record<string, number[]>;
  nodes: Array<{ name: string; opType: string; provider: string; totalMs: number; calls: number }>;
  notes: string[];
  telemetry?: Telemetry;
  deviceId?: number; allowCpuFallback?: boolean; providerOptions?: Record<string, string>;
  placement?: { requestedProvider: string; observedProviders: string[]; cpuFallback: boolean; verified: boolean };
}
export interface AnalysisReport {
  schemaVersion: '1.0';
  model: { name: string; format: string; path: string; fileSizeBytes: number; producer?: string; description?: string; metadata?: Record<string, unknown> };
  summary: { parameters: number; weightBytes: number; nodeCount: number; estimatedMacs: number | null; activationBytes: number | null; dtypes: string[]; opCounts: Record<string, number> };
  inputs: TensorInfo[]; outputs: TensorInfo[]; nodes: ModelNode[];
  edges: Array<{ source: string; target: string; tensor: string }>;
  warnings: string[]; insights: Array<{ severity: 'info' | 'warning' | 'success'; title: string; detail: string }>;
  hardware: Hardware;
  capabilities: { profiling: boolean; neuronInspection: boolean; reason?: string; graphAvailable?: boolean; profileProviders?: Array<{ provider: string; label: string }> };
  profile?: Profile;
}
export interface NeuronInspection {
  nodeId: string; index: number; label: string; formula: string; interpretation: string;
  weights: { count: number; min: number; max: number; mean: number; std: number; nonzero: number; sample: number[] };
  bias?: number; notes: string[];
}
export interface RunInfo {
  id: string; project: string; name: string; status: 'running' | 'finished' | 'failed' | 'crashed';
  createdAt: number; updatedAt: number; finishedAt: number | null;
}
export type MetricValue = number | 'NaN' | 'Infinity' | '-Infinity';
export interface RunDetail extends RunInfo {
  config: Record<string, unknown>; summary: Record<string, MetricValue>;
  series: Record<string, Array<[number, MetricValue]>>;
}
export interface RunsData { directory: string; total: number; runs: RunInfo[]; details: RunDetail[] }
export type HostMessage =
  | { type: 'report'; report: AnalysisReport; comparison?: AnalysisReport }
  | { type: 'busy'; busy: boolean; message?: string }
  | { type: 'error'; message: string }
  | { type: 'neuron'; result: NeuronInspection }
  | { type: 'navigate'; tab: 'compute' | 'runs' }
  | ({ type: 'runs' } & RunsData)
  | { type: 'settings'; pythonPath: string };
export type WebviewMessage =
  | { type: 'runs'; ids?: string[] }
  | { type: 'installPackage' }
  | { type: 'ready' | 'open' | 'openFolder' | 'demo' | 'compare' | 'clearComparison' | 'export' | 'cancel' | 'settings' }
  | { type: 'profile'; provider: string; iterations: number; shapes: Record<string, number[]>; deviceId?: number; allowCpuFallback?: boolean }
  | { type: 'neuron'; nodeId: string; index: number };
