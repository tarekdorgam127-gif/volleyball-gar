"""
Benchmark Latency & Computational Profile for All GAR Baselines (B1 -> B8)
Measures inference latency using torch.cuda.synchronize() over 100 iterations
following industry-standard Senior ML benchmarking protocols.
"""

import sys
import time
import json
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.b1_classifier import B1Classifier
from src.models.b3_person_classifier import B3PersonClassifier
from src.models.b4_scene_lstm import B4SceneLSTM
from src.models.b5_player_lstm import B5HierarchicalModel
from src.models.b7_hierarchical_lstm import B7HierarchicalModel
from src.models.b8_team_hierarchical_lstm import B8TeamHierarchicalModel


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def benchmark_model(model_name: str, model: torch.nn.Module, input_generator, num_iterations: int = 100, warmup: int = 10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    
    # 1. Warm-up runs (strictly excluded from metrics to eliminate cache/JIT artifacts)
    with torch.no_grad():
        for _ in range(warmup):
            inputs, kwargs, batch_size = input_generator(device)
            if isinstance(inputs, list):
                _ = model(inputs, **kwargs)
            else:
                _ = model(inputs, **kwargs)
            if device.type == "cuda":
                torch.cuda.synchronize()
                
    # 2. Timed benchmarking runs with CUDA synchronization
    latencies_ms = []
    with torch.no_grad():
        for _ in range(num_iterations):
            inputs, kwargs, batch_size = input_generator(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            if isinstance(inputs, list):
                _ = model(inputs, **kwargs)
            else:
                _ = model(inputs, **kwargs)
                
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            
    latencies_ms = np.array(latencies_ms)
    mean_batch_ms = float(np.mean(latencies_ms))
    std_batch_ms = float(np.std(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    p99_ms = float(np.percentile(latencies_ms, 99))
    
    per_sample_ms = mean_batch_ms / batch_size
    throughput_fps = (1000.0 / per_sample_ms)
    
    total_params, trainable_params = count_parameters(model)
    
    result = {
        "model": model_name,
        "device": f"{device.type}:{torch.cuda.get_device_name(0)}" if device.type == "cuda" else "cpu",
        "batch_size": batch_size,
        "warmup_runs": warmup,
        "measured_runs": num_iterations,
        "mean_batch_latency_ms": round(mean_batch_ms, 2),
        "std_batch_latency_ms": round(std_batch_ms, 2),
        "p50_batch_latency_ms": round(p50_ms, 2),
        "p95_batch_latency_ms": round(p95_ms, 2),
        "p99_batch_latency_ms": round(p99_ms, 2),
        "per_sample_latency_ms": round(per_sample_ms, 3),
        "throughput_samples_per_sec": round(throughput_fps, 1),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    }
    return result


def main():
    print("=" * 70)
    print("  VOLLEYBALL GAR — COMPREHENSIVE LATENCY BENCHMARK SUITE")
    print("  Protocol: 10 warmup batches excluded | 100 timed batches with torch.cuda.synchronize()")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})\n")
    
    results = {}
    
    # 1. B1 (ResNet-50 Full Frame Classifier) - Batch size 16 (full 224x224 keyframe scenes)
    print("Benchmarking B1 (ResNet-50 Static Scene) ...")
    b1_model = B1Classifier(num_classes=8, pretrained=False)
    def gen_b1(dev):
        return torch.randn(16, 3, 224, 224, device=dev), {}, 16
    results["B1"] = benchmark_model("B1 (ResNet-50 Static Scene)", b1_model, gen_b1)
    print(f"  → Batch: {results['B1']['mean_batch_latency_ms']} ms | Per-Frame: {results['B1']['per_sample_latency_ms']} ms | {results['B1']['throughput_samples_per_sec']} FPS")

    # 2. B3 (ResNet-50 Person Action Classifier) - Batch size 32 player crops (224x224)
    print("Benchmarking B3 (ResNet-50 Person Classifier) ...")
    b3_model = B3PersonClassifier(num_actions=9, pretrained=False)
    def gen_b3(dev):
        return torch.randn(32, 3, 224, 224, device=dev), {}, 32
    results["B3"] = benchmark_model("B3 (Person Crop Classifier)", b3_model, gen_b3)
    print(f"  → Batch: {results['B3']['mean_batch_latency_ms']} ms | Per-Crop: {results['B3']['per_sample_latency_ms']} ms | {results['B3']['throughput_samples_per_sec']} Crops/sec")

    # 3. B4 (Scene-Level LSTM) - Batch size 32 of T=9 frame features (2048-d)
    print("Benchmarking B4 (Scene Temporal LSTM) ...")
    b4_model = B4SceneLSTM(in_dim=2048, hidden_dim=256, num_classes=8)
    def gen_b4(dev):
        return torch.randn(32, 9, 2048, device=dev), {}, 32
    results["B4"] = benchmark_model("B4 (Scene Temporal LSTM)", b4_model, gen_b4)
    print(f"  → Batch: {results['B4']['mean_batch_latency_ms']} ms | Per-Clip: {results['B4']['per_sample_latency_ms']} ms | {results['B4']['throughput_samples_per_sec']} Clips/sec")

    # 4. B5 (Player-Level Temporal LSTM) - Batch size 32 of clips (12 players, T=9, 2061-d)
    print("Benchmarking B5 (Player Temporal LSTM + Court-Aware Pool) ...")
    b5_model = B5HierarchicalModel(in_dim=2061, lstm_hidden=128, num_classes=8)
    def gen_b5(dev):
        clips = [torch.randn(12, 9, 2061, device=dev) for _ in range(32)]
        cxs = [torch.rand(12, device=dev) for _ in range(32)]
        return clips, {"batch_cxs": cxs}, 32
    results["B5"] = benchmark_model("B5 (Player Temporal LSTM)", b5_model, gen_b5)
    print(f"  → Batch: {results['B5']['mean_batch_latency_ms']} ms | Per-Clip: {results['B5']['per_sample_latency_ms']} ms | {results['B5']['throughput_samples_per_sec']} Clips/sec")

    # 5. B7 (Hierarchical Deep Temporal Model) - Batch size 32 of clips (12 players, T=16, 2061-d)
    print("Benchmarking B7 (Hierarchical LSTM - Global Pool) ...")
    b7_model = B7HierarchicalModel(in_dim=2061, person_hidden=128, scene_hidden=128, num_classes=8)
    def gen_b7(dev):
        clips = [torch.randn(12, 16, 2061, device=dev) for _ in range(32)]
        return clips, {}, 32
    results["B7"] = benchmark_model("B7 (Global Hierarchical LSTM)", b7_model, gen_b7)
    print(f"  → Batch: {results['B7']['mean_batch_latency_ms']} ms | Per-Clip: {results['B7']['per_sample_latency_ms']} ms | {results['B7']['throughput_samples_per_sec']} Clips/sec")

    # 6. B8 (Team-Wise Hierarchical Deep Temporal Model) - Batch size 32 of clips (12 players, T=16, 2061-d)
    print("Benchmarking B8 (Team-Wise Hierarchical LSTM) ...")
    b8_model = B8TeamHierarchicalModel(in_dim=2061, person_hidden=128, scene_hidden=128, num_classes=8)
    def gen_b8(dev):
        clips = [torch.randn(12, 16, 2061, device=dev) for _ in range(32)]
        cxs = [torch.rand(12, device=dev) for _ in range(32)]
        return clips, {"batch_cxs": cxs}, 32
    results["B8"] = benchmark_model("B8 (Team-Wise Hierarchical LSTM)", b8_model, gen_b8)
    print(f"  → Batch: {results['B8']['mean_batch_latency_ms']} ms | Per-Clip: {results['B8']['per_sample_latency_ms']} ms | {results['B8']['throughput_samples_per_sec']} Clips/sec")

    # Save to outputs/statistics
    out_file = PROJECT_ROOT / "outputs/statistics/latency_benchmarks.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ All latency benchmarks successfully saved to: {out_file}")


if __name__ == "__main__":
    main()
