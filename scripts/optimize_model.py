import torch
import torch.nn as nn
import torch.onnx
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime import InferenceSession
import onnxruntime as ort
import numpy as np
import time
import json
import os

# CONFIG
EMBED_DIM = 384
HIDDEN_DIM = 128  # Match new training script

# 1. Define Model Architecture (Must match training script)
class ImprovedTwoTowerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.user_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 32)
        )
        
        self.item_tower = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 32)
        )
        
        self.interaction = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, user_features, item_features):
        u_vec = self.user_tower(user_features)
        i_vec = self.item_tower(item_features)
        combined = torch.cat([u_vec, i_vec], dim=1)
        score = self.interaction(combined)
        return score.squeeze()

def benchmark_model(session, dummy_user, dummy_item, num_runs=100):
    """Benchmark model latency"""
    latencies = []
    
    for _ in range(num_runs):
        start = time.perf_counter()
        session.run(None, {
            'user_features': dummy_user.numpy(),
            'item_features': dummy_item.numpy()
        })
        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # ms
    
    return {
        "mean_ms": np.mean(latencies),
        "p50_ms": np.percentile(latencies, 50),
        "p95_ms": np.percentile(latencies, 95),
        "p99_ms": np.percentile(latencies, 99),
        "min_ms": np.min(latencies),
        "max_ms": np.max(latencies)
    }

def export_and_quantize():
    print("🚀 Loading Trained Model...")
    model = ImprovedTwoTowerModel(input_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM)
    
    # Try to load best model first, fallback to regular
    model_path = "realtime_recsys_model_best.pth" if os.path.exists("realtime_recsys_model_best.pth") else "realtime_recsys_model.pth"
    
    try:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"✅ Loaded model from {model_path}")
    except FileNotFoundError:
        print("❌ Model file not found! Run 'train_model.py' first.")
        return

    model.eval()

    # Load dummy input for tracing
    try:
        dummy_user, dummy_item = torch.load("dummy_input.pt")
    except FileNotFoundError:
        print("⚠️ Dummy input not found, generating new...")
        dummy_user = torch.randn(1, EMBED_DIM)
        dummy_item = torch.randn(1, EMBED_DIM)

    # 2. EXPORT TO ONNX with Optimization
    onnx_path = "recommender.onnx"
    print(f"📦 Exporting to {onnx_path} with graph optimization...")
    
    torch.onnx.export(
        model,
        (dummy_user, dummy_item),
        onnx_path,
        export_params=True,
        opset_version=14,  # Higher opset for better optimization
        do_constant_folding=True,  # Fold constants for optimization
        input_names=['user_features', 'item_features'],
        output_names=['score'],
        dynamic_axes={
            'user_features': {0: 'batch_size'},
            'item_features': {0: 'batch_size'},
            'score': {0: 'batch_size'}
        }
    )
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model validated")

    # 3. Benchmark Original ONNX
    print("⏱️ Benchmarking original ONNX model...")
    sess_orig = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    bench_orig = benchmark_model(sess_orig, dummy_user, dummy_item)

    # 4. APPLY QUANTIZATION (INT8)
    quantized_path = "recommender.quant.onnx"
    print(f"🤏 Quantizing to INT8 ({quantized_path})...")
    
    quantize_dynamic(
        onnx_path,
        quantized_path,
        weight_type=QuantType.QUInt8  # Reduces weights from Float32 to UInt8
    )

    # 5. Benchmark Quantized Model
    print("⏱️ Benchmarking quantized model...")
    sess_quant = ort.InferenceSession(quantized_path, providers=['CPUExecutionProvider'])
    bench_quant = benchmark_model(sess_quant, dummy_user, dummy_item)

    # 6. COMPARE SIZE AND PERFORMANCE
    orig_size = os.path.getsize(onnx_path) / 1024
    quant_size = os.path.getsize(quantized_path) / 1024
    
    print("\n" + "=" * 60)
    print("✅ OPTIMIZATION SUCCESS!")
    print("=" * 60)
    print(f"\n📦 MODEL SIZE:")
    print(f"  Original Model: {orig_size:.2f} KB")
    print(f"  Quantized Model: {quant_size:.2f} KB")
    print(f"  Size Reduction: {(1 - quant_size/orig_size)*100:.1f}%")
    
    print(f"\n⚡ INFERENCE LATENCY (100 runs):")
    print(f"  Original ONNX:")
    print(f"    Mean: {bench_orig['mean_ms']:.3f}ms | P95: {bench_orig['p95_ms']:.3f}ms | P99: {bench_orig['p99_ms']:.3f}ms")
    print(f"  Quantized ONNX:")
    print(f"    Mean: {bench_quant['mean_ms']:.3f}ms | P95: {bench_quant['p95_ms']:.3f}ms | P99: {bench_quant['p99_ms']:.3f}ms")
    
    speedup = bench_orig['mean_ms'] / bench_quant['mean_ms']
    print(f"  Speedup: {speedup:.2f}x")
    print("=" * 60)
    
    # 7. Save Optimization Report
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "original": {
            "size_kb": orig_size,
            "latency": bench_orig
        },
        "quantized": {
            "size_kb": quant_size,
            "latency": bench_quant
        },
        "improvements": {
            "size_reduction_pct": (1 - quant_size/orig_size) * 100,
            "speedup": speedup
        }
    }
    
    with open("optimization_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print("\n📊 Full report saved to optimization_report.json")

if __name__ == "__main__":
    export_and_quantize()