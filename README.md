# Real-Time Recommendation System with MLOps

A production-ready real-time recommendation system demonstrating modern MLOps practices with streaming feature engineering, ONNX model serving, and comprehensive observability.

## 🎯 Overview

This project implements a complete end-to-end machine learning system for personalized product recommendations using:
- **Real-time feature engineering** with Apache Kafka and Feast
- **Optimized model serving** with ONNX Runtime (INT8 quantization)
- **Production monitoring** with Prometheus and Grafana
- **Async batch inference** for large-scale processing
- **Hybrid recommendation** combining collaborative filtering and deep learning

## 🏗️ Architecture

```
┌─────────────┐    ┌──────────┐    ┌─────────────┐
│   Frontend  │───▶│  FastAPI │───▶│   Kafka     │
│  (Vue.js)   │    │   API    │    │   Topic     │
└─────────────┘    └──────────┘    └─────────────┘
                         │                 │
                         │                 ▼
                         │          ┌─────────────┐
                         │          │  Consumer   │
                         │          │  (Agg)      │
                         │          └─────────────┘
                         │                 │
                         ▼                 ▼
                   ┌─────────────┐  ┌─────────────┐
                   │    ONNX     │  │   Feast     │
                   │   Model     │  │ Feature Stoe│
                   └─────────────┘  └─────────────┘
                         │                 │
                         └────────┬────────┘
                                  ▼
                           ┌─────────────┐
                           │    Redis    │
                           │  (Online)   │
                           └─────────────┘
                                  │
                                  ▼
                           ┌─────────────┐
                           │ Prometheus  │
                           │  + Grafana  │
                           └─────────────┘
```

## ✨ Key Features

### 🚀 Real-Time Streaming Pipeline
- **Kafka** for event streaming (user clicks, interactions)
- **Consumer** aggregates user behavior (click count, category affinity)
- **Feast** online feature store with Redis backend
- **< 100ms** feature freshness

### 🤖 ML Model & Serving
- **Two-Tower Neural Network** (user + item embeddings)
- **ONNX Runtime** with INT8 quantization (72% size reduction)
- **Hybrid scoring**: 60% model + 40% collaborative filtering
- **Negative sampling** for training (5:1 ratio)
- **Batch Normalization + Dropout** for regularization

### 📊 Production Monitoring
- **Prometheus metrics**: Request rate, latency (P50/P95/P99), error rate
- **Grafana dashboards**: 5 panels with real-time visualization
- **Alert rules**: High error rate, latency thresholds, feature store health
- **Custom metrics**: Feature store latency, model inference time, cache hit rate

### ⚡ Batch Inference
- **Async job processing** with FastAPI BackgroundTasks
- **UUID-based job tracking** with progress updates
- **Redis result caching** with 1-hour TTL
- **Up to 10,000 users** per batch
- **Throughput**: 50-100 users/second

### 🎨 Interactive Frontend
- **Vue.js** single-page application
- **User profiles** with affinity visualization
- **Real-time recommendations** with auto-refresh
- **Click tracking** with instant updates

## 📁 Project Structure

```
realtime-recsys/
├── app.py                          # FastAPI serving layer
├── frontend.html                   # Vue.js UI
├── requirements.txt                # Python dependencies
├── recommender.quant.onnx         # Quantized ONNX model
│
├── scripts/
│   ├── consumer.py                # Kafka consumer + feature aggregation
│   ├── train_model.py             # Model training with validation
│   ├── optimize_model.py          # ONNX export + quantization
│   ├── generate_data.py           # Synthetic data generation
│   └── test_batch_inference.py    # Batch endpoint testing
│
├── feature_repo/
│   ├── feature_store.yaml         # Feast configuration
│   ├── features.py                # Feature definitions
│   └── data/
│       └── user_features.parquet  # Batch feature source
│
├── infrastructure/
│   └── docker-compose.yml         # Kafka, Redis, Prometheus, Grafana
│
├── monitoring/
│   ├── prometheus.yml             # Prometheus config
│   ├── alerts.yml                 # Alert rules
│   └── grafana_dashboard_simple.json  # Grafana dashboard
│
└── data/
    ├── products.csv               # Product catalog
    ├── train.csv                  # Training interactions
    └── test.csv                   # Test interactions
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- 8GB RAM minimum

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Infrastructure
```bash
cd infrastructure
docker-compose up -d

# Verify services
docker ps
# Should show: kafka, zookeeper, redis, prometheus, grafana
```

### 3. Initialize Feature Store
```bash
cd ../feature_repo
feast apply
```

### 4. Start Streaming Consumer
```bash
cd ..
python scripts/consumer.py &
```

### 5. Start API Server
```bash
python app.py
```

### 6. Open Frontend
```bash
open frontend.html
# Or navigate to: file:///path/to/frontend.html
```

### 7. Access Monitoring
- **API**: http://localhost:8000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)

## 📊 API Endpoints

### Real-Time Recommendations
```bash
# Get personalized recommendations
curl -X POST "http://localhost:8000/recommend?user_id=user_50"

# Response:
{
  "user_id": "user_50",
  "recommended_products": [
    {
      "product_id": "prod_1001",
      "name": "Classic Kurta (Yellow)",
      "category": "Kurtas",
      "score": 0.8745,
      "affinity": 0.923
    }
  ],
  "real_time_features": {
    "clicks_last_30m": 15,
    "category_affinity": "Kurtas",
    "feature_freshness_sec": "< 1s"
  },
  "meta": {
    "latency_ms": 12.45,
    "model_version": "v1_quantized_int8"
  }
}
```

### User Interactions
```bash
# Track click event
curl -X POST "http://localhost:8000/interact" \
  -d "user_id=user_50" \
  -d "product_id=prod_1001" \
  -d "category=Kurtas"
```

### Batch Inference
```bash
# Submit batch job
curl -X POST "http://localhost:8000/batch_recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "user_ids": ["user_1", "user_2", "user_3"],
    "top_k": 10
  }'

# Response: {"job_id": "550e8400-...", "status": "queued"}

# Check status
curl "http://localhost:8000/batch_recommend/{job_id}"

# Get results
curl "http://localhost:8000/batch_recommend/{job_id}/results"
```

### Health & Metrics
```bash
# Health check
curl http://localhost:8000/health

# Prometheus metrics
curl http://localhost:8000/metrics

# JSON metrics (debugging)
curl http://localhost:8000/metrics/json
```

## 🔧 Model Training

### Train Model
```bash
python scripts/train_model.py
```

**Features**:
- Negative sampling (5:1 ratio)
- Train/validation split (80/20)
- BatchNorm + Dropout regularization
- Adam optimizer with learning rate scheduling
- Saves metadata to `model_metadata.json`

**Expected Output**:
```
Epoch 20/20 | Train Loss: 0.4823 | Val Loss: 0.5339 | Val Acc: 0.835
✅ Model saved to: recommender_model.pth
```

### Optimize for Production
```bash
python scripts/optimize_model.py
```

**Optimizations**:
- Export to ONNX format
- INT8 dynamic quantization
- Benchmark P50/P95/P99 latency
- Size reduction: 245KB → 68KB (72%)

## 📈 Monitoring Setup

### Configure Grafana Dashboard

1. **Add Prometheus Data Source**
   - URL: `http://prometheus:9090`
   - Access: Server (default)
   - Save & Test

2. **Import Dashboard**
   - Upload `monitoring/grafana_dashboard_simple.json`
   - Select Prometheus data source
   - Import

3. **View Metrics**
   - Request Rate (RPS)
   - Latency P50/P95/P99
   - Active Users
   - Cache Hit Rate

### Sample Prometheus Queries

```promql
# Request rate
rate(recommendation_requests_total{endpoint="recommend"}[5m])

# P95 latency
histogram_quantile(0.95, rate(recommendation_latency_seconds_bucket[5m]))

# Error rate
rate(recommendation_requests_total{status="error"}[5m]) / rate(recommendation_requests_total[5m]) * 100

# Cache hit rate
rate(cache_hits_total[5m]) / (rate(cache_hits_total[5m]) + rate(cache_misses_total[5m])) * 100
```

## 🧪 Testing

### Load Test
```bash
python -c "
import requests
for i in range(100):
    requests.post('http://localhost:8000/interact', params={
        'user_id': f'user_{i%10}',
        'product_id': f'prod_{i}',
        'category': 'Electronics'
    })
    requests.post('http://localhost:8000/recommend', params={'user_id': f'user_{i%10}'})
"
```

### Batch Inference Test
```bash
python scripts/test_batch_inference.py
```

## 🎯 Performance Metrics

### Latency
- **P50**: 8-15ms
- **P95**: 20-50ms
- **P99**: 50-100ms

### Throughput
- **Real-time**: 100-200 requests/sec
- **Batch**: 50-100 users/sec

### Model Performance
- **Validation Accuracy**: 83.5%
- **Model Size**: 68KB (quantized)
- **Inference Time**: 2-5ms

### Feature Store
- **Fetch Latency**: < 10ms (Redis)
- **Feature Freshness**: < 1 second
- **Cache Hit Rate**: 85-95%

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **API Framework** | FastAPI | High-performance async API |
| **ML Framework** | PyTorch | Model training |
| **Inference Engine** | ONNX Runtime | Optimized serving |
| **Feature Store** | Feast | Real-time feature management |
| **Streaming** | Apache Kafka | Event streaming |
| **Cache** | Redis | Online feature store |
| **Monitoring** | Prometheus | Metrics collection |
| **Visualization** | Grafana | Dashboards |
| **Orchestration** | Docker Compose | Infrastructure |
| **Frontend** | Vue.js 3 | Interactive UI |

## 🔍 MLOps Practices Demonstrated

✅ **Model Versioning**: Metadata tracking with timestamps  
✅ **Model Optimization**: ONNX + INT8 quantization  
✅ **Feature Engineering**: Real-time streaming aggregation  
✅ **Model Serving**: REST API with async batch processing  
✅ **Monitoring**: Prometheus metrics + Grafana dashboards  
✅ **Observability**: Request tracing, latency tracking  
✅ **Scalability**: Async job processing, caching  
✅ **Reproducibility**: Seed-based training, version control  

## 📝 Configuration

### Environment Variables
```bash
# Feature Store
export FEAST_REPO_PATH="feature_repo"

# Kafka
export KAFKA_BOOTSTRAP_SERVERS="localhost:29092"

# Redis
export REDIS_HOST="localhost"
export REDIS_PORT=6379

# Model
export MODEL_PATH="recommender.quant.onnx"
```

### Customization

**Adjust batch size**:
```python
# app.py
BATCH_JOB_TTL = 7200  # 2 hours instead of 1
```

**Change recommendation count**:
```python
# app.py, in recommend() function
recommended_products = scored_items[:10]  # Top 10 instead of 4
```

**Modify feature aggregation window**:
```python
# scripts/consumer.py
# Track last 100 clicks instead of all clicks
if len(user_category_counts[user_id]) > 100:
    user_category_counts[user_id] = user_category_counts[user_id][-100:]
```

## 🚨 Troubleshooting

### Kafka Connection Issues
```bash
# Check if Kafka is running
docker ps | grep kafka

# Restart Kafka
cd infrastructure
docker-compose restart kafka
```

### Redis Connection Failed
```bash
# Check Redis
redis-cli ping
# Expected: PONG

# Restart Redis
docker-compose restart redis
```

### Feast Apply Errors
```bash
# Recreate parquet file
python -c "
import pandas as pd
df = pd.DataFrame({'user_id': [], 'click_count': [], 'last_category': []})
df.to_parquet('feature_repo/data/user_features.parquet')
"

# Reapply
cd feature_repo
feast apply
```

### Prometheus Not Scraping
```bash
# Check if API is exposing metrics
curl http://localhost:8000/metrics | head -20

# Restart Prometheus
docker-compose restart prometheus
```

## 🤝 Contributing

This is a demonstration project for MLOps practices. Key areas for enhancement:
- [ ] Multi-model A/B testing with traffic splitting
- [ ] Feature drift detection with KL divergence
- [ ] MLflow integration for experiment tracking
- [ ] Kubernetes deployment manifests
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Integration tests with pytest

## 📄 License

MIT License - Feel free to use this project for learning and demonstration purposes.

---

**⭐ Star this repo if you find it useful for learning MLOps!**
