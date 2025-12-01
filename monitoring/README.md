# Production Monitoring Setup

## Overview
This directory contains production-grade monitoring configuration for the Real-Time Recommendation System using Prometheus and Grafana.

## Components

### 1. Prometheus (`prometheus.yml`)
**Purpose**: Time-series metrics collection and alerting engine

**Metrics Collected**:
- `request_count_total`: Total number of API requests (labeled by endpoint, status)
- `request_latency_seconds`: Request processing latency histogram
- `error_count_total`: Total errors (labeled by error_type)
- `feature_store_latency_seconds`: Feast/Redis fetch latency
- `model_inference_latency_seconds`: ONNX model inference time
- `active_users_gauge`: Number of active users in last window
- `click_count_gauge`: Total click events processed
- `cache_hits_total` / `cache_misses_total`: Feature cache performance

**Access**: http://localhost:9090

### 2. Grafana (`grafana_dashboard.json`)
**Purpose**: Metrics visualization and dashboarding

**Dashboard Panels**:
1. **Request Rate (RPS)**: Requests per second for recommend/interact endpoints
2. **Latency (P50/P95/P99)**: Percentile latency distribution
3. **Error Rate**: Error percentage with alerting threshold
4. **Active Users**: Real-time user count
5. **Click Events**: Total interaction events
6. **Feature Store Latency**: Redis/Feast query performance
7. **Model Inference Latency**: ONNX runtime performance
8. **Cache Hit Rate**: Feature cache effectiveness
9. **Request Status**: Success/Error breakdown

**Access**: http://localhost:3000 (admin/admin)

### 3. Alert Rules (`alerts.yml`)
**Purpose**: Automated alerting for production issues

**Alerts Configured**:
- `HighErrorRate`: Error rate > 5% for 2 minutes
- `HighLatencyP99`: P99 latency > 1s for 3 minutes
- `FeatureStoreDown`: Feast errors detected
- `LowCacheHitRate`: Cache hit rate < 70% for 10 minutes
- `SlowModelInference`: P95 inference > 0.5s
- `NoTraffic`: No requests for 5 minutes
- `FeatureDrift`: Feature distribution drift detected

## Quick Start

### 1. Start Monitoring Stack
```bash
cd infrastructure
docker-compose up -d prometheus grafana
```

### 2. Verify Prometheus
```bash
# Check if Prometheus is scraping metrics
curl http://localhost:9090/api/v1/targets

# Query metrics manually
curl http://localhost:9090/api/v1/query?query=request_count_total
```

### 3. Access Grafana
1. Open http://localhost:3000
2. Login: `admin` / `admin`
3. Navigate to Dashboards → "Real-Time RecSys - Production Monitoring"

### 4. Generate Sample Traffic
```bash
# In another terminal, run load test
python -c "
import requests
for i in range(100):
    requests.post('http://localhost:8000/recommend', params={'user_id': f'user_{i%10}'})
"
```

## Metrics Endpoints

### Application Metrics
```bash
# Prometheus format (scraped by Prometheus)
curl http://localhost:8000/metrics

# JSON format (for debugging)
curl http://localhost:8000/metrics/json
```

### Sample Metrics Output
```
# HELP request_count_total Total number of requests
# TYPE request_count_total counter
request_count_total{endpoint="recommend",status="success"} 1523.0
request_count_total{endpoint="recommend",status="error"} 12.0

# HELP request_latency_seconds Request latency
# TYPE request_latency_seconds histogram
request_latency_seconds_bucket{le="0.1"} 1234.0
request_latency_seconds_bucket{le="0.5"} 1489.0
request_latency_seconds_bucket{le="1.0"} 1520.0
```

## Integration with MLOps Pipeline

### Training Pipeline
```python
# Log training metrics to Prometheus Pushgateway
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

registry = CollectorRegistry()
g = Gauge('model_accuracy', 'Model validation accuracy', registry=registry)
g.set(0.835)

push_to_gateway('localhost:9091', job='model_training', registry=registry)
```

### A/B Testing
```python
# Track predictions by model version
REQUEST_COUNT.labels(
    endpoint='recommend', 
    model_version='v2',
    status='success'
).inc()
```

## Production Checklist

- [x] Prometheus metrics exporter integrated
- [x] Grafana dashboard configured
- [x] Alert rules defined for critical issues
- [x] Request latency tracking (P50/P95/P99)
- [x] Error rate monitoring with thresholds
- [x] Feature store latency tracking
- [x] Model inference performance monitoring
- [x] Cache hit rate tracking
- [ ] Alertmanager configured (requires setup)
- [ ] PagerDuty/Slack integration (optional)
- [ ] Long-term metrics storage (Thanos/Cortex)

## Troubleshooting

### Prometheus Not Scraping
```bash
# Check if API is exposing metrics
curl http://localhost:8000/metrics

# Check Prometheus targets
docker logs prometheus | grep "recommendation-api"
```

### Grafana Dashboard Not Loading
```bash
# Restart Grafana
docker-compose restart grafana

# Check if Prometheus data source is configured
curl http://admin:admin@localhost:3000/api/datasources
```

### High Latency Alerts
1. Check Feature Store latency: `histogram_quantile(0.95, rate(feature_store_latency_seconds_bucket[5m]))`
2. Check Model inference: `histogram_quantile(0.95, rate(model_inference_latency_seconds_bucket[5m]))`
3. Verify Redis is running: `docker ps | grep redis`
4. Check if model is quantized: `curl http://localhost:8000/model/info`

## Next Steps

1. **Add Feature Drift Detection**: Track distribution shifts in click_count/category
2. **Implement A/B Testing**: Log predictions with model version tags
3. **Batch Inference Monitoring**: Add metrics for async batch jobs
4. **Data Quality Metrics**: Track null rates, schema violations
5. **Business Metrics**: CTR, conversion rate, revenue impact
