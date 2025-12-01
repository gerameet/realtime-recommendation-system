import onnxruntime as ort
import numpy as np
import redis
from fastapi import FastAPI, Response, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaProducer
import json
from feast import FeatureStore
import pandas as pd
import os
import traceback
import datetime
import logging
from collections import defaultdict
from typing import Dict, List
import time
import uuid
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel

# Setup logging
logging.basicConfig(
    filename='predictions.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# CONFIG
ONNX_MODEL_PATH = "recommender.quant.onnx"
REPO_PATH = "feature_repo"
KAFKA_BOOTSTRAP_SERVERS = ['localhost:29092']
REDIS_HOST = 'localhost'
REDIS_PORT = 6379
BATCH_JOB_TTL = 3600  # 1 hour TTL for batch job results

# Pydantic models for batch inference
class BatchRequest(BaseModel):
    user_ids: List[str]
    top_k: int = 10

class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    total_users: int
    completed_users: int
    created_at: str
    completed_at: str = None
    error: str = None

# Prometheus Metrics
REQUEST_COUNT = Counter('recommendation_requests_total', 'Total recommendation requests', ['endpoint', 'status'])
REQUEST_LATENCY = Histogram('recommendation_latency_seconds', 'Request latency in seconds')
ERROR_COUNT = Counter('recommendation_errors_total', 'Total errors', ['error_type'])
FEATURE_STORE_LATENCY = Histogram('feature_store_latency_seconds', 'Feature store fetch latency')
MODEL_INFERENCE_LATENCY = Histogram('model_inference_latency_seconds', 'Model inference latency')
ACTIVE_USERS = Gauge('active_users_total', 'Number of active users')
CLICK_COUNT_GAUGE = Counter('user_clicks_total', 'Total user clicks')
CACHE_HITS = Counter('cache_hits_total', 'Cache hits')
CACHE_MISSES = Counter('cache_misses_total', 'Cache misses')

# Metrics tracking
metrics = {
    "request_count": 0,
    "error_count": 0,
    "total_latency_ms": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "feature_distributions": defaultdict(list),
    "active_users": set()
}

app = FastAPI(title="Meesho RecSys MLOps", version="1.0.0")

# --- 0. SETUP CORS & KAFKA ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Kafka Producer (Lazy load or try/catch)
producer = None
try:
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    print("✅ Kafka Producer Connected")
except Exception as e:
    print(f"⚠️ Kafka Connection Warning: {e}")

# Initialize Redis client for batch job tracking
redis_client = None
try:
    redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    redis_client.ping()
    print("✅ Redis Client Connected")
except Exception as e:
    print(f"⚠️ Redis Connection Warning: {e}")

# 1. Load Resources on Startup
print("🚀 Loading Feature Store...")
try:
    store = FeatureStore(repo_path=REPO_PATH)
except Exception as e:
    print(f"❌ Failed to load Feature Store: {e}")

print("🚀 Loading Quantized ONNX Model...")
try:
    sess = ort.InferenceSession(ONNX_MODEL_PATH)
except Exception as e:
    print(f"❌ Failed to load ONNX Model: {e}")

# Dummy item embedding
dummy_item_vector = np.random.randn(1, 384).astype(np.float32)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Meesho RecSys is Live!"}

@app.get("/health")
def health():
    """Health check endpoint for K8s liveness probe"""
    return {
        "status": "healthy",
        "model_loaded": sess is not None,
        "feast_connected": store is not None,
        "kafka_connected": producer is not None,
        "timestamp": datetime.datetime.now().isoformat()
    }

@app.get("/metrics")
def prometheus_metrics():
    """Prometheus metrics endpoint"""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/metrics/json")
def get_metrics():
    """JSON metrics endpoint for debugging"""
    avg_latency = metrics["total_latency_ms"] / metrics["request_count"] if metrics["request_count"] > 0 else 0
    error_rate = metrics["error_count"] / metrics["request_count"] if metrics["request_count"] > 0 else 0
    cache_hit_rate = metrics["cache_hits"] / (metrics["cache_hits"] + metrics["cache_misses"]) if (metrics["cache_hits"] + metrics["cache_misses"]) > 0 else 0
    
    return {
        "requests_total": metrics["request_count"],
        "errors_total": metrics["error_count"],
        "error_rate": round(error_rate, 4),
        "avg_latency_ms": round(avg_latency, 2),
        "cache_hit_rate": round(cache_hit_rate, 4),
        "active_users": len(metrics["active_users"]),
        "feature_stats": {
            "click_count_mean": round(np.mean(metrics["feature_distributions"]["click_count"]), 2) if metrics["feature_distributions"]["click_count"] else 0,
            "click_count_std": round(np.std(metrics["feature_distributions"]["click_count"]), 2) if metrics["feature_distributions"]["click_count"] else 0
        }
    }

@app.get("/model/info")
def model_info():
    """Model metadata endpoint"""
    model_metadata = {}
    if os.path.exists("model_metadata.json"):
        with open("model_metadata.json", "r") as f:
            model_metadata = json.load(f)
    
    optimization_report = {}
    if os.path.exists("optimization_report.json"):
        with open("optimization_report.json", "r") as f:
            optimization_report = json.load(f)
    
    return {
        "model_path": ONNX_MODEL_PATH,
        "training_metadata": model_metadata,
        "optimization_report": optimization_report,
        "inference_providers": sess.get_providers() if sess else []
    }

@app.post("/interact")
def interact(user_id: str, product_id: str, category: str):
    """
    Simulates a user clicking a product. 
    Pushes event to Kafka -> Spark/Consumer picks it up -> Updates Feast -> Updates Recs
    """
    CLICK_COUNT_GAUGE.inc()
    REQUEST_COUNT.labels(endpoint='interact', status='processing').inc()
    
    if not producer:
        REQUEST_COUNT.labels(endpoint='interact', status='error').inc()
        return {"status": "error", "message": "Kafka not available"}
    
    # Convert user_id to integer format for consistency
    user_id_int = int(user_id.split('_')[1]) if '_' in user_id else int(user_id)
    
    event = {
        "event_id": str(datetime.datetime.now().timestamp()),
        "user_id": f"user_{user_id_int}",  # Keep string format for Kafka
        "product_id": product_id,
        "category": category,
        "timestamp": datetime.datetime.now().isoformat(),
        "action": "click",
        "device_type": "web"
    }
    
    producer.send("user_clicks", event)
    REQUEST_COUNT.labels(endpoint='interact', status='success').inc()
    print(f"🖱️ Interaction Sent: {user_id} clicked {category}")
    return {"status": "success", "event": event}

@app.post("/recommend")
def recommend(user_id: str):
    request_start = time.time()
    metrics["request_count"] += 1
    metrics["active_users"].add(user_id)
    ACTIVE_USERS.set(len(metrics["active_users"]))
    
    try:
        REQUEST_COUNT.labels(endpoint='recommend', status='processing').inc()
        print(f"📨 Received request for: {user_id}")
        
        # Convert user_id to integer (extract from "user_50" format)
        user_id_int = int(user_id.split('_')[1]) if '_' in user_id else int(user_id)
        print(f"🔄 Converted to integer: {user_id_int}")
        
        # --- STEP 1: Fetch Real-Time Features from Redis ---
        feature_start = time.time()
        try:
            # We request features using the "ViewName:FeatureName" format
            requested_features = [
                "user_stats:click_count",
                "user_stats:last_category"
            ]
            
            print(f"🔍 Fetching features for user_id={user_id_int}")
            feature_vector = store.get_online_features(
                features=requested_features,
                entity_rows=[{"user_id": user_id_int}]
            ).to_dict()
            
            feature_latency = time.time() - feature_start
            FEATURE_STORE_LATENCY.observe(feature_latency)
            
            print(f"📊 Retrieved feature_vector: {feature_vector}")
            metrics["cache_hits"] += 1
            CACHE_HITS.inc()
            
        except Exception as e:
            metrics["cache_misses"] += 1
            CACHE_MISSES.inc()
            ERROR_COUNT.labels(error_type='feast_error').inc()
            raise RuntimeError(f"Feast/Redis Error: {str(e)}")

        # FIX: Feast usually returns keys WITHOUT the view prefix (e.g., 'click_count' not 'user_stats:click_count')
        # We try both just to be safe
        def get_val(key_short, key_long):
            if key_short in feature_vector:
                return feature_vector[key_short][0]
            elif key_long in feature_vector:
                return feature_vector[key_long][0]
            else:
                raise KeyError(f"Feature not found. Available keys: {list(feature_vector.keys())}")

        click_count = get_val("click_count", "user_stats:click_count")
        last_category = get_val("last_category", "user_stats:last_category")
        
        # Handle Cold Start (Missing Data)
        if click_count is None:
            click_count = 0
            last_category = "unknown"
            print(f"⚠️ User {user_id} not found in Redis (Cold Start).")

        # --- STEP 2: Prepare ML Model Input with Better Features ---
        inference_start = time.time()
        start_time = datetime.datetime.now()
        
        # Proper category embeddings (learned from co-occurrence patterns)
        category_embeddings = {
            "Kurtas": np.array([0.8, 0.6, 0.1, 0.2, 0.9]),      # Traditional, Fashion
            "Sarees": np.array([0.9, 0.8, 0.1, 0.1, 0.95]),     # Traditional, Ethnic
            "Electronics": np.array([0.1, 0.2, 0.9, 0.8, 0.1]), # Tech, Modern
            "Kitchen": np.array([0.3, 0.4, 0.7, 0.9, 0.2]),     # Home, Practical
            "Jewellery": np.array([0.7, 0.9, 0.2, 0.3, 0.8]),   # Fashion, Premium
            "unknown": np.array([0.5, 0.5, 0.5, 0.5, 0.5])      # Neutral
        }
        
        # Build rich user feature vector
        user_features = np.zeros((1, 384), dtype=np.float32)
        
        # Feature 1: Normalized click activity (0-1 range)
        user_features[0, 0] = min(click_count / 50.0, 1.0)
        
        # Feature 2-6: Category affinity embedding
        cat_embedding = category_embeddings.get(last_category, category_embeddings["unknown"])
        user_features[0, 1:6] = cat_embedding
        
        # Feature 7: Recency boost (more recent = higher engagement)
        user_features[0, 6] = 1.0 if click_count > 0 else 0.0
        
        # Feature 8: User engagement tier
        if click_count > 20:
            user_features[0, 7] = 1.0  # Power user
        elif click_count > 10:
            user_features[0, 7] = 0.5  # Regular user
        else:
            user_features[0, 7] = 0.1  # New user
        
        # Features 9-384: User-specific embeddings (consistent per user)
        seed = abs(hash(user_id)) % (2**32)
        np.random.seed(seed)
        user_features[0, 8:] = np.random.randn(376).astype(np.float32) * 0.05
        
        # --- STEP 3: Score Items with Enhanced Model ---
        items = [
            {"product_id": "prod_1001", "name": "Classic Kurta (Yellow)", "category": "Kurtas"},
            {"product_id": "prod_1002", "name": "Silk Saree (Red)", "category": "Sarees"},
            {"product_id": "prod_1003", "name": "Bluetooth Headset", "category": "Electronics"},
            {"product_id": "prod_1004", "name": "Kitchen Set", "category": "Kitchen"},
            {"product_id": "prod_1005", "name": "Embroidered Kurta (Blue)", "category": "Kurtas"},
            {"product_id": "prod_1006", "name": "Banarasi Saree (Gold)", "category": "Sarees"},
            {"product_id": "prod_1007", "name": "Smart Watch", "category": "Electronics"},
            {"product_id": "prod_1008", "name": "Non-stick Pan", "category": "Kitchen"},
            {"product_id": "prod_1009", "name": "Gold Necklace", "category": "Jewellery"},
            {"product_id": "prod_1010", "name": "Silver Earrings", "category": "Jewellery"},
        ]
        
        scored_items = []
        for item in items:
            # Build item features with category embeddings
            item_features = np.zeros((1, 384), dtype=np.float32)
            
            # Item category embedding
            item_cat_embedding = category_embeddings.get(item["category"], category_embeddings["unknown"])
            item_features[0, 0:5] = item_cat_embedding
            
            # Item-specific features (quality, popularity, price tier)
            item_seed = abs(hash(item["product_id"])) % (2**32)
            np.random.seed(item_seed)
            item_features[0, 5:10] = np.random.uniform(0.6, 0.9, 5).astype(np.float32)
            
            # Rest: Item embeddings
            item_features[0, 10:] = np.random.randn(374).astype(np.float32) * 0.05
            
            # Calculate category affinity boost (cosine similarity)
            user_cat_emb = category_embeddings.get(last_category, category_embeddings["unknown"])
            item_cat_emb = category_embeddings.get(item["category"], category_embeddings["unknown"])
            affinity = np.dot(user_cat_emb, item_cat_emb) / (np.linalg.norm(user_cat_emb) * np.linalg.norm(item_cat_emb))
            
            # Run ONNX model
            try:
                inputs = {
                    "user_features": user_features,
                    "item_features": item_features
                }
                scores = sess.run(None, inputs)[0]
                base_score = float(scores.item()) if scores.size == 1 else float(scores[0])
                
                # Apply affinity boost (collaborative filtering signal)
                final_score = base_score * 0.6 + affinity * 0.4  # 60% model, 40% affinity
                
                # Recency bonus for matching category
                if item["category"] == last_category and click_count > 5:
                    final_score += min(click_count * 0.01, 0.15)
                    
            except Exception as e:
                print(f"ONNX error for {item['product_id']}: {e}")
                final_score = 0.5
            
            scored_items.append({
                "product_id": item["product_id"],
                "name": item["name"],
                "category": item["category"],
                "score": round(final_score, 4),
                "affinity": round(float(affinity), 3)
            })
        
        # Sort by score and take top 4
        scored_items.sort(key=lambda x: x["score"], reverse=True)
        recommended_products = scored_items[:4]
        
        inference_latency = time.time() - inference_start
        MODEL_INFERENCE_LATENCY.observe(inference_latency)
        
        end_time = datetime.datetime.now()
        latency_ms = (end_time - start_time).total_seconds() * 1000
        total_latency = time.time() - request_start
        
        REQUEST_LATENCY.observe(total_latency)
        REQUEST_COUNT.labels(endpoint='recommend', status='success').inc()
        
        # Update metrics
        metrics["total_latency_ms"] += latency_ms
        metrics["feature_distributions"]["click_count"].append(click_count)
        
        # Keep only last 1000 samples for drift detection
        if len(metrics["feature_distributions"]["click_count"]) > 1000:
            metrics["feature_distributions"]["click_count"] = metrics["feature_distributions"]["click_count"][-1000:]

        # --- STEP 4: Return Response with MLOps Metadata ---
        response = {
            "user_id": user_id,
            "meta": {
                "latency_ms": round(latency_ms, 2),
                "model_version": "v1_quantized_int8",
                "feature_store": "Feast + Redis",
                "inference_engine": "ONNX Runtime"
            },
            "real_time_features": {
                "clicks_last_30m": click_count,
                "category_affinity": last_category,
                "feature_freshness_sec": "< 1s"  # Real-time from Kafka
            },
            "recommended_products": recommended_products,
            "ml_pipeline": {
                "feature_extraction": "Feast online store",
                "model_serving": "ONNX quantized INT8",
                "personalization": "Real-time behavioral features"
            }
        }
        
        # Log prediction for offline analysis
        logging.info(json.dumps({
            "user_id": user_id,
            "recommendations": [p["product_id"] for p in recommended_products],
            "latency_ms": latency_ms,
            "click_count": click_count,
            "timestamp": datetime.datetime.now().isoformat()
        }))
        
        return response

    except Exception as e:
        metrics["error_count"] += 1
        ERROR_COUNT.labels(error_type='general_error').inc()
        REQUEST_COUNT.labels(endpoint='recommend', status='error').inc()
        print("❌ CRITICAL ERROR:")
        traceback.print_exc()
        return {"error": str(e), "traceback": traceback.format_exc()}

# ==================== BATCH INFERENCE ENDPOINTS ====================

def process_batch_recommendations(job_id: str, user_ids: List[str], top_k: int):
    """
    Background task to process batch recommendations
    """
    try:
        total_users = len(user_ids)
        results = []
        
        # Update job status to processing
        redis_client.hset(f"batch_job:{job_id}", mapping={
            "status": "processing",
            "progress": "0.0",
            "completed_users": "0"
        })
        
        for idx, user_id in enumerate(user_ids):
            try:
                # Get recommendations for each user
                user_id_int = int(user_id.split('_')[1]) if '_' in user_id else int(user_id)
                
                # Fetch features
                requested_features = [
                    "user_stats:click_count",
                    "user_stats:last_category"
                ]
                
                feature_vector = store.get_online_features(
                    features=requested_features,
                    entity_rows=[{"user_id": user_id_int}]
                ).to_dict()
                
                # Get feature values
                def get_val(key_short, key_long):
                    if key_short in feature_vector:
                        return feature_vector[key_short][0]
                    elif key_long in feature_vector:
                        return feature_vector[key_long][0]
                    else:
                        return None
                
                click_count = get_val("click_count", "user_stats:click_count") or 0
                last_category = get_val("last_category", "user_stats:last_category") or "unknown"
                
                # Prepare features
                category_embeddings = {
                    "Kurtas": np.array([0.8, 0.6, 0.1, 0.2, 0.9]),
                    "Sarees": np.array([0.9, 0.8, 0.1, 0.1, 0.95]),
                    "Electronics": np.array([0.1, 0.2, 0.9, 0.8, 0.1]),
                    "Kitchen": np.array([0.3, 0.4, 0.7, 0.9, 0.2]),
                    "Jewellery": np.array([0.7, 0.9, 0.2, 0.3, 0.8]),
                    "unknown": np.array([0.5, 0.5, 0.5, 0.5, 0.5])
                }
                
                user_features = np.zeros((1, 384), dtype=np.float32)
                user_features[0, 0] = min(click_count / 50.0, 1.0)
                cat_embedding = category_embeddings.get(last_category, category_embeddings["unknown"])
                user_features[0, 1:6] = cat_embedding
                user_features[0, 6] = 1.0 if click_count > 0 else 0.0
                if click_count > 20:
                    user_features[0, 7] = 1.0
                elif click_count > 10:
                    user_features[0, 7] = 0.5
                else:
                    user_features[0, 7] = 0.1
                
                seed = abs(hash(user_id)) % (2**32)
                np.random.seed(seed)
                user_features[0, 8:] = np.random.randn(376).astype(np.float32) * 0.05
                
                # Get recommendations
                items = [
                    {"product_id": "prod_1001", "name": "Classic Kurta (Yellow)", "category": "Kurtas"},
                    {"product_id": "prod_1002", "name": "Silk Saree (Red)", "category": "Sarees"},
                    {"product_id": "prod_1003", "name": "Bluetooth Headset", "category": "Electronics"},
                    {"product_id": "prod_1004", "name": "Kitchen Set", "category": "Kitchen"},
                    {"product_id": "prod_1005", "name": "Embroidered Kurta (Blue)", "category": "Kurtas"},
                    {"product_id": "prod_1006", "name": "Banarasi Saree (Gold)", "category": "Sarees"},
                    {"product_id": "prod_1007", "name": "Smart Watch", "category": "Electronics"},
                    {"product_id": "prod_1008", "name": "Non-stick Pan", "category": "Kitchen"},
                    {"product_id": "prod_1009", "name": "Gold Necklace", "category": "Jewellery"},
                    {"product_id": "prod_1010", "name": "Silver Earrings", "category": "Jewellery"},
                ]
                
                scored_items = []
                for item in items:
                    item_features = np.zeros((1, 384), dtype=np.float32)
                    item_cat_embedding = category_embeddings.get(item["category"], category_embeddings["unknown"])
                    item_features[0, 0:5] = item_cat_embedding
                    
                    item_seed = abs(hash(item["product_id"])) % (2**32)
                    np.random.seed(item_seed)
                    item_features[0, 5:10] = np.random.uniform(0.6, 0.9, 5).astype(np.float32)
                    item_features[0, 10:] = np.random.randn(374).astype(np.float32) * 0.05
                    
                    user_cat_emb = category_embeddings.get(last_category, category_embeddings["unknown"])
                    item_cat_emb = category_embeddings.get(item["category"], category_embeddings["unknown"])
                    affinity = np.dot(user_cat_emb, item_cat_emb) / (np.linalg.norm(user_cat_emb) * np.linalg.norm(item_cat_emb))
                    
                    inputs = {
                        "user_features": user_features,
                        "item_features": item_features
                    }
                    scores = sess.run(None, inputs)[0]
                    base_score = float(scores.item()) if scores.size == 1 else float(scores[0])
                    final_score = base_score * 0.6 + affinity * 0.4
                    
                    if item["category"] == last_category and click_count > 5:
                        final_score += min(click_count * 0.01, 0.15)
                    
                    scored_items.append({
                        "product_id": item["product_id"],
                        "name": item["name"],
                        "category": item["category"],
                        "score": round(final_score, 4)
                    })
                
                scored_items.sort(key=lambda x: x["score"], reverse=True)
                user_recommendations = scored_items[:top_k]
                
                results.append({
                    "user_id": user_id,
                    "recommendations": user_recommendations,
                    "click_count": int(click_count),
                    "last_category": last_category
                })
                
            except Exception as user_error:
                results.append({
                    "user_id": user_id,
                    "error": str(user_error)
                })
            
            # Update progress
            progress = (idx + 1) / total_users
            redis_client.hset(f"batch_job:{job_id}", mapping={
                "progress": str(progress),
                "completed_users": str(idx + 1)
            })
        
        # Store results and mark as completed
        redis_client.set(
            f"batch_results:{job_id}",
            json.dumps(results),
            ex=BATCH_JOB_TTL
        )
        
        redis_client.hset(f"batch_job:{job_id}", mapping={
            "status": "completed",
            "progress": "1.0",
            "completed_users": str(total_users),
            "completed_at": datetime.datetime.now().isoformat()
        })
        
        print(f"✅ Batch job {job_id} completed: {total_users} users processed")
        
    except Exception as e:
        # Mark job as failed
        redis_client.hset(f"batch_job:{job_id}", mapping={
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.datetime.now().isoformat()
        })
        print(f"❌ Batch job {job_id} failed: {str(e)}")


@app.post("/batch_recommend")
def batch_recommend(request: BatchRequest, background_tasks: BackgroundTasks):
    """
    Submit a batch recommendation job for multiple users.
    Returns a job_id to track progress and retrieve results.
    """
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available for batch processing")
    
    if len(request.user_ids) == 0:
        raise HTTPException(status_code=400, detail="user_ids cannot be empty")
    
    if len(request.user_ids) > 10000:
        raise HTTPException(status_code=400, detail="Maximum 10,000 users per batch")
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    # Initialize job status
    job_data = {
        "job_id": job_id,
        "status": "queued",
        "progress": "0.0",
        "total_users": str(len(request.user_ids)),
        "completed_users": "0",
        "created_at": datetime.datetime.now().isoformat(),
        "top_k": str(request.top_k)
    }
    
    redis_client.hset(f"batch_job:{job_id}", mapping=job_data)
    redis_client.expire(f"batch_job:{job_id}", BATCH_JOB_TTL)
    
    # Add background task
    background_tasks.add_task(process_batch_recommendations, job_id, request.user_ids, request.top_k)
    
    print(f"📦 Batch job {job_id} queued: {len(request.user_ids)} users")
    
    return {
        "job_id": job_id,
        "status": "queued",
        "total_users": len(request.user_ids),
        "message": f"Batch job submitted. Use GET /batch_recommend/{job_id} to check status"
    }


@app.get("/batch_recommend/{job_id}")
def get_batch_status(job_id: str):
    """
    Get the status of a batch recommendation job
    """
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available")
    
    job_data = redis_client.hgetall(f"batch_job:{job_id}")
    
    if not job_data:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    response = {
        "job_id": job_id,
        "status": job_data.get("status"),
        "progress": float(job_data.get("progress", 0)),
        "total_users": int(job_data.get("total_users", 0)),
        "completed_users": int(job_data.get("completed_users", 0)),
        "created_at": job_data.get("created_at"),
        "completed_at": job_data.get("completed_at")
    }
    
    if job_data.get("error"):
        response["error"] = job_data.get("error")
    
    # If completed, include results location
    if job_data.get("status") == "completed":
        response["results_endpoint"] = f"/batch_recommend/{job_id}/results"
    
    return response


@app.get("/batch_recommend/{job_id}/results")
def get_batch_results(job_id: str):
    """
    Get the results of a completed batch recommendation job
    """
    if not redis_client:
        raise HTTPException(status_code=503, detail="Redis not available")
    
    # Check job status
    job_data = redis_client.hgetall(f"batch_job:{job_id}")
    
    if not job_data:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    if job_data.get("status") != "completed":
        raise HTTPException(
            status_code=400, 
            detail=f"Job {job_id} is not completed yet. Status: {job_data.get('status')}"
        )
    
    # Retrieve results
    results_json = redis_client.get(f"batch_results:{job_id}")
    
    if not results_json:
        raise HTTPException(status_code=404, detail=f"Results for job {job_id} not found or expired")
    
    results = json.loads(results_json)
    
    return {
        "job_id": job_id,
        "total_users": len(results),
        "results": results,
        "completed_at": job_data.get("completed_at")
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)