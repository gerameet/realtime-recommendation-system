import json
from kafka import KafkaConsumer
from feast import FeatureStore
import pandas as pd
from datetime import datetime

# CONFIG
KAFKA_TOPIC = "user_clicks"
BOOTSTRAP_SERVERS = ['localhost:29092']

# Initialize Feast (Connects to the repo we just set up)
store = FeatureStore(repo_path="feature_repo")

def start_consumer():
    print(f"⏳ Connecting to Kafka at {BOOTSTRAP_SERVERS}...")
    consumer = KafkaConsumer(
        KAFKA_TOPIC,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_deserializer=lambda x: json.loads(x.decode('utf-8')),
        auto_offset_reset='latest'
    )
    
    print(f"🎧 Listening to {KAFKA_TOPIC} and pushing to Feast...")

    # Simple in-memory aggregators
    user_counts = {}
    user_category_counts = {}  # Track clicks per category

    for message in consumer:
        event = message.value
        print(f"📥 Received event: {event}")
        
        user_id_str = event['user_id']
        category = event['category']
        
        # Extract numeric ID from "user_99" format
        user_id = int(user_id_str.split('_')[1])
        print(f"🔄 Parsed user_id: {user_id_str} -> {user_id}")
        
        # 1. Calculate features
        if user_id not in user_counts:
            user_counts[user_id] = 0
            user_category_counts[user_id] = {}
        
        user_counts[user_id] += 1
        
        # Track category preferences
        if category not in user_category_counts[user_id]:
            user_category_counts[user_id][category] = 0
        user_category_counts[user_id][category] += 1
        
        # Find top category (most clicked)
        top_category = max(user_category_counts[user_id].items(), key=lambda x: x[1])[0]
        top_category_count = user_category_counts[user_id][top_category]
        
        print(f"📊 Category stats for user {user_id}: {user_category_counts[user_id]}")
        print(f"🎯 Top affinity: {top_category} ({top_category_count} clicks)")
        
        # 2. Prepare data for Feast
        feature_row = {
            "user_id": [user_id],
            "last_category": [top_category],  # Now using top category instead of last
            "click_count": [user_counts[user_id]],
            "event_timestamp": [datetime.now()]
        }
        
        print(f"📊 Feature row to push: {feature_row}")
        
        # 3. PUSH to Online Store (Redis)
        try:
            store.push("user_push_source", pd.DataFrame(feature_row))
            print(f"✅ [Feast] Updated user_id={user_id}: Top Affinity={top_category} ({top_category_count} clicks) | Total: {user_counts[user_id]}")
        except Exception as e:
            print(f"❌ Error pushing to Feast: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    start_consumer()