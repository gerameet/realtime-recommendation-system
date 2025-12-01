import json
import time
import random
import uuid
from kafka import KafkaProducer
from datetime import datetime

# CONFIG
TOPIC_NAME = "user_clicks"
BOOTSTRAP_SERVERS = ['localhost:29092']

# MOCK DATASETS
PRODUCT_IDS = [f"prod_{i}" for i in range(1000, 1100)]
USER_IDS = [f"user_{i}" for i in range(1, 100)]
CATEGORIES = ["Kurtas", "Sarees", "Electronics", "Jewellery", "Kitchen"]

def get_producer():
    print(f"⏳ Connecting to Kafka at {BOOTSTRAP_SERVERS}...")
    # Retry logic in case Kafka isn't fully ready
    for i in range(5):
        try:
            return KafkaProducer(
                bootstrap_servers=BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
        except Exception as e:
            print(f"Connection failed, retrying in 2s... ({e})")
            time.sleep(2)
    raise Exception("Could not connect to Kafka.")

def generate_event():
    """Generates a realistic click event resembling Meesho's traffic"""
    return {
        "event_id": str(uuid.uuid4()),
        "user_id": random.choice(USER_IDS),
        "product_id": random.choice(PRODUCT_IDS),
        "category": random.choice(CATEGORIES),
        "timestamp": datetime.now().isoformat(),
        "action": "click",
        "device_type": random.choice(["android", "ios", "web"]),
        "session_duration_sec": random.randint(10, 300)
    }

if __name__ == "__main__":
    print(f"🚀 Starting Traffic Gen to Kafka topic: {TOPIC_NAME}")
    try:
        producer = get_producer()
        while True:
            event = generate_event()
            producer.send(TOPIC_NAME, event)
            print(f"Sent: {event['user_id']} clicked {event['category']}")
            
            # Simulate high traffic (random bursts)
            time.sleep(random.uniform(0.1, 0.5)) 
            
    except KeyboardInterrupt:
        print("\n🛑 Stopping Traffic Generator")
    except Exception as e:
        print(f"Error: {e}")