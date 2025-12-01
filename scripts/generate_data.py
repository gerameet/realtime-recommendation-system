import pandas as pd
import random
import os

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Synthetic Product Catalog (English & Hindi)
products_data = [
    # Fashion - Kurtas
    {"id": "prod_1001", "cat": "Kurtas", "text": "Cotton Printed Kurta Yellow", "lang": "en"},
    {"id": "prod_1002", "cat": "Kurtas", "text": "पीला सूती कुर्ता प्रिंटेड", "lang": "hi"},
    {"id": "prod_1003", "cat": "Kurtas", "text": "Designer Silk Kurta for Wedding", "lang": "en"},
    {"id": "prod_1004", "cat": "Kurtas", "text": "शादी के लिए रेशमी कुर्ता", "lang": "hi"},
    
    # Fashion - Sarees
    {"id": "prod_1010", "cat": "Sarees", "text": "Banarasi Silk Saree Red", "lang": "en"},
    {"id": "prod_1011", "cat": "Sarees", "text": "लाल बनारसी साड़ी", "lang": "hi"},
    {"id": "prod_1012", "cat": "Sarees", "text": "Georgette Daily Wear Saree", "lang": "en"},
    
    # Electronics
    {"id": "prod_1020", "cat": "Electronics", "text": "Wireless Bluetooth Headphones", "lang": "en"},
    {"id": "prod_1021", "cat": "Electronics", "text": "वायरलेस ब्लूटूथ हेडफोन", "lang": "hi"},
    {"id": "prod_1022", "cat": "Electronics", "text": "Smart Watch with Heart Rate Monitor", "lang": "en"},
    
    # Kitchen
    {"id": "prod_1030", "cat": "Kitchen", "text": "Non-Stick Frying Pan", "lang": "en"},
    {"id": "prod_1031", "cat": "Kitchen", "text": "नॉन-स्टिक फ्राइंग पैन", "lang": "hi"},
    {"id": "prod_1032", "cat": "Kitchen", "text": "Steel Dinner Set 32 Pieces", "lang": "en"}
]

# Generate more variations
final_data = []
for i in range(1000, 1100):
    base = random.choice(products_data)
    final_data.append({
        "product_id": f"prod_{i}",
        "category": base["cat"],
        "title": base["text"],
        "language": base["lang"]
    })

df = pd.DataFrame(final_data)
df.to_csv("data/products.csv", index=False)
print(f"✅ Generated {len(df)} vernacular products in data/products.csv")