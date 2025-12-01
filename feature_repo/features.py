from datetime import timedelta
from feast import Entity, FeatureView, Field, PushSource, FileSource
from feast.types import Int64, String

# 1. Define the Entity (The User)
user = Entity(
    name="user", 
    join_keys=["user_id"]
)

# 2. Define the batch source (required by Feast, even for push sources)
user_batch_source = FileSource(
    path="data/user_features.parquet",
    timestamp_field="event_timestamp",
)

# 3. Define the Source (Push API)
user_push_source = PushSource(
    name="user_push_source",
    batch_source=user_batch_source,
)

# 3. Define the Feature View
user_stats_view = FeatureView(
    name="user_stats",
    entities=[user],
    ttl=timedelta(minutes=30),
    schema=[
        Field(name="last_category", dtype=String),
        Field(name="click_count", dtype=Int64),
    ],
    online=True,
    source=user_push_source,
)