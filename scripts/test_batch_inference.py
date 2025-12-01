"""
Test script for batch inference endpoint
"""
import requests
import time
import json

API_URL = "http://localhost:8000"

def test_batch_inference():
    print("=" * 60)
    print("BATCH INFERENCE TEST")
    print("=" * 60)
    
    # Step 1: Submit batch job
    print("\n📦 Step 1: Submitting batch recommendation job...")
    
    batch_request = {
        "user_ids": [f"user_{i}" for i in range(1, 21)],  # 20 users
        "top_k": 5
    }
    
    response = requests.post(f"{API_URL}/batch_recommend", json=batch_request)
    
    if response.status_code != 200:
        print(f"❌ Failed to submit batch job: {response.text}")
        return
    
    result = response.json()
    job_id = result["job_id"]
    
    print(f"✅ Job submitted successfully!")
    print(f"   Job ID: {job_id}")
    print(f"   Total users: {result['total_users']}")
    print(f"   Status: {result['status']}")
    
    # Step 2: Poll for status
    print(f"\n⏳ Step 2: Monitoring job progress...")
    
    while True:
        response = requests.get(f"{API_URL}/batch_recommend/{job_id}")
        status_data = response.json()
        
        status = status_data["status"]
        progress = status_data["progress"] * 100
        completed = status_data["completed_users"]
        total = status_data["total_users"]
        
        print(f"   Status: {status} | Progress: {progress:.1f}% ({completed}/{total} users)")
        
        if status in ["completed", "failed"]:
            break
        
        time.sleep(1)
    
    if status == "failed":
        print(f"❌ Job failed: {status_data.get('error', 'Unknown error')}")
        return
    
    print(f"\n✅ Job completed at: {status_data['completed_at']}")
    
    # Step 3: Retrieve results
    print(f"\n📊 Step 3: Retrieving results...")
    
    response = requests.get(f"{API_URL}/batch_recommend/{job_id}/results")
    
    if response.status_code != 200:
        print(f"❌ Failed to retrieve results: {response.text}")
        return
    
    results_data = response.json()
    results = results_data["results"]
    
    print(f"✅ Retrieved {len(results)} user recommendations")
    
    # Display sample results
    print(f"\n🎯 Sample Results (first 3 users):")
    for user_result in results[:3]:
        print(f"\n   User: {user_result['user_id']}")
        print(f"   Click Count: {user_result.get('click_count', 0)}")
        print(f"   Last Category: {user_result.get('last_category', 'unknown')}")
        print(f"   Top Recommendations:")
        
        recommendations = user_result.get('recommendations', [])
        for idx, rec in enumerate(recommendations[:3], 1):
            print(f"      {idx}. {rec['name']} ({rec['category']}) - Score: {rec['score']}")
    
    # Statistics
    print(f"\n📈 Summary Statistics:")
    print(f"   Total users processed: {len(results)}")
    
    successful = sum(1 for r in results if 'error' not in r)
    failed = len(results) - successful
    
    print(f"   Successful: {successful}")
    print(f"   Failed: {failed}")
    
    if successful > 0:
        avg_recs = sum(len(r.get('recommendations', [])) for r in results if 'error' not in r) / successful
        print(f"   Avg recommendations per user: {avg_recs:.1f}")
    
    print("\n" + "=" * 60)
    print("✅ BATCH INFERENCE TEST COMPLETED")
    print("=" * 60)


def test_large_batch():
    """Test with larger batch (100 users)"""
    print("\n\n" + "=" * 60)
    print("LARGE BATCH TEST (100 users)")
    print("=" * 60)
    
    batch_request = {
        "user_ids": [f"user_{i}" for i in range(1, 101)],  # 100 users
        "top_k": 10
    }
    
    print(f"\n📦 Submitting batch job for {len(batch_request['user_ids'])} users...")
    response = requests.post(f"{API_URL}/batch_recommend", json=batch_request)
    
    if response.status_code != 200:
        print(f"❌ Failed: {response.text}")
        return
    
    result = response.json()
    job_id = result["job_id"]
    print(f"✅ Job ID: {job_id}")
    
    # Monitor with progress bar
    print(f"\n⏳ Processing...")
    
    start_time = time.time()
    last_progress = 0
    
    while True:
        response = requests.get(f"{API_URL}/batch_recommend/{job_id}")
        status_data = response.json()
        
        status = status_data["status"]
        progress = status_data["progress"]
        
        if progress > last_progress:
            bar_length = 40
            filled = int(bar_length * progress)
            bar = "█" * filled + "░" * (bar_length - filled)
            print(f"   [{bar}] {progress*100:.1f}%", end='\r')
            last_progress = progress
        
        if status in ["completed", "failed"]:
            break
        
        time.sleep(0.5)
    
    elapsed_time = time.time() - start_time
    
    print(f"\n\n✅ Completed in {elapsed_time:.2f} seconds")
    print(f"   Throughput: {len(batch_request['user_ids']) / elapsed_time:.2f} users/second")
    
    # Get results summary
    response = requests.get(f"{API_URL}/batch_recommend/{job_id}/results")
    if response.status_code == 200:
        results_data = response.json()
        print(f"   Total results: {results_data['total_users']}")


if __name__ == "__main__":
    # Test 1: Small batch (20 users)
    test_batch_inference()
    
    # Test 2: Large batch (100 users)
    time.sleep(2)
    test_large_batch()
