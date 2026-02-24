"""Live API endpoint tests against running server."""

import json
import time
import requests

API = "http://127.0.0.1:8000"

SEP = "=" * 60

print(f"\n{SEP}")
print("  FRAUDSHIELD AI - LIVE API TESTS")
print(SEP)

# 1. Health check
print("\n[1] GET /health")
r = requests.get(f"{API}/health")
print(f"  Status: {r.status_code}")
print(f"  Response: {r.json()}")

# 2. Predict - legitimate-looking transaction
print(f"\n[2] POST /predict - Legitimate transaction")
legit_txn = {
    "transaction_features": {
        "V1": 1.19, "V2": 0.27, "V3": 0.17, "V4": 0.45,
        "V5": 0.06, "V6": -0.08, "V7": 0.09, "V8": -0.02,
        "V9": -0.13, "V10": -0.17, "V11": 1.61, "V12": 0.97,
        "V13": -0.36, "V14": -0.14, "V15": 0.13, "V16": 0.19,
        "V17": -0.07, "V18": 0.05, "V19": -0.05, "V20": -0.03,
        "V21": -0.11, "V22": 0.21, "V23": -0.01, "V24": 0.61,
        "V25": 0.13, "V26": 0.62, "V27": 0.06, "V28": 0.02,
        "Amount": 22.50, "Time": 50000.0,
    }
}
r = requests.post(f"{API}/predict", json=legit_txn)
result = r.json()
print(f"  Status: {r.status_code}")
print(f"  Fraud Probability: {result['fraud_probability']}")
print(f"  Risk Level:        {result['risk_level']}")
print(f"  Alert:             {result['alert']}")
print(f"  Latency:           {result['latency_ms']} ms")

# 3. Predict - suspicious transaction (fraud-like features)
print(f"\n[3] POST /predict - Suspicious transaction")
fraud_txn = {
    "transaction_features": {
        "V1": -2.31, "V2": -3.04, "V3": -3.00, "V4": 4.00,
        "V5": -3.53, "V6": -1.81, "V7": -5.52, "V8": 1.33,
        "V9": -2.68, "V10": -7.88, "V11": 3.15, "V12": -5.67,
        "V13": 0.20, "V14": -8.23, "V15": 0.12, "V16": -4.34,
        "V17": -7.64, "V18": -1.93, "V19": 1.15, "V20": -0.36,
        "V21": 0.50, "V22": 0.22, "V23": 0.08, "V24": -0.22,
        "V25": 0.36, "V26": 0.45, "V27": -0.10, "V28": 0.02,
        "Amount": 1.00, "Time": 80000.0,
    }
}
r = requests.post(f"{API}/predict", json=fraud_txn)
result = r.json()
print(f"  Status: {r.status_code}")
print(f"  Fraud Probability: {result['fraud_probability']}")
print(f"  Risk Level:        {result['risk_level']}")
print(f"  Alert:             {result['alert']}")
print(f"  Latency:           {result['latency_ms']} ms")

# 4. Batch prediction
print(f"\n[4] POST /predict/batch - 3 transactions")
batch = {"transactions": [legit_txn, fraud_txn, legit_txn]}
r = requests.post(f"{API}/predict/batch", json=batch)
results = r.json()
print(f"  Status: {r.status_code}")
print(f"  Results: {len(results)} predictions")
for i, res in enumerate(results):
    print(f"    Txn {i+1}: prob={res['fraud_probability']:.6f}  "
          f"risk={res['risk_level']:<8}  alert={res['alert']}")

# 5. Latency test
print(f"\n[5] Latency benchmark (20 requests)...")
latencies = []
for _ in range(20):
    t0 = time.perf_counter()
    requests.post(f"{API}/predict", json=legit_txn)
    latencies.append((time.perf_counter() - t0) * 1000)
print(f"  Mean latency:   {sum(latencies)/len(latencies):.1f} ms")
print(f"  Min latency:    {min(latencies):.1f} ms")
print(f"  Max latency:    {max(latencies):.1f} ms")
print(f"  P95 latency:    {sorted(latencies)[int(0.95*len(latencies))]:.1f} ms")
target = 200
passed = sum(1 for l in latencies if l < target)
print(f"  Under {target}ms:    {passed}/{len(latencies)} ({'PASS' if passed == len(latencies) else 'PARTIAL'})")

print(f"\n{SEP}")
print("  ALL API TESTS COMPLETE")
print(SEP)
