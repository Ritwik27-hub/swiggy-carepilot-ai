# Local API and prediction log

Start command

```text
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765
```

GET /health returned 200 in 2091.83 ms.

## Request 1 · POST /predict-risk

HTTP 200 in 209.49 ms.

Request

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value": true
}
```

Response

```json
{
  "risk_probability": 0.2585489749908447,
  "threshold": 0.2,
  "flag": true
}
```

## Request 2 · POST /predict-risk

HTTP 200 in 23.02 ms.

Request

```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value": false
}
```

Response

```json
{
  "risk_probability": 0.04682590812444687,
  "threshold": 0.2,
  "flag": false
}
```

## Request 3 · POST /predict-risk

HTTP 422 in 24.80 ms.

Request

```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value": true
}
```

Response

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

## Request 4 · POST /triage

HTTP 200 in 1392.09 ms.

Request

```json
{
  "text": "My food has not arrived and it is late"
}
```

Response

```json
{
  "category": "late_delivery",
  "confidence": 0.9996660947799683
}
```

## Request 5 · POST /triage

HTTP 200 in 30.49 ms.

Request

```json
{
  "text": "My refund has not reached my bank"
}
```

Response

```json
{
  "category": "refund_status",
  "confidence": 0.9998980760574341
}
```

## Request 6 · POST /triage

HTTP 422 in 7.75 ms.

Request

```json
{
  "text": "  "
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "  ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Request 7 · POST /ask

HTTP 200 in 95.64 ms.

Request

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "Hello, Aarav. How can I help? [MEMORY]",
  "trace": []
}
```

## Request 8 · POST /ask

HTTP 200 in 49.97 ms.

Request

```json
{
  "message": "What is my name?",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "Your name is Aarav. [MEMORY]",
  "trace": []
}
```

## Request 9 · POST /ask

HTTP 422 in 1.54 ms.

Request

```json
{
  "message": "",
  "session_id": "demo"
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Batch and real-time timing

100 predict_one calls averaged 16.036 ms per order.

One predict_batch call over 4000 orders took 145.027 ms, or 0.036 ms per order.

The largest in-memory difference across 20 orders was 0.000e+00, within 1e-9. CSV round-trip probabilities also matched.

Use batch scoring for a nightly review queue because it amortizes feature preparation and model overhead.

Use single-order scoring for a live request because the caller needs an immediate result.
