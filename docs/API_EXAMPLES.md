# API Examples

## Health check

```bash
curl http://localhost:8000/health
```

## Model info

```bash
curl http://localhost:8000/model-info
```

## Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "food_category": "bread_and_cereals",
    "region": "UK",
    "months_ahead": 1,
    "monthly_food_spend": 250
  }'
```

## Python request

```python
import requests

url = "http://localhost:8000/predict"
payload = {
    "food_category": "bread_and_cereals",
    "region": "UK",
    "months_ahead": 1,
    "monthly_food_spend": 250,
}

response = requests.post(url, json=payload)
print(response.json())
```
