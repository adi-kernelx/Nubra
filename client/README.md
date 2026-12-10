# `nubra-planner-client`

Standalone Python SDK (`planner_client`) for the SEBI/NSE Compliance Planner API.

## Install

```bash
pip install ./client
```

## Quick Example (Sync & Async)

```python
import asyncio
from planner_client import AsyncPlannerClient, PlannerClient

with PlannerClient("http://127.0.0.1:8000") as client:
    res = client.plan("A broker wants retail clients to run Python algos via API.", max_cost_usd=0.05)
    print(res.meta.request_id, res.meta.cost_usd, len(res.response.plan))

async def main() -> None:
    async with AsyncPlannerClient("http://127.0.0.1:8000") as client:
        res = await client.plan("An algo vendor wants clients to share one API key.")
        print(res.meta.cost_usd, await client.usage())

asyncio.run(main())
```
