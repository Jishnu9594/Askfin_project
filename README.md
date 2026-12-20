# Final Rentals AI Engineer — take-home

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Jishnu9594/Askfin_project)

Three deliverables:

- **Task 1:** [Three improvements to AskFfin](docs/task1-improve-askffin.md)
- **Task 2:** [Hosting Qwen on AWS](docs/task2-hosting.md)
- **Task 3:** Minimal FastAPI policy chatbot in this repo. **Live demo:** https://thumb-ages-remarks-relations.trycloudflare.com (temporary Cloudflare quick tunnel; local: `http://127.0.0.1:8000`)

## Task 3: policy chatbot

A minimal FastAPI service that answers questions from the sample policy only, refuses when the policy does not contain the answer, and calls a mock `search_cars` tool when the customer wants to book.

**Policy used (only source):**

- Minimum driver age is 21. Drivers under 25 pay a young driver fee.
- A credit card in the main driver's name is required for the deposit.
- Free cancellation up to 48 hours before pickup.
- Fuel policy is full to full.
- Additional drivers can be added at the counter for a daily fee.

### Run locally

```bash
bash scripts/download_model.sh               # optional: 101 MB open-source GGUF
python3 -m pip install -r requirements.txt   # optional: local llama.cpp backend
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Without the model (or with `LLM_BACKEND=none`) the service runs in grounded deterministic mode and still answers every policy and booking request.

Open `http://127.0.0.1:8000` for the tiny UI, or call the API:

```bash
curl -s http://127.0.0.1:8000/healthz

curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is the minimum driver age?"}'

curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Book a car in Malaga from 2027-07-10 to 2027-07-17"}'

curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Do you allow pets in the car?"}'
```

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Minimal chat UI |
| `GET` | `/healthz` | Health, model status, policy topics |
| `GET` | `/policy` | The policy source used for grounding |
| `POST` | `/chat` | `{"message": "...", "history": [{"role":"user\|assistant","content":"..."}]}` |

`POST /chat` returns `reply`, `intent` (`policy` / `booking` / `refusal`), `sources` (the policy clauses used), `tool_calls` (the mock search call and result), `missing_slots`, `grounded`, `used_model`, and `model`.

### Design

- **Grounded answers.** `app/policy.py` holds the policy store. A question is matched to relevant clauses only; out-of-scope questions get a refusal. Known under-specified questions (“how much is the young driver fee?”) explicitly say the policy does not specify an amount instead of inventing one.
- **Open-source model with a hard guardrail.** `app/llm.py` runs `SmolLM2-135M-Instruct-Q4_K_M` locally through `llama.cpp` (an OpenAI-compatible endpoint can be configured instead). The 135M model is deliberately tiny and runs on CPU, but it is not trusted: every generated answer must pass number, contradiction, content-word and required-fact checks in `_validate_model_answer`. If the model is unavailable or rambles outside the policy, the exact policy clause is returned. This is why a request can return `used_model: false` while still being model-backed: the deterministic fallback is the product-safe answer.
- **Booking.** `app/tools.py` handles booking intent, city/date slot extraction (ISO, month names, relative dates, durations), rejection of past/invalid dates, and a deterministic mock `search_cars(city, pickup_date, return_date)`. Booking search is called only when city and both dates are known; otherwise the reply asks only for missing slots. A follow-up containing the missing slot reuses earlier slots from `history`.
- **No real booking is created.** `search_cars` is a mock and returns three sample cars with deterministic prices. The real app would replace that function with the supplier/aggregator search API.
- **Trade-offs / next steps.** The 135M model takes roughly 1–2 seconds per un-cached policy generation on this CPU and mostly fails strict validation, so the extractive fallback does the heavy lifting; a larger Qwen/Llama model would be used in production. History is kept client-side and only used to recover booking slots. There is no auth, rate limit, or persistence in this minimal demo.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BACKEND` | `auto` | `auto`, `remote`, or `none` (deterministic only) |
| `MODEL_PATH` | `models/smollm2-135m-instruct-q4_k_m.gguf` | Local GGUF path |
| `LLM_BASE_URL` | unset | OpenAI-compatible endpoint for remote mode |
| `LLM_MODEL` | `gpt-oss:20b` | Remote model name |
| `LLM_API_KEY` | unset | Remote API key |
| `LLM_TIMEOUT` | `15` | Remote request timeout in seconds |
| `N_THREADS` | up to 4 | llama.cpp CPU threads |

### Tests

```bash
LLM_BACKEND=none python3 -m unittest discover -s tests -v
```

20 tests cover policy grounding, refusals, specific “not specified” answers, model hallucination/contradiction fallbacks, booking slot extraction, the mock tool, date validation, and follow-up slot reuse.

### Docker / Render Free

```bash
docker build -t finalrentals-chat .
docker run -p 8000:8000 -e LLM_BACKEND=none finalrentals-chat
```

The Docker image is configured for Render's free web service (`render.yaml`): it listens on Render's `$PORT`, has health check `/healthz`, excludes the 101 MB GGUF via `.dockerignore`, and runs in grounded deterministic mode (`LLM_BACKEND=none`). On Render Free: 512 MB RAM / 0.1 CPU, sleeps after 15 min idle (~1 min cold start), stable `https://*.onrender.com` URL. For the local model, run the app directly with `uvicorn` as above.

To deploy: push this folder to a GitHub/GitLab repo, then in Render choose **New → Blueprint** (or **New → Web Service → Docker**) and select the repo. `render.yaml` supplies the free plan and `LLM_BACKEND=none`.

### Keeping the public demo alive

The demo runs on this machine behind a temporary Cloudflare quick tunnel. A detached supervisor (`scripts/supervise_demo.sh`) restarts `uvicorn` or `cloudflared` if either exits and writes the current URL to `LIVE_URL.txt`.

- Check status: `pgrep -af 'supervise_demo|uvicorn app.main|cloudflared tunnel'`
- Check URL: `cat /home/jishnu/finalrentals-ai/LIVE_URL.txt`
- Health check: `curl -sS https://thumb-ages-remarks-relations.trycloudflare.com/healthz`
- If `cloudflared` ever restarts, its quick-tunnel URL changes; read `LIVE_URL.txt` and update the link you shared. The machine must stay powered on and online.
