# Agent Routing

Python implementation of the routing patterns from the [ADK Agent Routing docs](https://adk.dev/agents/routing/).

`RoutedAgent` is currently TypeScript-only in the ADK SDK, so this module implements the same patterns using a custom `BaseAgent`-based `RoutedAgent` class with identical semantics:

- Router function selects **one** agent per invocation
- Failover if the selected agent fails **before** yielding events
- A failed key cannot be re-selected
- Router can be sync or async

## Files

| File | Description |
|------|-------------|
| `agent.py` | All 4 routing patterns + reusable `RoutedAgent` class |
| `.env` | Vertex AI credentials |
| `__init__.py` | Package marker |

## Prerequisites

1. Activate the virtual environment from the project root:
   ```bash
   cd /home/ishmeetm/adk_patterns
   source .venv/bin/activate
   ```

2. GCP credentials configured via `.env`.

---

## Demo 1: Basic Routing (Config-Based Selection)

Routes between agents based on a runtime configuration value. The same query gets different responses depending on which agent is selected.

```
RoutedAgent
  ├── "formal" → FormalAgent (professional tone)
  └── "casual" → CasualAgent (friendly tone)

Router: returns config["selected_agent"]
```

**What to verify:**
- Same query ("What is machine learning?") produces a formal response when `config["selected_agent"] = "formal"` and a casual response when set to `"casual"`
- The tone is noticeably different between the two

---

## Demo 2: Fallback on Error

Primary agent fails before yielding events (simulated service outage). The router is called again with `error_context` and selects a fallback agent.

```
RoutedAgent
  ├── "primary"  → PremiumServiceAgent (raises ConnectionError)
  └── "fallback" → FallbackAgent (general knowledge)

Router: try "primary" first → on failure, return "fallback"
```

**What to verify:**
- Log shows: `Primary failed: Premium API is down for maintenance. Falling back.`
- Fallback agent mentions that premium data was unavailable
- Final response comes from `FallbackAgent`

---

## Demo 3: Planning Mode

Switches between a basic agent (read + write tools) and a planning agent (read-only, analysis-focused) based on a runtime flag. Demonstrates dynamic behavior switching.

```
RoutedAgent
  ├── "basic"    → BasicAssistant (read_file + write_file tools)
  └── "planning" → PlanningAssistant (read_file only, structured analysis)

Router: returns "planning" if planning_mode enabled, else "basic"
```

**What to verify:**
- With `planning_mode = False`: agent reads the file AND writes changes
- With `planning_mode = True`: agent reads the file and provides analysis/recommendations WITHOUT making changes
- Planning agent output has structured sections (Analysis, Recommended Changes)

---

## Demo 4: Auto-Routing by Complexity (LLM Classifier)

Uses a lightweight LLM call inside the router to classify input complexity and route to the appropriate agent. The router function is async.

```
RoutedAgent
  ├── "simple"  → SimpleAssistant (short, direct answers)
  └── "complex" → ExpertAssistant (detailed analysis + google_search)

Router (async): calls Gemini to classify input → returns "simple" or "complex"
```

**What to verify:**
- Simple query ("What is the capital of France?") → classified as `simple`, gets a short answer
- Complex query ("Compare microservices vs monolithic...") → classified as `complex`, gets a detailed, structured response
- Log shows `[Classifier] Input classified as: simple/complex`

---

## Run All Demos

```bash
cd agent_routing
python agent.py
```

## Run with ADK Web UI

Uses the auto-routing agent (Demo 4) as `root_agent`:

```bash
cd agent_routing
adk web .
```

Try queries of varying complexity to see auto-routing in action.

---

## Run Individual Demos

### Demo 1 — Basic Routing
```bash
cd agent_routing
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID, basic_config

async def main():
    # Test formal
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t1a')
    basic_config['selected_agent'] = 'formal'
    await call_agent(runners['basic'], 't1a', 'Tell me about Python programming', label='Formal')

    # Test casual
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t1b')
    basic_config['selected_agent'] = 'casual'
    await call_agent(runners['basic'], 't1b', 'Tell me about Python programming', label='Casual')

asyncio.run(main())
"
```

### Demo 2 — Fallback on Error
```bash
cd agent_routing
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t2')
    await call_agent(runners['fallback'], 't2', 'Explain quantum computing basics', label='Fallback')

asyncio.run(main())
"
```

### Demo 3 — Planning Mode
```bash
cd agent_routing
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID, planning_mode

async def main():
    # Basic mode (read + write)
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t3a')
    planning_mode['enabled'] = False
    await call_agent(runners['planning'], 't3a', 'Read app.py and add error handling to the home route', label='Basic')

    # Planning mode (read-only analysis)
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t3b')
    planning_mode['enabled'] = True
    await call_agent(runners['planning'], 't3b', 'Read app.py and suggest improvements for production readiness', label='Planning')

asyncio.run(main())
"
```

### Demo 4 — Auto-Routing by Complexity
```bash
cd agent_routing
python -c "
import asyncio
from dotenv import load_dotenv
load_dotenv()
from agent import runners, session_service, call_agent, APP_NAME, USER_ID

async def main():
    # Simple question
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t4a')
    await call_agent(runners['auto'], 't4a', 'What color is the sky?', label='Simple')

    # Complex question
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id='t4b')
    await call_agent(runners['auto'], 't4b', 'Analyze the tradeoffs between SQL and NoSQL databases for a high-traffic e-commerce platform with real-time inventory tracking', label='Complex')

asyncio.run(main())
"
```

---

## Expected Output

**Demo 1:** Same question, two different tones. Formal uses complete sentences and professional language; casual uses contractions, humor, and informal style.

**Demo 2:** Primary agent fails immediately (ConnectionError), router logs the fallback, and `FallbackAgent` answers the question while noting the premium service was unavailable.

**Demo 3:** Basic mode reads AND writes files; planning mode reads files and produces structured analysis (sections: Analysis, Recommended Changes) without writing.

**Demo 4:** Classifier routes simple queries to `SimpleAssistant` (short responses) and complex queries to `ExpertAssistant` (detailed, structured responses with potential web search).

---

## Pattern Summary

| # | Pattern | Router Logic | Key Concept |
|---|---------|-------------|-------------|
| 1 | Basic Routing | Config lookup | Runtime agent selection |
| 2 | Fallback on Error | `error_context.failed_keys` check | Pre-yield failure → retry |
| 3 | Planning Mode | Boolean flag | Behavior switching (tool restriction) |
| 4 | Auto-Routing | Async LLM classifier call | Input-driven agent selection |

## RoutedAgent Contract

| Behavior | Description |
|----------|-------------|
| Initial call | Router called without `error_context` |
| Pre-yield failure | Router called again with `error_context` (failed_keys + last_error) |
| Post-yield failure | Error propagates directly (partial results already emitted) |
| Re-selection guard | A failed key cannot be re-selected |
| Router returns None | Routing stops, last error is raised |
