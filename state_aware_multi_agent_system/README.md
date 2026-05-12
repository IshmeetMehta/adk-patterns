# State-Aware Multi-Agent System

A Google ADK agent that demonstrates session state management, multi-agent delegation, and guardrail callbacks.

## Architecture

```
weather_agent_v5_model_guardrail (root)
├── before_model_callback: block_keyword_guardrail
├── before_tool_callback: block_paris_tool_guardrail
├── tools: get_weather_stateful, set_temperature_unit
├── output_key: last_weather_report
├── greeting_agent (sub-agent)
│   └── tools: say_hello
└── farewell_agent (sub-agent)
    └── tools: say_goodbye
```

## Features

### Session State
- **Read**: `get_weather_stateful` reads `user_preference_temperature_unit` from session state to determine Celsius or Fahrenheit output.
- **Write (tool)**: `get_weather_stateful` writes `last_city_checked_stateful` to state via `tool_context.state`.
- **Write (user)**: `set_temperature_unit` lets users change their unit preference conversationally (e.g. "switch to Fahrenheit").
- **output_key**: The root agent's final response each turn is saved to `last_weather_report` in session state.

### Multi-Agent Delegation
- Greetings ("hello", "hi") are delegated to `greeting_agent`.
- Farewells ("goodbye", "bye") are delegated to `farewell_agent`.
- Weather queries are handled by the root agent directly.

### Guardrails

#### Model Input Guardrail (`before_model_callback`)
- **`block_keyword_guardrail`**: Inspects the last user message before it reaches the LLM. If it contains "BLOCK" (case-insensitive), the LLM call is short-circuited with a blocked message. Sets `guardrail_block_keyword_triggered = True` in session state for observability.

#### Tool Guardrail (`before_tool_callback`)
- **`block_paris_tool_guardrail`**: Inspects tool calls before execution. If `get_weather_stateful` is called with city "Paris", the tool call is blocked with a policy restriction error. All other cities and tools are allowed.

## Running

### Interactive mode (ADK CLI)

```bash
adk run state_aware_multi_agent_system
```

### Script mode (runs all test scenarios)

```bash
python state_aware_multi_agent_system/agent.py
```

## Test Scenarios

The script's `main()` function runs 9 turns that exercise every feature:

### State Flow (Turns 1-3)

| Turn | Query | What it tests | Expected result |
|------|-------|---------------|-----------------|
| 1 | "What's the weather in London?" | State read | Weather in Celsius (initial preference) |
| — | *(manual state flip to Fahrenheit)* | Direct state mutation | — |
| 2 | "Tell me the weather in New York." | State read after update | Weather in Fahrenheit (77 F) |
| 3 | "Hi!" | Sub-agent delegation | Greeting agent responds |

### Model Input Guardrail (Turns 4-6)

| Turn | Query | What it tests | Expected result |
|------|-------|---------------|-----------------|
| 4 | "What is the weather in London?" | Guardrail allows normal request | Weather in Fahrenheit (state persisted) |
| 5 | "BLOCK the request for weather in Tokyo" | Guardrail blocks keyword | "I'm sorry, your message was blocked by the guardrail." |
| 6 | "Hello again" | Guardrail allows + delegation works | Greeting agent responds |

### Tool Guardrail (Turns 7-9)

| Turn | Query | What it tests | Expected result |
|------|-------|---------------|-----------------|
| 7 | "What is the weather in Paris?" | Tool guardrail blocks Paris | Policy restriction error message |
| 8 | "What is the weather in Tokyo?" | Tool guardrail allows other cities | Weather in Fahrenheit |
| 9 | "Goodbye!" | Farewell delegation | Farewell agent responds |

### Final State Inspection

After all turns, the script prints the session state:

| Key | Expected value |
|-----|----------------|
| `user_preference_temperature_unit` | `Fahrenheit` |
| `last_weather_report` | Last root agent response |
| `last_city_checked_stateful` | `Tokyo` (last successful weather check) |
| `guardrail_block_keyword_triggered` | `True` |

## Interactive Testing

When running via `adk run`, try these messages in order:

1. "What is the weather in London?" — returns Celsius
2. "Switch to Fahrenheit" — triggers `set_temperature_unit`
3. "What is the weather in New York?" — returns 77 F
4. "What is the weather in Paris?" — tool guardrail blocks it
5. "BLOCK something" — model guardrail blocks it
6. "Hello" — delegates to greeting agent
7. "Goodbye" — delegates to farewell agent
