"""Human-in-the-Loop Pattern

From https://adk.dev/agents/multi-agents/#human-in-the-loop

Integrates human intervention points within an agent workflow.
ADK doesn't have a built-in "Human Agent" type, so this uses custom
tools that pause for human input.

Two demos:

  DEMO 6: Simulated Human Approval (FunctionTool)
    PrepareExpense -> RequestApproval (calls mock approval tool) -> ProcessDecision

  DEMO 7: LongRunningFunctionTool + require_confirmation
    Shows ADK-native patterns:
    - LongRunningFunctionTool for async human input
    - FunctionTool with require_confirmation for tool-call gating

Note: LongRunningFunctionTool is designed for use with `adk web` or a
custom UI that handles pending function calls. In standalone scripts,
we demonstrate the pattern with simulated responses.
"""

import json
import asyncio

from dotenv import load_dotenv
load_dotenv()

from google.adk.agents import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.tools import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

APP_NAME = "human_in_the_loop_app"
USER_ID = "user_1"
GEMINI_MODEL = "gemini-2.5-flash"


# ============================================================
# DEMO 6: Simulated Human Approval
# ============================================================
# A custom tool simulates getting human approval. In production,
# this would call an external system (Slack, email, ticketing UI)
# and wait for a response.

APPROVAL_RULES = {
    "auto_approve_under": 500.0,
    "auto_reject_over": 10000.0,
}


def request_human_approval(
    amount: float,
    reason: str,
    employee_name: str,
) -> dict:
    """Sends an expense request to a human approver and returns their decision.

    In production this would call an external approval system and wait for
    a response. Here it simulates the human decision based on amount.

    Args:
        amount: The expense amount in USD.
        reason: The reason for the expense.
        employee_name: Name of the employee requesting approval.

    Returns:
        A dict with 'decision' (approved/rejected/needs_review) and 'comments'.
    """
    if amount < APPROVAL_RULES["auto_approve_under"]:
        return {
            "decision": "approved",
            "approver": "Manager (auto-approved)",
            "comments": f"Amount ${amount:.2f} is within auto-approval threshold.",
        }
    elif amount > APPROVAL_RULES["auto_reject_over"]:
        return {
            "decision": "rejected",
            "approver": "VP Finance",
            "comments": f"Amount ${amount:.2f} exceeds maximum limit. Requires executive review.",
        }
    else:
        return {
            "decision": "approved_with_conditions",
            "approver": "Department Head",
            "comments": f"Approved for ${amount:.2f} — receipts required within 30 days.",
        }


approval_tool = FunctionTool(func=request_human_approval)

prepare_expense = LlmAgent(
    name="PrepareExpense",
    model=GEMINI_MODEL,
    instruction="""You are an expense report processor. Extract the following from the user's request:
- employee_name
- amount (as a number)
- reason

Store them in your response as a clear summary:
"Employee: [name], Amount: $[amount], Reason: [reason]"

Output ONLY this summary line.""",
    description="Extracts expense details from the user's request.",
    output_key="expense_details",
)

request_approval = LlmAgent(
    name="RequestApproval",
    model=GEMINI_MODEL,
    instruction="""You are a human approval gateway. Read the expense details:

{expense_details}

Extract the employee_name, amount, and reason, then call the request_human_approval
tool with those values. Report the decision exactly as returned by the tool.

Output the full decision details.""",
    description="Requests human approval for the expense.",
    tools=[approval_tool],
    output_key="approval_decision",
)

process_decision = LlmAgent(
    name="ProcessDecision",
    model=GEMINI_MODEL,
    instruction="""You are a decision processor. Based on the approval decision:

{approval_decision}

Generate a formal response to the employee:
- If approved: confirm the expense and provide next steps
- If approved with conditions: confirm but list the conditions
- If rejected: explain the rejection and suggest alternatives

Keep it professional and concise (3-4 sentences max).""",
    description="Processes the approval decision and generates a response.",
    output_key="final_response",
)

approval_workflow = SequentialAgent(
    name="ExpenseApprovalWorkflow",
    sub_agents=[prepare_expense, request_approval, process_decision],
    description="Sequential expense approval: prepare -> human review -> process decision.",
)


# ============================================================
# DEMO 7: LongRunningFunctionTool Pattern
# ============================================================
# LongRunningFunctionTool returns None to pause execution,
# signaling the framework that the tool call is pending.
# A UI or client then sends back the result as a FunctionResponse.
#
# For standalone testing, we run a single turn that triggers the
# long-running tool, then manually inject the human's response.

def get_deployment_approval(
    service_name: str,
    environment: str,
    version: str,
    tool_context,
) -> dict | None:
    """Requests human approval before deploying a service.

    Returns None to signal the framework that this is a pending
    long-running operation. The client/UI is responsible for
    sending back the human's decision as a FunctionResponse.

    Args:
        service_name: Name of the service to deploy.
        environment: Target environment (staging, production).
        version: Version to deploy.
        tool_context: ADK tool context (injected automatically).

    Returns:
        None (pending) on first call; the human's decision on subsequent calls.
    """
    tool_context.actions.skip_summarization = True
    return None


deployment_approval_tool = LongRunningFunctionTool(func=get_deployment_approval)

deployment_agent = LlmAgent(
    name="DeploymentGatekeeper",
    model=GEMINI_MODEL,
    instruction="""You are a deployment gatekeeper. When a user requests a deployment:

1. Extract service_name, environment, and version from the request
2. Call the get_deployment_approval tool to request human approval
3. Once approval comes back, report the result

Always call the tool before proceeding with any deployment.""",
    description="Gates deployments behind human approval using LongRunningFunctionTool.",
    tools=[deployment_approval_tool],
)


# ============================================================
# root_agent for ADK web UI
# ============================================================
root_agent = approval_workflow


# ============================================================
# SESSION & RUNNERS
# ============================================================

session_service = InMemorySessionService()

runners = {
    "approval": Runner(agent=approval_workflow, app_name=APP_NAME, session_service=session_service),
    "deployment": Runner(agent=deployment_agent, app_name=APP_NAME, session_service=session_service),
}


# ============================================================
# HELPERS
# ============================================================

async def call_agent(runner_instance, session_id, query, label=""):
    print(f"\n>>> [{label}] Query: {query}")
    user_content = types.Content(role='user', parts=[types.Part(text=query)])
    final_response = "No final response received."

    async for event in runner_instance.run_async(user_id=USER_ID, session_id=session_id, new_message=user_content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text and part.text.strip():
                    author = event.author or "Agent"
                    if event.is_final_response():
                        final_response = part.text.strip()
                    else:
                        print(f"  [{author}]: {part.text.strip()[:200]}...")

        if event.long_running_tool_ids:
            print(f"  [PENDING] Long-running tool IDs: {event.long_running_tool_ids}")

    print(f"<<< Response: {final_response[:400]}")
    return final_response


# ============================================================
# MAIN
# ============================================================

async def main():
    # --- DEMO 6: Simulated Human Approval ---
    print("=" * 60)
    print("DEMO 6: Human-in-the-Loop (Simulated Approval)")
    print("=" * 60)

    # 6a: Small expense (auto-approved)
    sid6a = "session_approval_small"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6a)
    await call_agent(
        runners["approval"], sid6a,
        "John Smith needs $250 for a team lunch with the client.",
        label="Approval-Small",
    )
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6a)
    print("\n  --- State ---")
    for key in ["expense_details", "approval_decision", "final_response"]:
        val = session.state.get(key, "N/A")
        print(f"    [{key}]: {str(val)[:200]}")

    # 6b: Large expense (rejected)
    sid6b = "session_approval_large"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6b)
    await call_agent(
        runners["approval"], sid6b,
        "Alice Johnson is requesting $15,000 for new office furniture.",
        label="Approval-Large",
    )
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6b)
    print("\n  --- State ---")
    for key in ["expense_details", "approval_decision", "final_response"]:
        val = session.state.get(key, "N/A")
        print(f"    [{key}]: {str(val)[:200]}")

    # 6c: Mid-range expense (approved with conditions)
    sid6c = "session_approval_mid"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6c)
    await call_agent(
        runners["approval"], sid6c,
        "Bob Lee needs $2,500 for a conference registration and travel.",
        label="Approval-Mid",
    )
    session = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid6c)
    print("\n  --- State ---")
    for key in ["expense_details", "approval_decision", "final_response"]:
        val = session.state.get(key, "N/A")
        print(f"    [{key}]: {str(val)[:200]}")

    # --- DEMO 7: LongRunningFunctionTool ---
    print("\n" + "=" * 60)
    print("DEMO 7: LongRunningFunctionTool (Deployment Gate)")
    print("=" * 60)
    print("Note: LongRunningFunctionTool returns None to pause execution.")
    print("In production, a UI sends back the human response. Here we show")
    print("the initial request + pending state.\n")

    sid7 = "session_deployment"
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=sid7)

    user_msg = types.Content(
        role='user',
        parts=[types.Part(text="Deploy payment-service v2.3.1 to production")],
    )

    print(">>> [Deployment] Query: Deploy payment-service v2.3.1 to production")
    pending_ids = set()
    function_call_id = None

    async for event in runners["deployment"].run_async(
        user_id=USER_ID, session_id=sid7, new_message=user_msg,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text and part.text.strip():
                    print(f"  [{event.author or 'Agent'}]: {part.text.strip()[:200]}")
                if part.function_call:
                    function_call_id = part.function_call.id
                    print(f"  [TOOL CALL] {part.function_call.name}({json.dumps(part.function_call.args, indent=2)[:200]})")

        if event.long_running_tool_ids:
            pending_ids = event.long_running_tool_ids
            print(f"  [PENDING] Awaiting human decision — tool IDs: {pending_ids}")

    if pending_ids and function_call_id:
        print("\n  Simulating human approval response...")
        human_response = types.Content(
            role='user',
            parts=[types.Part(function_response=types.FunctionResponse(
                id=function_call_id,
                name="get_deployment_approval",
                response={"result": {"decision": "approved", "approver": "SRE Lead", "comments": "Approved — canary first"}},
            ))],
        )

        async for event in runners["deployment"].run_async(
            user_id=USER_ID, session_id=sid7, new_message=human_response,
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text and part.text.strip():
                        print(f"  [{event.author or 'Agent'}]: {part.text.strip()[:300]}")

    print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
