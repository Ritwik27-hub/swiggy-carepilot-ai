"""Run the scripted conversation and eight acceptance scenarios."""

from pathlib import Path

import pandas as pd

from src.agent import run_agent
from src.data import markdown_table
from src.memory import Memory

SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
]


def evaluate():
    session = Memory()
    transcript = [run_agent(message, session) for message in SCRIPT]
    scenarios = [run_agent(message, Memory()) for message, _, _ in SCENARIOS]
    rows = []
    for i, ((message, delay, amount), result) in enumerate(zip(SCENARIOS, scenarios), 1):
        actions = [entry["action"] for entry in result["trace"]]
        observations = [entry["observation"] for entry in result["trace"]]
        compensation = next((o for o in observations if "compensation_inr" in o), {})
        if i <= 5:
            matches = compensation.get("delay_min") == delay and compensation.get("compensation_inr") == amount
            actual = f"delay {compensation.get('delay_min')}, INR {compensation.get('compensation_inr')}, {compensation.get('policy_id')}"
        elif i == 6:
            matches = actions == ["get_order_details"] and "error" in observations[0] and "couldn't find" in result["answer"]
            actual = result["answer"]
        elif i == 7:
            matches = not actions and "valid order ID" in result["answer"]
            actual = result["answer"]
        else:
            matches = actions == ["search_policy"] and "[P02]" in result["answer"]
            actual = result["answer"]
        rows.append({"scenario": i, "message": message, "tools called": ", ".join(actions) or "none",
                     "result": actual, "matches expected": bool(matches)})
    return transcript, pd.DataFrame(rows)


def write_report():
    transcript, scenarios = evaluate()
    rules = pd.DataFrame([
        {"condition": "Empty message or malformed ID", "action": "Refuse without tools"},
        {"condition": "Well-formed ID", "action": "Verify with get_order_details and stop if missing"},
        {"condition": "Verified ID or remembered lateness follow-up", "action": "Call check_delay_compensation"},
        {"condition": "Explicit refund-risk question with verified ID", "action": "Call predict_refund_risk"},
        {"condition": "Policy question", "action": "Call search_policy"},
        {"condition": "Earlier-message question", "action": "Recall similar user turns"},
        {"condition": "Name, city or order reminder", "action": "Read saved key facts"},
    ])
    validation = []
    for message in ["", "Where is ORD00026?", "ORD999999 never reached me"]:
        result = run_agent(message, Memory())
        validation.append({"input": repr(message), "tools": ", ".join(t["action"] for t in result["trace"]) or "none", "answer": result["answer"]})
    report = ["# Care agent report", "## Routing rules", markdown_table(rules),
              "Validate empty messages and malformed IDs before calling tools. Verify a well-formed order ID with get_order_details. Stop if it is not found.",
              "For verified orders, call check_delay_compensation. Reuse the last verified ID for lateness or compensation follow-ups. Call predict_refund_risk when the customer asks about refund risk.",
              "Use search_policy for policy questions. For questions about earlier messages, use vector recall. For name, city or order reminders, use the saved key facts.",
              "The ticket classifier supplies a category during perception. Explicit routing rules take priority for order validation and memory.",
              "## Scripted session"]
    for i, (message, result) in enumerate(zip(SCRIPT, transcript), 1):
        actions = ", ".join(entry["action"] for entry in result["trace"]) or "none"
        recalled = "; ".join(f"turn {r['turn']} (cosine {r['score']:.4f}), {r['text']}" for r in result["recalled_turns"]) or "none"
        report.extend([f"### Turn {i}", f"User: {message}", f"Answer: {result['answer']}",
                       f"Tools called: {actions}. Buffer view: {result['buffer_tokens']} tokens. Older messages dropped: {result['older_turns_dropped']}.",
                       f"Recalled turns: {recalled}."])
    report.extend(["## Validation cases", markdown_table(pd.DataFrame(validation)),
                   "## Scenario evaluation", markdown_table(scenarios), "## Single agent or several",
                   "One agent keeps validation, tool routing and memory in a single trace.",
                   "The tools have clear inputs and a small set of responsibilities.",
                   "A shared session makes follow-up questions easier to handle.",
                   "Separate agents may help if policy research and order operations need different permissions.",
                   "An order agent could verify IDs and return delivery and risk details.",
                   "A policy agent could retrieve passages and return citations.",
                   "A coordinator could pass verified order facts and policy results to the response stage.",
                   "The additional handoffs would need their own validation and monitoring."])
    Path("docs/agent_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return transcript, scenarios


if __name__ == "__main__":
    transcript, scenarios = write_report()
    for i, item in enumerate(transcript, 1):
        print(i, item["answer"], "tools", [t["action"] for t in item["trace"]], "recall", [(r["turn"], round(r["score"], 4)) for r in item["recalled_turns"]])
    print(scenarios.to_string(index=False))
