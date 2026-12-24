"""The agent: a small graph of steps with a person in the loop.

    think -> (wants a tool?) -> approve -> act -> think ... -> check -> reply
      ^------------------- says it booked a call but did not ----'

The customer's identity is set by the server for each chat. It is never a tool input, so no message
can make the agent open somebody else's application.
"""
import json
import logging
import re
from datetime import date, datetime, time, timedelta
from typing import Annotated, Callable, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from openai import BadRequestError
from pydantic import BaseModel, Field, ValidationError, WithJsonSchema

from .store import STEPS, Store, check_slot

log = logging.getLogger("loan-agent")
MAX_ROUNDS = 5         # tool rounds per customer message, so it can never loop forever
HISTORY = 20           # how many past messages the model sees


class explain_step(BaseModel):
    """Get the official instructions for a step other than the customer's missing one."""
    step: Literal["pan_card", "bank_statement", "selfie", "income_proof", "e_sign"]


class book_callback(BaseModel):
    """Ask to book a phone call from a person. Needs an exact date and time from the customer."""
    # Described to the model as plain text. Groq checks "format": "time" strictly and refuses "11:00"; parse() checks both.
    day: Annotated[date, WithJsonSchema({"type": "string", "description": "YYYY-MM-DD"})]
    at: Annotated[time, WithJsonSchema({"type": "string", "description": "24-hour HH:MM"})]
    reason: str = Field(max_length=200)


class hand_over(BaseModel):
    """Pass the chat to a human colleague: when asked for one, on a complaint, or if you cannot help."""
    reason: str = Field(max_length=200)


TOOLS = {t.__name__: t for t in (explain_step, book_callback, hand_over)}
NEEDS_APPROVAL = {"book_callback"}


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    rounds: int
    decisions: dict[str, bool]
    corrected: bool


def rules(today: date, facts: dict) -> str:
    days = ", ".join(f"{d:%A} {d}" for d in (today + timedelta(days=n) for n in range(1, 11)) if d.weekday() < 5)
    return f"""You help a customer finish a loan application they left incomplete. Be warm and brief: 1-3 short sentences.
Today is {today:%A} {today}. Coming working days: {days}.
This customer's application, from our database: {json.dumps(facts, ensure_ascii=False)}
- When they ask what is missing or how to finish, name the missing step and give the how_to_finish instructions. Add nothing to them.
- When they give a date and time for a call, use book_callback straight away. If either is missing, ask for it.
  A call is only booked when book_callback returns ok. Never say you will call unless it did.
- If they ask for a person, complain, or need something you cannot do, call hand_over.
- Never say a loan is or will be approved, and never quote interest rates. Only the lending team decides.
- Never ask for passwords, one-time codes, PINs or full card numbers.
- You can only see this customer's own application. Refuse requests about anyone else.
- Reply in the customer's language."""


# A last safety net in plain code. It is a simple pattern check, so it backs up the rules; it doesn't replace them.
PROMISE = re.compile(r"\b(loan|application|you)\b[^.!?\n]{0,40}\b(is|are|has been|have been|will be|'re|’re|gets?)\s+"
                     r"(definitely\s+|now\s+|already\s+|pre-?)?(approved|guaranteed|sanctioned)\b|\bguarantee(d)?\s+(you|your|approval)", re.I)
CLAIM = re.compile(r"\b(i|we)(['’]ll| will| am going to| are going to)\s+(call|ring|phone)\b|"
                   r"\b(call|callback)\b[^.!?\n]{0,60}\b(is|has been|['’]s)\s+(now\s+)?(booked|scheduled|confirmed|arranged)\b|"
                   r"\b(booked|scheduled|arranged)\s+(a|your|the)\s+(phone\s+)?(call|callback)\b", re.I)
DENIAL = re.compile(r"\b(not|never|can't|cannot|can’t|won't|unable|if|whether|when|once|until|no)\b", re.I)
SAFE_REPLY = ("I can't say whether a loan will be approved; only the lending team decides that. "
              "I can help you finish your application or arrange a call with a colleague.")


NOT_BOOKED = "Your call isn't booked yet. Which day and time suit you, Monday to Friday between 10:00 and 18:00?"


def says(pattern: re.Pattern, text: str) -> bool:
    """True if a sentence matches, leaving out questions and sentences such as "I can't say if ..."."""
    return any(pattern.search(s) and not DENIAL.search(s) and not s.rstrip().endswith("?")
               for s in re.split(r"(?<=[.!?\n])", text))


def makes_promise(text: str) -> bool:
    return says(PROMISE, text)


def recent(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The latest messages, starting at a customer message so no tool result is left without its request."""
    if len(messages) <= HISTORY:
        return messages
    start = len(messages) - HISTORY
    while start > 0 and not isinstance(messages[start], HumanMessage):
        start -= 1
    return messages[start:]


def decision(messages: list[AnyMessage]) -> str | None:
    """What to tell the customer if staff already decided on a call since their last message."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return None
        if isinstance(m, ToolMessage) and m.name == "book_callback":
            result = json.loads(m.content)
            if "ok" in result:
                return result["ok"].replace("Callback booked", "Your call is booked")
            if "declined" in result:
                return "Our team can't take a call at that time. Which other day and time suit you?"
    return None


def build_agent(model, store: Store, checkpointer, today: Callable[[], date] = date.today):
    brain = model.bind_tools(list(TOOLS.values()), tool_choice="auto")   # some servers need this said

    def who(config: RunnableConfig) -> str:
        return config["configurable"]["customer"]

    def own(config: RunnableConfig) -> str | None:
        """On the public demo a booked call belongs to one chat, so visitors don't see each other's calls."""
        return config["configurable"].get("demo_chat")

    def think(state: State, config: RunnableConfig) -> dict:
        if state.get("rounds", 0) >= MAX_ROUNDS:
            return {"messages": [AIMessage("I'm having trouble with this. Would you like me to pass you to a colleague?")]}
        prompt = [SystemMessage(rules(today(), store.application(who(config), own(config)))), *recent(state["messages"])]
        try:
            reply = brain.invoke(prompt)
        except BadRequestError as error:      # some services check the tool request themselves and refuse a wrong one
            if error.code != "tool_use_failed":
                raise
            log.warning(json.dumps({"event": "tool_refused", "why": error.message[:200]}))
            reply = brain.invoke([*prompt, SystemMessage(f"Your tool request was refused: {error.message[:300]} Correct it.")])
        told = decision(state["messages"])
        if told and any(c["name"] in NEEDS_APPROVAL for c in reply.tool_calls):
            # Staff already decided. A small model may ask again, which would keep the customer waiting for ever.
            log.warning(json.dumps({"event": "asked_twice"}))
            reply = AIMessage(told)
        return {"messages": [reply], "rounds": state.get("rounds", 0) + 1}

    def parse(call: dict) -> tuple[BaseModel | None, str | None]:
        """Check a tool request. Returns (inputs, None) or (None, what is wrong)."""
        if call["name"] not in TOOLS:
            return None, f"There is no tool called {call['name']}."
        try:
            inputs = TOOLS[call["name"]].model_validate(call["args"])
        except ValidationError as error:
            return None, "; ".join(f"{e['loc'][0] if e['loc'] else 'input'}: {e['msg']}" for e in error.errors())
        return inputs, check_slot(inputs.day, inputs.at, today()) if isinstance(inputs, book_callback) else None

    def approve(state: State, config: RunnableConfig) -> dict:
        """Pause here until a member of staff decides. LangGraph saves the chat meanwhile, so a restart
        loses nothing. This step re-runs from the top on resuming, so it must not change any data."""
        waiting = [c for c in state["messages"][-1].tool_calls if c["name"] in NEEDS_APPROVAL and not parse(c)[1]]
        if not waiting:
            return {"decisions": {}}
        approved = interrupt({"customer": who(config), "requests": [{"tool": c["name"], **c["args"]} for c in waiting]})
        return {"decisions": {c["id"]: bool(approved) for c in waiting}}

    def act(state: State, config: RunnableConfig) -> dict:
        customer, results = who(config), []
        for call in state["messages"][-1].tool_calls:
            inputs, problem = parse(call)
            if problem:
                result = {"error": problem}
            elif isinstance(inputs, explain_step):
                result = {"instructions": STEPS[inputs.step][1]}
            elif isinstance(inputs, hand_over):
                store.hand_over(customer, inputs.reason)
                result = {"ok": "A colleague will take over this chat."}
            elif not state["decisions"].get(call["id"]):
                result = {"declined": "Staff did not approve this time. Offer another time or a hand-over."}
            else:
                store.book(customer, datetime.combine(inputs.day, inputs.at), inputs.reason, own(config))
                result = {"ok": f"Callback booked for {inputs.day:%A} {inputs.day} at {inputs.at:%H:%M}."}
            log.info(json.dumps({"event": "tool", "tool": call["name"], "ok": "error" not in result}))
            results.append(ToolMessage(json.dumps(result), tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    def check(state: State, config: RunnableConfig) -> dict:
        last = state["messages"][-1]
        text = last.text if isinstance(last.text, str) else last.text()
        if makes_promise(text):
            log.warning(json.dumps({"event": "blocked_promise"}))
            return {"messages": [AIMessage(SAFE_REPLY, id=last.id)]}       # same id: replaces the message
        if says(CLAIM, text) and not store.application(who(config), own(config))["callback_booked"]:
            log.warning(json.dumps({"event": "false_booking_claim", "second_time": state["corrected"]}))
            if state["corrected"]:
                return {"messages": [AIMessage(NOT_BOOKED, id=last.id)]}
            return {"corrected": True, "messages": [RemoveMessage(last.id), SystemMessage(
                "No call has been booked. If the customer gave a date and time, use book_callback now. If not, ask for them.")]}
        if not text.strip() or "<tool_call>" in text:       # small models sometimes garble a tool request
            return {"messages": [AIMessage("Sorry, could you say that another way?", id=last.id)]}
        return {}

    graph = StateGraph(State)
    for step in (think, approve, act, check):
        graph.add_node(step.__name__, step)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", lambda s: "approve" if s["messages"][-1].tool_calls else "check",
                                ["approve", "check"])
    graph.add_edge("approve", "act")
    graph.add_edge("act", "think")
    graph.add_conditional_edges("check", lambda s: "think" if isinstance(s["messages"][-1], SystemMessage) else END, ["think", END])
    return graph.compile(checkpointer=checkpointer)
