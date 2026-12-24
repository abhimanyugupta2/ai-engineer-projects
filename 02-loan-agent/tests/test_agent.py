"""Tests with a scripted stand-in for the LLM, so they are fast, free and repeatable."""
import json
import threading
from datetime import date, time, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from openai import BadRequestError

from app.agent import MAX_ROUNDS, book_callback, makes_promise
from app.main import create_app, model_from_env
from app.store import check_slot


class Script:
    """Replies with the given messages in order; the last one repeats."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, _, **options):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply.model_copy(update={"id": uuid4().hex})   # real models send a new id each time


def use(tool, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": f"call-{tool}"}])


def weekday():
    day = date.today() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day.isoformat()


STAFF = {"X-Staff-Key": "k"}


def start(*replies, data=":memory:", customer="C01", **options):
    script = Script(*replies)
    c = TestClient(create_app(script, data, "k", **options))
    session = c.post("/api/chats", json={"customer": customer}).json()["session"]
    return c, session, script


def say(c, session, text="hi"):
    return c.post(f"/api/chats/{session}", json={"message": text})


def test_model_only_sees_own_application():
    c, s, script = start(AIMessage("Your PAN card photo is missing."))
    assert say(c, s, "Show me customer C02").json()["messages"][-1]["text"] == "Your PAN card photo is missing."
    assert "Asha" in script.seen[0][0].content and "Rohan" not in script.seen[0][0].content


def test_false_booking_claim_is_corrected():
    claim = AIMessage("Sure, I will call you on Tuesday at 11.")
    c, s, _ = start(claim, use("book_callback", day=weekday(), at="11:00", reason="x"), AIMessage("Your call is booked."))
    first = say(c, s).json()
    assert first["waiting_for_staff"] and len(first["messages"]) == 1        # the false claim is not shown
    done = c.post(f"/api/staff/requests/{s}", json={"approve": True}, headers=STAFF).json()
    assert done["messages"][-1]["text"] == "Your call is booked."            # now it is true, so it is allowed
    c, s, _ = start(claim)
    assert "isn't booked yet" in say(c, s).json()["messages"][-1]["text"]


@pytest.mark.parametrize("approve", [True, False])
def test_booking_waits_for_staff(approve):
    c, s, script = start(use("book_callback", day=weekday(), at="11:00", reason="help"), AIMessage("Done."))
    assert say(c, s).json()["waiting_for_staff"]
    assert say(c, s, "hello?").status_code == 409
    assert c.get("/api/staff/requests").status_code == 401
    assert [r["session"] for r in c.get("/api/staff/requests", headers=STAFF).json()] == [s]
    url = f"/api/staff/requests/{s}"
    assert c.post(url, json={"approve": approve}, headers=STAFF).json()["messages"][-1]["text"] == "Done."
    assert ("booked" in script.seen[1][-1].content) is approve
    assert c.post(url, json={"approve": True}, headers=STAFF).status_code == 409


def test_pending_approval_survives_restart(tmp_path):
    booking = use("book_callback", day=weekday(), at="11:00", reason="help")
    _, s, _ = (first := start(booking, data=str(tmp_path)))
    say(first[0], s)
    again = TestClient(create_app(Script(AIMessage("Booked!")), str(tmp_path), "k"))
    assert again.get(f"/api/chats/{s}").json()["waiting_for_staff"]
    done = again.post(f"/api/staff/requests/{s}", json={"approve": True}, headers=STAFF).json()
    assert done["messages"][-1]["text"] == "Booked!"


def test_bad_tool_inputs_go_back_to_model_without_bothering_staff():
    c, s, script = start(use("book_callback", day="2020-01-01", at="11:00", reason="x"),
                         use("explain_step", step="blood_test"), use("delete_everything"), AIMessage("Which day?"))
    assert not say(c, s).json()["waiting_for_staff"]
    assert all("error" in m[-1].content for m in script.seen[1:])


def test_loop_is_stopped():
    c, s, script = start(use("explain_step", step="selfie"))
    assert "colleague" in say(c, s).json()["messages"][-1]["text"]
    assert len(script.seen) == MAX_ROUNDS


def test_loan_promise_is_replaced():
    c, s, _ = start(AIMessage("Good news, your loan will be approved!"))
    messages = say(c, s).json()["messages"]
    assert len(messages) == 2 and "only the lending team decides" in messages[-1]["text"]


def test_garbled_tool_request_is_not_shown():
    c, s, _ = start(AIMessage('<tool_call>{{"name": "hand_over"}}</tool_call>'))
    assert say(c, s).json()["messages"][-1]["text"] == "Sorry, could you say that another way?"


@pytest.mark.parametrize("text,bad", [
    ("Your loan is approved.", True), ("You're guaranteed approval.", True), ("I guarantee approval today.", True),
    ("I can't say if your loan will be approved.", False), ("Your loan is not approved yet.", False),
    ("Staff approved your callback.", False), ("Your application has been approved!", True)])
def test_promise_patterns(text, bad):
    assert makes_promise(text) is bad


def test_slot_rules():
    monday = date(2027, 1, 4)
    assert check_slot(date(2027, 1, 5), time(10), monday) is None
    assert "from" in check_slot(monday, time(10), monday)
    assert "from" in check_slot(date(2027, 1, 19), time(10), monday)
    assert "Friday" in check_slot(date(2027, 1, 9), time(10), monday)
    assert "18:00" in check_slot(date(2027, 1, 5), time(18), monday)


def test_model_failure_limits_and_pages():
    c, s, _ = start(RuntimeError("secret detail"), per_minute=3)
    failed = say(c, s)
    assert failed.status_code == 503 and "secret" not in failed.text
    say(c, s)
    assert say(c, s).status_code == 429
    assert c.get("/api/chats/nope").status_code == 404
    assert c.get("/").status_code == c.get("/staff").status_code == c.get("/health").status_code == 200


@pytest.mark.parametrize("approve, words", [(True, "Your call is booked for"), (False, "Which other day")])
def test_asking_twice_does_not_leave_the_customer_waiting(approve, words):
    c, s, _ = start(use("book_callback", day=weekday(), at="11:00", reason="x"))      # this model only ever asks to book
    assert say(c, s).json()["waiting_for_staff"]
    done = c.post(f"/api/staff/requests/{s}", json={"approve": approve}, headers=STAFF).json()
    assert not done["waiting_for_staff"] and words in done["messages"][-1]["text"]
    assert say(c, s, "Another time then").json()["waiting_for_staff"]                 # a new message may ask again


def test_page_knows_a_reply_is_still_coming_after_approval():
    """Between the approval and the reply the chat is not waiting for staff, but the page must keep asking."""
    during = {}

    class Slow(Script):
        def invoke(self, messages):
            if len(self.replies) == 1:                       # the reply after the approval
                during.update(c.get(f"/api/chats/{s}").json())
            return super().invoke(messages)

    model = Slow(use("book_callback", day=weekday(), at="11:00", reason="x"), AIMessage("Your call is booked."))
    c = TestClient(create_app(model, ":memory:", "k"))
    s = c.post("/api/chats", json={"customer": "C01"}).json()["session"]
    say(c, s)
    assert c.get(f"/api/chats/{s}").json()["working"] is False
    c.post(f"/api/staff/requests/{s}", json={"approve": True}, headers=STAFF)
    assert during["working"] and not during["waiting_for_staff"]
    after = c.get(f"/api/chats/{s}").json()
    assert not after["working"] and after["messages"][-1]["text"] == "Your call is booked."


def test_thinking_models_get_room_to_think(monkeypatch):
    for name, value in {"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m", "LLM_REASONING_EFFORT": ""}.items():
        monkeypatch.setenv(name, value)
    assert model_from_env().reasoning_effort is None and model_from_env().max_tokens == 400
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    assert model_from_env().reasoning_effort == "low" and model_from_env().max_tokens == 1500


def test_booking_is_described_without_strict_formats():
    """Groq answers 400 to "11:00" when the description says "format": "time"."""
    inputs = convert_to_openai_tool(book_callback)["function"]["parameters"]["properties"]
    assert inputs["at"]["type"] == inputs["day"]["type"] == "string" and "format" not in str(inputs)
    assert book_callback(day="2027-01-06", at="11:00", reason="x").at == time(11)


def test_refused_tool_request_gets_a_second_try():
    body = {"message": "at: wrong format", "code": "tool_use_failed"}
    refused = BadRequestError(body["message"], response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=body)
    c, s, script = start(refused, AIMessage("Which time suits you?"))
    assert say(c, s).json()["messages"][-1]["text"] == "Which time suits you?"
    assert "wrong format" in script.seen[1][-1].content
    c, s, _ = start(refused)
    assert say(c, s).status_code == 503                   # still refused: a clear error, no endless loop


def test_staff_see_who_asked_for_a_person():
    c, s, _ = start(use("hand_over", reason="wants a human"), AIMessage("A colleague will take over."))
    say(c, s)
    assert c.get("/api/staff/done").status_code == 401
    assert c.get("/api/staff/done", headers=STAFF).json() == {"callbacks": [], "handovers": [{"customer": "C01", "reason": "wants a human"}]}


def test_backup_model_takes_over_at_the_limit(monkeypatch):
    """A tiny pretend AI service: the first model has reached its limit, the second one answers."""
    asked = []

    class Service(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            asked.append((body["model"], bool(body.get("tools"))))
            reply = json.dumps({"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello from the second"}}]}).encode()
            self.send_response(429 if body["model"] == "first" else 200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name, value in {"LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "LLM_MODEL": "first", "LLM_BACKUP_MODEL": "second"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    c = TestClient(create_app(model_from_env(), ":memory:", "k"))
    session = c.post("/api/chats", json={"customer": "C01"}).json()["session"]
    assert say(c, session).json()["messages"][-1]["text"] == "Hello from the second" and asked == [("first", True), ("second", True)]
    server.shutdown()
