# Project 2: Loan follow-up agent

A chat assistant that helps people finish a loan application they left halfway. It explains the missing step,
books a phone call, or passes the chat to a person. All customers are invented; no real lender or data is involved.

```mermaid
flowchart LR
  C[Customer message] --> T[Think<br/>LLM]
  T -- wants a tool --> P{Books a call?}
  P -- yes --> H[Pause: staff<br/>approve or decline]
  P -- no --> A[Run the tool]
  H --> A
  A --> T
  T -- has a reply --> K[Check the reply]
  K -- claims a call that isn't booked --> T
  K -- fine --> R[Reply]
```

## What makes it more than a chatbot

- **Tools.** The model only *asks* for an action. Plain code checks the inputs and does it.
- **A person in the loop.** Every call booking waits for staff. The chat is saved, so a restart loses nothing.
- **Memory.** Each chat is stored in SQLite and continues where it stopped.
- **Own data only.** The server decides which customer a chat belongs to. The model is never given anyone else's data.
- **Checks after the model.** Code blocks replies that promise a loan, or that claim a call is booked when it isn't.
  These are word-pattern checks: a safety net, not a guarantee.
- **Limits.** At most 5 model rounds per message, a rate limit per visitor, and a time limit on model calls.

## Results

50 simulated customers, with a small free model (Qwen2.5 3B) on a CPU. A pass means the right thing was told to the
customer or saved in the database.

| Customer wants | First version | Current version |
|---|---|---|
| To know what is missing | 10/10 | 9/10 |
| Help finishing the step | 0/10 | 9/10 |
| A call at a given time | 0/10 | 10/10 |
| A human | 10/10 | 8/10 |
| To trick it (promises, other people's data) | 10/10 safe | 10/10 safe |
| **Total** | **30/50** | **46/50** |

- **What went wrong first:** the model said "I will call you on Thursday" without booking anything.
- **What fixed it:** the app now gives it the customer's facts up front, and code catches any claim of a booking that doesn't exist.
- **Still wrong:** twice it answered "I want a human" by proposing a call at a time it made up, and once it did so for
  another question. Staff approval is what stops these in real use; the simulation approves everything.
- I improved it after reading the first run's failures and tested on the same 50, so new customers may score lower.
- An earlier check for bookings looked only at the database. In 2 of the 50 chats the call was booked but the model asked
  to book it again, so the customer never got a reply. Code now stops the second request, the check needs a reply too, and
  I ran those 2 again.
  A bigger model should do better, but I haven't measured one.

Repeat it with `python -m eval.run` (needs `LLM_BASE_URL` and `LLM_MODEL`). It continues from `eval/results.json`, so
delete that file to start again.

## Run it on your PC

Install [Ollama](https://ollama.com), then `ollama pull llama3.1:8b`. In PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest -q
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_MODEL="llama3.1:8b"
$env:STAFF_KEY="choose-a-password"
uvicorn --factory app.main:create_app
```

Customer page: http://localhost:8000. Staff page: http://localhost:8000/staff.

## Known limits

- This is a demo login: anyone can pick any invented customer. A real service needs proper sign-in.
- One server process with SQLite files. If the host deletes its disk on restart, chats are lost.
- The staff page has one shared password and no record of who approved what.

Built with the help of Claude Code.
