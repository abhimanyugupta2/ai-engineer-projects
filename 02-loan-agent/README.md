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
