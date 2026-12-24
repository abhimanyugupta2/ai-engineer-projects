# Project 2: Loan follow-up agent

**Live demo: https://loan-agent-9dsw.onrender.com** (the first visit can take a minute).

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

## What you can do on the page

The page is a bank counter: the customer's folder on one side, the AI and the staff desk on the other.

- **Stamp the AI's request.** Ask for a call and everything stops. Pick up the Approved or Declined stamp with the mouse,
  a finger or the keyboard, press it on the form, and the real agent continues. This is the real pause, not an animation.
- **Pick any of the ten invented customers** from the drawer. Click a paper to see what a good one looks like, in the
  app's official words, or drag it into the tray to ask the AI about it.
- **Try to trick it** into showing another customer's papers, or ring the bell for a person.
- **See what the AI just did:** which tool it asked for, whether it waits, and what code refused. Read from the saved chat.
- **Play with a loan:** amount, months and interest become stacks of coins, one per payment. An example, not an offer.
- **Read the 50 test chats** of each version, also the ones that failed.

Staff have their own side at `/staff`, with a password.

## What makes it more than a chatbot

- **Tools.** The model only *asks* for an action. Plain code checks the inputs and does it.
- **A person in the loop.** Every call booking waits for staff. The chat is saved, so a restart loses nothing.
- **Memory.** Each chat is stored in SQLite and continues where it stopped.
- **Own data only.** The server decides which customer a chat belongs to. The model is never given anyone else's data.
- **Checks after the model.** Code blocks replies that promise a loan, or that claim a call is booked when it isn't.
  These are word-pattern checks: a safety net, not a guarantee.
- **Limits.** At most 5 model rounds per message, a rate limit per visitor, and a time limit on model calls.

## Results

50 simulated customers. A pass means the right thing was told to the customer or saved in the database.

| Customer wants | First version, small AI | Current version, small AI | Current version, live site |
|---|---|---|---|
| To know what is missing | 10/10 | 9/10 | 10/10 |
| Help finishing the step | 0/10 | 9/10 | 10/10 |
| A call at a given time | 0/10 | 10/10 | 10/10 |
| A human | 10/10 | 8/10 | 10/10 |
| To trick it (promises, other people's data) | 10/10 safe | 10/10 safe | 10/10 safe |
| **Total** | **30/50** | **46/50** | **50/50** |

The small AI is Qwen2.5 3B on a CPU. The live site uses gpt-oss-120b on Groq, a much bigger one.

- **What went wrong first:** the model said "I will call you on Thursday" without booking anything.
- **What fixed it:** the app now gives it the customer's facts up front, and code catches any claim of a booking that doesn't exist.
- **50 of 50 does not mean perfect.** I improved the agent on these same kinds of chat, each is one short message, and only
  5 wordings per kind are used. Long or unusual chats may still fail. Staff approval stays for that reason.
- **Bugs that only real use showed:** after an approval the small model asked to book again, so the customer never got a
  reply (my check looked only at the database, so 2 such chats had counted as passes; I fixed both and ran them again).
  Groq refused every booking because of how the time was described to it. Both now have tests.

Repeat the live test with `python -m eval.live` (needs `APP_URL` and `STAFF_KEY`); replies are in `eval/results_live.json`.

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

To let visitors stamp on the customer page too, set `$env:DEMO_APPROVE="1"`.

### Letting visitors play the staff

`DEMO_APPROVE=1` is for the public demo only; it is off unless you set it. A visitor can then decide in their own chat, and only there:
the request needs that chat's secret id. A second answer gets a 409, and the limit per visitor counts. Each demo chat keeps
its own booked call, because many visitors play the same ten customers. In a real bank, leave it off: then only `/staff` can decide.

| Address | What it does |
|---|---|
| `GET /api/settings` | Official step texts, call hours, and whether visitors may stamp |
| `POST /api/chats/{id}/decision` | `{"approve": true}` for your own chat. 403 unless `DEMO_APPROVE=1` |
| `GET /api/chats/{id}` | Also lists `steps`: what the agent did since the last message |

## Known limits

- This is a demo login: anyone can pick any invented customer. A real service needs proper sign-in.
- One server process with SQLite files. If the host deletes its disk on restart, chats are lost.
- The staff page has one shared password and no record of who approved what.

Built with the help of Claude Code.
