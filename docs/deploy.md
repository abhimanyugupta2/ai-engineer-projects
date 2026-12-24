# Put the projects online

Every project is a Docker package, so any host that runs Docker works. These steps use Google Cloud Run because it lets
you choose the memory and stops an app when nobody is using it, so small demos normally stay inside the free monthly
allowance. It needs a Google account with a bank card. Check today's limits at https://cloud.google.com/run/pricing.

GitHub builds and starts every package automatically. **The live demos run on Render's free plan, the next part.** The
Cloud Run steps have not been tried yet.

## No bank card? Use Render's free plan

It gives each app 512 MB of memory and a tenth of a processor, and stops it after 15 quiet minutes, so the first visit
after that takes about a minute. I measured the apps with a processor slowed to that level:

| Project | Memory | Wait per use | Fits? |
|---|---|---|---|
| 3 Smart answer cache | 289 MB | 0.2 s | Yes |
| 4 Test builder | 328 MB | under 0.1 s | Yes |
| 1 Handbook search with `CANDIDATES=10` | 397 MB | 5 s | Yes, but slow |
| 5 Bank message topics, shrunk | 293 MB | 0.4 s | Yes (1.6 GB before shrinking) |
| 6 Safe database chat | 78 MB | | Yes |

1. Sign up at https://render.com with your GitHub account.
2. **New > Web Service**, then choose the `ai-engineer-projects` repository.
3. Set **Root Directory** to the project's folder, such as `03-answer-cache`. Language: **Docker**. Instance type: **Free**.
4. Under **Environment Variables** add `TRUST_PROXY` = `3` (a visit to Render passes through 3 machines; without this, all
   visitors share one limit). For project 1, also add `CANDIDATES` = `10`.
5. **Deploy**, wait for "Live", and open the address at the top of the page.

**The AI key, for projects 1, 2, 3 and 6.** Make a free key at https://console.groq.com. In Render, make an
**environment group** with `LLM_API_KEY` (your key), `LLM_BASE_URL` = `https://api.groq.com/openai/v1` and
`LLM_REASONING_EFFORT` = `low`, and link it to each app. The key is then in one place, and never in the code. Give each app
its own `LLM_MODEL`: `openai/gpt-oss-20b` or, for projects 2 and 6, the bigger `openai/gpt-oss-120b`. The free limits are
per model, so when one is used up, the app says so and works again later. Project 2 also needs a `STAFF_KEY`, a long
password you choose for its staff page. Project 1 finds more with `REWORD` = `1`,
and project 3 recognises more rewordings with `CHECK_MODEL` set to a model name. For Qwen models on Groq, use the thinking level
`none`. `LLM_BACKUP_MODEL` and `LLM_BACKUP_EFFORT` (projects 1, 2 and 3) name a second model for when the first has reached its limit.

**The database, for project 6.** Make a free one with **New > Postgres**, version 16, in the same region, and remove every
address from its list of allowed ones. Give the app `ADMIN_DATABASE_URL` (the database's *internal* address) and
`READER_PASSWORD` (a new long password). At start it creates the demo data and a read-only account, then forgets both.
Render deletes a free database after 30 days: mine ends on 23 January 2027. Then make a new one, put its address in, and
deploy again; the app fills it.

The rest of this page is for Google Cloud.

## Once

1. Create a project at https://console.cloud.google.com and turn on billing.
2. Set a budget alert: Billing > Budgets & alerts. It warns you but does not stop spending. `--max-instances 1` below
   is what limits usage.
3. Open Cloud Shell (the `>_` button at the top) and get the code:

```bash
git clone https://github.com/abhimanyugupta2/ai-engineer-projects && cd ai-engineer-projects
```

4. Turn on the services Cloud Run needs:

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

5. Let Google's builder build your code, then wait about two minutes for it to take effect:

```bash
gcloud projects add-iam-policy-binding "$(gcloud config get project)" --role roles/run.builder --condition None \
  --member "serviceAccount:$(gcloud projects describe "$(gcloud config get project)" --format 'value(projectNumber)')-compute@developer.gserviceaccount.com"
```

Once an app is up, open its `/health` page: if `proxies` is not 1, use that number for `TRUST_PROXY`.

Building and storing the packages is billed separately from Cloud Run, with its own small free allowances.

## Projects 1, 3, 4 and 5: no AI key needed

Start with project 1. It shows matching passages without a key, and written answers once you add one.

```bash
gcloud run deploy handbook-search --source 01-rag-docs-search --region asia-south1 --memory 1Gi --cpu 2 \
  --max-instances 1 --allow-unauthenticated --set-env-vars TRUST_PROXY=1
```

```bash
gcloud run deploy answer-cache --source 03-answer-cache --region asia-south1 --memory 1Gi \
  --max-instances 1 --allow-unauthenticated --set-env-vars TRUST_PROXY=1
```

```bash
gcloud run deploy test-builder --source 04-test-builder --region asia-south1 --memory 1Gi \
  --max-instances 1 --allow-unauthenticated
```

```bash
gcloud run deploy bank-topics --source 05-lora-banking --region asia-south1 --memory 2Gi --cpu 2 \
  --max-instances 1 --allow-unauthenticated --set-env-vars TRUST_PROXY=1
```

Each command prints the app's web address at the end.

## Keys and passwords

Keep them in Secret Manager, never in the code or in a command. This asks for the value without showing it:

```bash
save() { read -rsp "Value for $1: " V && printf %s "$V" | gcloud secrets create "$1" --data-file=- ; unset V; }
```

```bash
save llm-key
```

```bash
save staff-key
```

Let your apps read secrets:

```bash
gcloud projects add-iam-policy-binding "$(gcloud config get project)" --role roles/secretmanager.secretAccessor --condition None \
  --member "serviceAccount:$(gcloud projects describe "$(gcloud config get project)" --format 'value(projectNumber)')-compute@developer.gserviceaccount.com"
```

## Project 2: needs an AI key

The key can come from any service with an OpenAI-compatible address and a model that supports tools. **Every visitor
spends from your key**, so set a spending limit with that service first.

```bash
gcloud run deploy loan-agent --source 02-loan-agent --region asia-south1 --memory 1Gi --max-instances 1 \
  --allow-unauthenticated --set-secrets LLM_API_KEY=llm-key:latest,STAFF_KEY=staff-key:latest \
  --set-env-vars TRUST_PROXY=1,LLM_BASE_URL=https://YOUR-PROVIDER/v1,LLM_MODEL=YOUR-MODEL
```

Cloud Run's disk is temporary, so chats are forgotten when the app stops. That is fine for a demo.

## Project 6: needs a Postgres database, and an AI key for questions

1. Create an empty Postgres 16 database with any provider and copy its owner address.
2. In Cloud Shell, run `save admin-url` with that address, and `save reader-password` with a new long password. The app
   prepares the database at start, then runs with a read-only account only.

```bash
gcloud run deploy safe-db-chat --source 06-safe-db-chat --region asia-south1 --memory 512Mi --max-instances 1 \
  --allow-unauthenticated --set-secrets ADMIN_DATABASE_URL=admin-url:latest,READER_PASSWORD=reader-password:latest,LLM_API_KEY=llm-key:latest \
  --set-env-vars TRUST_PROXY=1,LLM_BASE_URL=https://YOUR-PROVIDER/v1,LLM_MODEL=YOUR-MODEL
```

## After each one

Open the address on your phone, try a normal and a silly input, and check **Logs** in the Cloud Run console. To take an
app offline: `gcloud run services delete NAME --region asia-south1`.
