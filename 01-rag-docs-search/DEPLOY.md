# Put it online with Google Cloud Run

Why Cloud Run: the app uses about 455 MB of memory, which is too close to the 512 MB limit of most free hosts.
Cloud Run lets you choose 1 GB, and stops the app when nobody is using it, so a small demo normally stays inside
the free monthly allowance. It does need a bank card on the account. Check today's limits at
https://cloud.google.com/run/pricing before you start.

1. Create a project at https://console.cloud.google.com and turn on billing.
2. **Set a budget alert first**: Billing > Budgets & alerts. An alert warns you; it does not stop spending.
   The `--max-instances 1` setting below is what limits usage.
3. Open Cloud Shell (the `>_` button at the top of the console) and run:

```bash
git clone https://github.com/abhimanyugupta2/ai-engineer-projects
cd ai-engineer-projects/01-rag-docs-search
gcloud run deploy handbook-search --source . --region asia-south1 --memory 1Gi --cpu 2 \
  --max-instances 1 --allow-unauthenticated --set-env-vars TRUST_PROXY=1
```

It prints a web address at the end. The first visit after a quiet period is slower while the app starts.

## Add written answers (optional)

You need a key from any service that offers the OpenAI-compatible format. Keep the key in Secret Manager:

```bash
printf 'Paste the key, then press Enter: ' && read -rs KEY && printf %s "$KEY" | gcloud secrets create llm-key --data-file=- ; unset KEY
```

Give the app permission to read it, then switch it on (replace the address and model with your provider's):

```bash
gcloud secrets add-iam-policy-binding llm-key --role roles/secretmanager.secretAccessor \
  --member "serviceAccount:$(gcloud projects describe "$(gcloud config get project)" --format 'value(projectNumber)')-compute@developer.gserviceaccount.com"
```

```bash
gcloud run services update handbook-search --region asia-south1 --set-secrets LLM_API_KEY=llm-key:latest \
  --update-env-vars LLM_BASE_URL=https://YOUR-PROVIDER/v1,LLM_MODEL=YOUR-MODEL,DAILY_LLM_LIMIT=200
```

To take it offline: `gcloud run services delete handbook-search --region asia-south1`.
