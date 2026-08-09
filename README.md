# PharmaSafe NLP

A pipeline that extracts drug–adverse event signals from unstructured, patient-written drug reviews,
scores each pair with a machine-learned classifier, and cross-validates it against the FDA's real-world
adverse event database (FAERS via openFDA). Built to demonstrate applied NLP + ML: named entity
recognition over free text, a trained classifier evaluated on held-out data (not just training accuracy),
and live cross-referencing against an external regulatory dataset.

> **Research prototype, not a clinical or regulatory tool.** Patient-written reviews are not clinical-grade
> data, the classifier is trained with weak supervision (star rating as a proxy label, not ground-truth
> adverse-event annotations), and every signal here is meant for human review — never a diagnostic or
> safety claim.

## What it does

```
drugsComTrain_raw.tsv (215k patient reviews)
        │
        ▼
 1. Ingest            clean HTML entities/whitespace, sample N reviews      → data/clean_reviews.parquet
 2. Drug NER          dictionary lookup over drugName vocabulary            → data/drug_mentions.parquet
 3. Event NER         curated adverse-event lexicon                        → data/event_mentions.parquet
 4. Relation Linking  pair drug + event mentions within a sentence/window   → data/candidate_pairs.parquet
 5. ML Confidence     TF-IDF + Logistic Regression, weak labels from rating → data/scored_pairs.parquet
 6. FAERS Validation  query openFDA, cache responses, flag known vs. novel  → data/validated_signals.parquet
        │
        ▼
 public/data/{stats,signals}.json  →  dashboards (Next.js /dashboard and Streamlit)
```

Each stage is an independently runnable Python module in `src/`, orchestrated end-to-end by
[`src/pipeline.py`](src/pipeline.py).

## Why this is real NLP + ML, not a template

- **NER is dictionary/regex-based on purpose** (word-boundary matching, longest-name-first), not an LLM
  call — explainable and auditable, per the project's design goal of keeping every extraction traceable
  back to source text.
- **The classifier (Stage 5) is a genuinely trained model**: TF-IDF features + `LogisticRegression`,
  fit on weak labels derived from each review's star rating (rating ≤ 4 → likely genuine adverse mention,
  rating ≥ 7 → likely coincidental co-mention). It reports **held-out evaluation metrics** (accuracy,
  ROC-AUC, F1 on a stratified 20% split the model never trained on) in `data/classifier_metrics.json` and
  on both dashboards — not just a fit-time score. If a sample run doesn't have enough labeled diversity to
  train, the pipeline falls back to a transparent rating/distance heuristic and says so explicitly, rather
  than silently faking a score.
- **Stage 6 hits a real external API** (openFDA/FAERS), with local JSON response caching (so re-runs don't
  re-query) and rate-limit handling (40 req/min budget, 429 retry with backoff).
- **Traceability**: every signal in the dashboard has a drill-down to the actual source review sentence(s)
  it was extracted from — the point of this being a signal-triage tool for a pharma-safety context.

## Running it

```bash
# from a Python 3.11+ venv with requirements.txt installed
python src/pipeline.py --sample-size 500          # quick smoke run
python -m pytest tests/ -v                        # unit tests: NER + relation linker
python src/pipeline.py --sample-size 10000         # larger run for a real demo (openFDA calls are cached)
```

View results either as the Next.js dashboard at `/dashboard` (`pnpm dev`, see below) or standalone with
Streamlit:

```bash
streamlit run dashboard/app.py
```

Both dashboards read the same precomputed `public/data/stats.json` / `signals.json` — no live pipeline
execution or FAERS querying happens on page load.

## Known limitations

- Patient-written drug reviews are self-reported, non-clinical text — not verified medical records.
- The classifier's labels are weak supervision (star rating), not ground-truth adverse-event annotations;
  its held-out metrics should be read as "does it separate the two rating-derived classes," not as
  clinical sensitivity/specificity.
- "Novel" means "not found in this FAERS query" — absence of a FAERS match does not mean an effect is
  medically unconfirmed, and a match does not mean causality is established.
- The adverse-event lexicon is a curated seed list; recall is bounded by lexicon coverage, not a learned
  entity recognizer.

## Repository layout (PharmaSafe-specific)

```
src/            ingest.py, drug_ner.py, event_ner.py, relation_linker.py, classifier.py,
                faers_validator.py, pipeline.py (orchestrator)
lexicons/       drug_names.txt (derived from dataset), adverse_event_terms.txt (curated seed list)
data/           parquet artifacts per stage + faers_cache/ (openFDA response cache), gitignored
dashboard/      app.py — standalone Streamlit dashboard
app/dashboard/  page.tsx — Next.js dashboard, reads public/data/*.json
tests/          pytest unit tests for drug NER, event NER, relation linker
```

---

# eve Chat Template

The rest of this README documents the underlying Next.js/eve application shell that hosts the
`/dashboard` route above — chat scaffolding, auth modes, and deployment. It is infrastructure, not part
of the PharmaSafe NLP pipeline itself.

A Next.js chat template for [eve](https://eve.dev) that starts with password access and browser-persisted chats, then upgrades to Sign in with Vercel, Neon, and Upstash when you need a production multi-user application.

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?project-name=eve-chat-template&repository-name=eve-chat-template&repository-url=https%3A%2F%2Fgithub.com%2Fvercel-labs%2Feve-chat-template%2Ftree%2Fmain&env=EVE_CHAT_PASSWORD&envDescription=Choose+a+strong+password+to+protect+your+agent+%2816%2B+characters+recommended%29.&envLink=https%3A%2F%2Fgithub.com%2Fvercel-labs%2Feve-chat-template%2Fblob%2Fmain%2Fdocs%2Fsetup-and-deploy.md)

## Quick Start

Deploy the starter without provisioning a database or other Marketplace products:

1. Click **Deploy with Vercel**.
2. Enter a strong `EVE_CHAT_PASSWORD` (16+ characters recommended).
3. Open the deployed app and enter that password.

Chats and eve session cursors are stored in that browser. They are not shared across browsers or users.
Starter mode is intended for one trusted operator: anyone with the password
shares the same agent identity.

## Deployment Modes

| Mode | Selected when | Authentication | Chat persistence |
| --- | --- | --- | --- |
| Starter | `EVE_CHAT_PASSWORD` is configured | Shared password and secure session cookie | Browser localStorage |
| Production | Neon, Upstash, and all Sign in with Vercel variables are configured | Sign in with Vercel | Neon |
| Local development | Neither mode is configured and `next dev` is running locally | Local development identity | Browser localStorage |

Production mode takes precedence when its complete environment is present. The app fails closed in a production deployment when neither mode is configured. See [Setup and Deployment](docs/setup-and-deploy.md) for the upgrade path.

## Getting Started

For the starter and production setup flows, see [Setup and Deployment](docs/setup-and-deploy.md). For the runtime architecture, streaming model, persistence flow, and extension points, see [How the Chatbot Works](docs/how-the-chatbot-works.md).

Install dependencies with pnpm:

```bash
pnpm install
```

Run locally without additional services:

```bash
pnpm dev
```

To require the same password locally, put this in `.env.local`:

```bash
EVE_CHAT_PASSWORD=<at-least-16-characters>
```

To upgrade the linked project to production mode, run the setup script. It provisions Neon and Upstash, registers Sign in with Vercel, pulls environment variables, and runs migrations:

```bash
./scripts/setup.sh
# Or: ./scripts/setup.sh --scope <team-slug>
```

Production mode requires:

```bash
DATABASE_URL=
BETTER_AUTH_SECRET=
NEXT_PUBLIC_VERCEL_APP_CLIENT_ID=
VERCEL_APP_CLIENT_SECRET=
UPSTASH_REDIS_REST_URL=
UPSTASH_REDIS_REST_TOKEN=
KV_REST_API_URL=
KV_REST_API_TOKEN=
```

Other optional environment variables:

```bash
# Override the app origin for custom production domains.
BETTER_AUTH_URL=

# Enable the hosted Slack channel.
SLACK_CONNECTOR=
```

Create the optional Slack channel integration:

```bash
vercel connect create slack --name eve-chat-template --triggers
vercel connect attach <slack-connector-uid> --triggers --trigger-path /eve/v1/slack --yes
```

The deploy button does not require Slack. For manual setup, put the returned connector UID in `SLACK_CONNECTOR`. Local development falls back to `slack/eve-chat-template`, so a connector created with the name above works without editing `agent/`.

If the connector is not attached to the linked project, run:

```bash
vercel connect attach <connector-uid> --yes
vercel env pull .env.local
```

Production mode only: create the database tables:

```bash
pnpm db:migrate
```

For production, run migrations with Vercel production env vars:

```bash
vercel env run -e production -- pnpm db:migrate
```

Start the development server:

```bash
pnpm dev
```

## What Is Included

- Text chat with an eve agent through same-origin `/eve/v1/*` routes
- Password access with browser-backed chat history by default
- Optional Better Auth sign-in with Vercel
- Optional Neon-backed cross-device chat history
- Optional Upstash Redis rate limiting in production mode
- Drizzle schema and migrations for production mode under `lib/db`
- Saved eve session cursors and event snapshots in either storage mode
- Sidebar history with delete and new-chat actions
- Vercel Connect-backed Slack channel route at `/eve/v1/slack`
- First-message chat titles derived locally from the user's prompt
- Streamdown markdown rendering for assistant text and reasoning
- shadcn/Tailwind components for messages, tools, HITL prompts, and composer

This template intentionally does not include file uploads, Vercel Blob, guest mode, NextAuth/Auth.js, or AI Elements.

## Agent Code

Edit the agent in `agent/agent.ts`. Its behavior is defined in `agent/instructions.md`, and tools live in `agent/tools/`.

The browser talks to eve with `useEveAgent()` from `eve/react`; the app stores eve stream events and session state so `/chat/[id]` can resume the same durable conversation after refresh.
