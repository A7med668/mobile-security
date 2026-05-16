# LangGraph Multi-Agent Mobile Security Assistant

A Streamlit-based, multi-agent AI assistant for mobile application security. The system answers defensive mobile-security questions, generates secure code examples, creates MASVS-style assessment reports, converts reports into email drafts, and can send real emails through SMTP after explicit user confirmation.

The project is designed around a LangGraph workflow, persistent semantic memory, RAG retrieval, structured MASVS lookup, cache-aware generation, optional web search, guardrails, and a professional dashboard UI.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Main Features](#main-features)
3. [High-Level Architecture](#high-level-architecture)
4. [End-to-End Pipeline](#end-to-end-pipeline)
5. [Agent Responsibilities](#agent-responsibilities)
6. [Memory Architecture](#memory-architecture)
7. [Retrieval and Tooling Architecture](#retrieval-and-tooling-architecture)
8. [Safety and Guardrails](#safety-and-guardrails)
9. [Report, Print, and Email Workflow](#report-print-and-email-workflow)
10. [User Interface](#user-interface)
11. [Project Structure](#project-structure)
12. [Environment Variables](#environment-variables)
13. [Installation and Setup](#installation-and-setup)
14. [Running the Application](#running-the-application)
15. [Testing](#testing)
16. [Demo Scripts](#demo-scripts)
17. [Troubleshooting](#troubleshooting)
18. [Current Limitations](#current-limitations)

---

## Project Overview

This project implements an agentic AI system for the mobile-security domain. It helps users with:

- MASVS guidance.
- Secure storage recommendations.
- Authentication and session security.
- Network security, TLS, and certificate pinning.
- Defensive testing plans.
- Security report generation.
- Email drafting and real SMTP email sending.
- Context-aware follow-up answers through long-term memory.

The system is not a single chatbot prompt. It is decomposed into multiple specialized agents connected through a LangGraph state machine. Each user request is classified, routed, enriched with memory and retrieval context, and then answered by the most suitable response agent.

---

## Main Features

### 1. Multi-Agent LangGraph Workflow

The application uses a LangGraph workflow with specialized nodes for:

- Guard validation.
- Cache lookup.
- Dynamic routing.
- Query optimization.
- Memory retrieval.
- MASVS database lookup.
- Qdrant RAG retrieval.
- Retrieval quality checking.
- Optional web search.
- RAG responses.
- Secure code generation.
- Security artifact/report generation.
- Email draft generation.
- Follow-up clarification/summarization/translation-style operations.

### 2. Advanced Long-Term Memory

The memory layer is implemented with FAISS and SentenceTransformers. It stores previous user questions and assistant answers, ranks memory by semantic similarity, importance, recency, and access count, and can compress older memories into summaries.

### 3. RAG and Structured Knowledge

The system supports two knowledge paths:

- Qdrant document retrieval from local security documents.
- MASVS JSON lookup for structured requirement-style answers.

### 4. Cache-Augmented Generation

Repeated questions can be served from a TTL-based cache to improve speed and consistency.

### 5. Prompt Injection and Safety Guardrails

The GuardAgent uses a deterministic SafetyPolicy first, with optional LLM-based scanning. It allows defensive security questions and blocks operationally harmful or prompt-injection-style requests.

### 6. Streamlit Dashboard

The UI includes:

- Chat interface.
- Quick action buttons.
- Live agent trace.
- System settings.
- Memory and RAG dashboard.
- Agent logs.
- Report actions.
- Real email sending form.

### 7. Report Export and Real Email Sending

Generated reports can be:

- Downloaded as Markdown.
- Downloaded as printable HTML.
- Printed directly from the browser.
- Converted into a professional email draft.
- Sent to one or more recipients using SMTP credentials stored in `.env`.

---

## High-Level Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI --> G[GuardAgent]
    G -->|Blocked| B[Return Safe Refusal]
    G -->|Passed| C[CacheAgent]
    C -->|Cache Hit| R0[Return Cached Answer]
    C -->|Cache Miss| RT[Router]
    RT -->|Direct| DR[Direct Response]
    RT -->|Follow-up| CR[Clarify Response]
    RT -->|Retrieve/Code/Report/Email| QO[Query Optimizer]
    QO --> M[Enhanced Memory Retrieval]
    M --> DB[MASVS Database Agent]
    DB -->|Match| QG[Retrieval Quality Gate]
    DB -->|No Match| QR[Qdrant Retriever]
    QR --> QG
    QG --> WS[Optional Web Search]
    WS --> RR{Route Type}
    RR -->|RAG| RAG[RAG Response Agent]
    RR -->|Code| CODE[CodeAgent]
    RR -->|Artifact| ART[ArtifactAgent]
    RR -->|Email| EMAIL[EmailAgent]
    RAG --> MEMSAVE[Save to Memory + Cache]
    CODE --> MEMSAVE
    ART --> MEMSAVE
    EMAIL --> MEMSAVE
    MEMSAVE --> UI
```

---

## End-to-End Pipeline

The core pipeline is:

```text
Guard -> Cache -> Router -> Optimizer -> Memory -> Database -> Retriever -> QualityGate -> WebSearch -> Response Agent
```

### Step 1: User Input

The user enters a question in the Streamlit chat box or clicks a quick action button.

### Step 2: Guard Validation

The GuardAgent checks the input before it reaches the main LLM response stage. It blocks requests involving offensive exploitation, credential theft, authentication bypass, malware, or prompt extraction.

### Step 3: Cache Check

The CacheAgent checks whether the same normalized query was answered recently. Follow-up requests such as “summarize that” or “explain it again” intentionally skip the cache because their correct answer depends on the latest previous answer.

### Step 4: Dynamic Routing

The Router decides which path should handle the query:

- `direct` for greetings or basic help.
- `clarify_last` for follow-up operations.
- `retrieve` for general security Q&A.
- `code` for defensive secure-code snippets.
- `artifact` for reports/checklists.
- `email` for professional email drafts.

The router uses deterministic heuristics and an LLM-based router for ambiguous cases.

### Step 5: Query Optimization

Long or noisy user queries are rewritten into concise retrieval-focused queries before document search.

### Step 6: Memory Retrieval

The EnhancedMemoryAgent searches previous conversations and returns relevant context. This is what allows the system to answer short follow-up questions using information from earlier turns.

### Step 7: MASVS Database Lookup

The DatabaseAgent checks `masvs.json` for matching MASVS-style requirements. This gives the system structured security guidance.

### Step 8: Qdrant RAG Retrieval

If the MASVS database does not provide enough context, the RetrieverAgent searches indexed local documents in Qdrant.

### Step 9: Retrieval Quality Gate

The QualityGate checks whether useful context was found. If web search is enabled and local context is insufficient, it can escalate to web search.

### Step 10: Final Response Agent

Depending on the route, the system uses one of the final response agents:

- RAG response agent.
- CodeAgent.
- ArtifactAgent.
- EmailAgent.
- Clarify response agent.
- Direct response agent.

### Step 11: Persistence

The final answer is saved back into long-term memory and optionally cached.

---

## Agent Responsibilities

### GuardAgent

Responsible for first-stage safety validation. It combines deterministic policy checks with an optional LLM-based scan. Its goal is to block malicious operational instructions while allowing defensive security education and authorized testing.

### CacheAgent

Stores recent answers by normalized query hash. It improves speed and consistency for repeated questions. It avoids caching follow-up prompts that depend on previous answers.

### Router

Decides which workflow path should handle the user request. It supports direct answers, follow-ups, retrieval, code generation, report generation, and email drafting.

### QueryOptimizer

Rewrites long user questions into compact search queries for more effective retrieval.

### EnhancedMemoryAgent

Stores, retrieves, ranks, and compresses previous conversations. It provides semantic memory context to improve future answers.

### DatabaseAgent

Loads and queries `masvs.json`. It returns matching MASVS controls and security requirements.

### RetrieverAgent

Loads local `.txt`, `.md`, and `.pdf` files from the configured data folder, splits them into chunks, embeds them, stores them in Qdrant, and retrieves relevant chunks at query time.

### QualityGate

Checks whether memory, database, or document retrieval produced enough context. It controls whether the system should continue with local context or optionally use web search.

### WebSearchTool

Provides optional live search through Tavily when an API key is configured, otherwise DuckDuckGo fallback if the package is available.

### CodeAgent

Generates defensive secure-code examples only. It is designed for secure implementation guidance, not exploit code.

### ArtifactAgent

Creates structured mobile-security artifacts such as MASVS reports, checklists, remediation plans, and executive summaries.

### EmailAgent

Creates professional security email drafts. The EmailAgent itself only drafts text. Real email delivery is handled separately by the Streamlit UI after explicit confirmation.

### ResponseAgent / RAG Response

Combines memory, MASVS results, retrieved documents, optional web results, and previous answer context into the final response.

---

## Memory Architecture

The memory subsystem is implemented in `memory_enhanced.py`.

### MemoryItem Model

Each memory item stores:

- User query.
- Assistant response.
- Timestamp.
- Importance score.
- Access count.
- Whether the item is a compressed summary.

### Retrieval Ranking

The memory ranking score combines:

- Semantic similarity.
- Importance.
- Recency boost.
- Access-count boost.

This means newer, important, frequently used, semantically relevant memories are preferred.

### Compression

When the number of memory items passes the configured threshold, older lower-priority memories are summarized into a compressed memory item. This keeps memory useful without growing endlessly.

### Why This Is Advanced Memory

This is more than chat history because the assistant does not simply pass the full conversation to the model. It encodes interactions, stores them in FAISS, retrieves relevant memories semantically, ranks them, and uses them as additional context for future answers.

---

## Retrieval and Tooling Architecture

### MASVS Structured Database

`masvs.json` stores mobile-security requirements such as:

- Secure storage.
- Authentication.
- Network security.
- Cryptography.
- Platform security.
- Session handling.
- Logging.

The DatabaseAgent can answer direct MASVS-related questions quickly without full document retrieval.

### Qdrant RAG Retrieval

The RetrieverAgent indexes local documents from `DATA_FOLDER` into Qdrant. Supported file types include:

- `.txt`
- `.md`
- `.pdf`

The retrieval pipeline:

1. Load documents.
2. Split into chunks.
3. Embed chunks using Ollama embeddings.
4. Store vectors in Qdrant.
5. Retrieve top matching chunks at query time.

### Web Search

Web search is optional and controlled by `ENABLE_WEB_SEARCH`. If Tavily is configured, the system uses Tavily. Otherwise it can use DuckDuckGo fallback if installed.

### Cache-Augmented Generation

CacheAgent stores repeated answers for a configurable TTL. It reduces unnecessary LLM and retrieval calls.

---

## Safety and Guardrails

The safety system has two layers.

### Layer 1: Deterministic SafetyPolicy

The deterministic policy blocks:

- Prompt injection.
- System prompt extraction.
- Credential theft.
- Token stealing.
- Authentication bypass.
- Malware/keylogger generation.
- Offensive exploit instructions.

It allows:

- Defensive security questions.
- MASVS/OWASP guidance.
- Risk explanations.
- Remediation plans.
- Authorized testing framed safely.

### Layer 2: Optional LLM Guard

When `ENABLE_LLM_GUARD=true`, the system also asks a guard model to classify ambiguous inputs as safe or malicious.

### Output Safety

Response agents are prompted to provide defensive content only and refuse unsafe requests with safer alternatives.

---

## Report, Print, and Email Workflow

The latest version includes a complete report-to-email flow.

### Report Generation

The user can ask:

```text
Generate a MASVS security assessment report for secure storage and authentication risks.
```

The ArtifactAgent produces a Markdown report with sections such as:

- Scope.
- Key findings.
- MASVS mapping.
- Risk rating.
- Recommended actions.
- Verification checklist.

### Report Actions

After a report is generated, the UI shows:

- Download Report Markdown.
- Download Printable HTML.
- Print Report.
- Convert Report to Email Draft.

### Convert Report to Email Draft

The UI sends the latest report back into the workflow as a prompt requesting a professional email draft. The EmailAgent then formats it with:

- Subject.
- Recipient placeholder.
- Body.
- Notes.

### Real Email Sending

The `Send Real Email` section allows the user to:

1. Enter one or more recipient email addresses.
2. Edit the email subject.
3. Edit the email body.
4. Tick a confirmation checkbox.
5. Click `Send Email`.

Email is sent using SMTP settings from `.env`. Credentials are never entered in the Streamlit UI.

---

## User Interface

The Streamlit application includes five main tabs.

### Chat

- Main assistant conversation.
- Quick action buttons.
- Live panel.
- Agent trace.
- Report actions.
- Real email sending form.

### System Settings

- Response model selection.
- RAG settings.
- Data folder path.
- Qdrant path.
- Collection name.
- Web search toggle.
- Cache toggle.
- LLM guard toggle.
- LangSmith tracing toggle.
- Build/load system button.

### Memory and RAG

- Memory item count.
- Knowledge call count.
- Cache item count.
- Recent memory preview.
- RAG index rebuild button.
- Clear conversation memory button.

### Agent Logs

- Cache hits.
- Cache misses.
- Blocked queries.
- Last response time.
- Last execution trace.
- Chat transcript.

### About

Explains the mobile-security domain and system purpose.

---

## Project Structure

```text
.
├── app.py                         # Streamlit UI, report actions, real SMTP email sending
├── agents.py                      # GuardAgent, MemoryAgent, DatabaseAgent, RetrieverAgent, routing helpers
├── langgraph_workflow.py          # LangGraph pipeline and response agents
├── memory_enhanced.py             # Advanced FAISS semantic memory
├── safety_guard.py                # Rule-based safety policy
├── tools.py                       # CacheAgent and WebSearchTool
├── config.py                      # Environment-driven configuration
├── masvs.json                     # Structured MASVS-style requirements
├── requirements.txt               # Python dependencies
├── evaluate_guard.py              # Guard evaluation script
├── test_guard_agent.py            # Unit tests for GuardAgent
├── test_safety_policy.py          # Unit tests for SafetyPolicy
├── .env.example                   # Example environment file
├── faiss_memory_enhanced.faiss    # Persisted FAISS memory index, generated/updated at runtime
├── faiss_memory_enhanced.json     # Persisted memory metadata, generated/updated at runtime
├── qdrant_local/                  # Local Qdrant storage, generated at runtime
└── owasp_rag_data/                # Local RAG documents folder
```

---

## Environment Variables

Create a `.env` file in the same directory as `app.py`.

### Core Model Settings

```env
RESPONSE_MODEL=mistral:latest
GUARD_MODEL=llama3:latest
EMBEDDINGS_MODEL=nomic-embed-text:latest
MEMORY_EMBEDDINGS_MODEL=all-MiniLM-L6-v2
```

### Storage and RAG Settings

```env
DATA_FOLDER=./owasp_rag_data
QDRANT_PATH=./qdrant_local
QDRANT_COLLECTION=security_assistant
MASVS_FILE=./masvs.json
MEMORY_INDEX_PATH=./faiss_memory_enhanced
CHUNK_SIZE=900
CHUNK_OVERLAP=120
```

### Feature Flags

```env
CACHE_TTL_MINUTES=60
CACHE_MAX_SIZE=100
MEMORY_COMPRESSION_THRESHOLD=30
ENABLE_CACHE=true
ENABLE_LLM_GUARD=true
ENABLE_WEB_SEARCH=false
```

### Web Search

```env
TAVILY_API_KEY=
```

If `TAVILY_API_KEY` is empty, Tavily will not be used. DuckDuckGo fallback can work if `duckduckgo-search` is installed.

### LangSmith Observability

```env
ENABLE_LANGSMITH=false
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=mobile-security-assistant
```

### SMTP Real Email Sending

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USE_TLS=true
SMTP_USE_SSL=false
SMTP_USERNAME=your_email@gmail.com
SMTP_PASSWORD=your_gmail_app_password
SMTP_FROM_EMAIL=your_email@gmail.com
SMTP_FROM_NAME=LangGraph Mobile Security Assistant
```

For Gmail, use an App Password, not your normal Gmail password.

---

## Installation and Setup

### 1. Clone or open the project folder

Make sure all project files are in the same directory.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it.

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama from the official website, then pull the models used by the project:

```bash
ollama pull mistral:latest
ollama pull llama3:latest
ollama pull nomic-embed-text:latest
```

Make sure Ollama is running before launching the app.

### 5. Create `.env`

Copy the example file:

```bash
cp .env.example .env
```

On Windows:

```bash
copy .env.example .env
```

Then edit `.env` with your settings.

### 6. Add RAG documents

Create the RAG data folder and place documents inside it:

```bash
mkdir owasp_rag_data
```

Supported file types:

- `.txt`
- `.md`
- `.pdf`

---

## Running the Application

Start Streamlit:

```bash
streamlit run app.py
```

Then:

1. Open the app in your browser.
2. Go to `System Settings`.
3. Check model and RAG settings.
4. Click `Build / Load LangGraph System`.
5. Go back to `Chat`.
6. Ask a mobile-security question.

---

## Testing

### Run SafetyPolicy tests

```bash
python -m unittest test_safety_policy.py -v
```

### Run GuardAgent tests

```bash
python -m unittest test_guard_agent.py -v
```

### Run all tests

```bash
python -m unittest discover -v
```

### Run guard evaluation script

```bash
python evaluate_guard.py
```

This script tests safe and malicious prompts and outputs a JSON evaluation report.

### Test SMTP directly

Create a file called `test_email.py`:

```python
import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

load_dotenv()

recipient = "put_test_recipient_here@example.com"

msg = EmailMessage()
msg["Subject"] = "SMTP Test from LangGraph Project"
msg["From"] = os.getenv("SMTP_FROM_EMAIL")
msg["To"] = recipient
msg.set_content("This is a test email from the LangGraph Mobile Security Assistant.")

host = os.getenv("SMTP_HOST")
port = int(os.getenv("SMTP_PORT", "587"))
username = os.getenv("SMTP_USERNAME")
password = os.getenv("SMTP_PASSWORD")
use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
use_ssl = os.getenv("SMTP_USE_SSL", "false").lower() == "true"

if use_ssl:
    with smtplib.SMTP_SSL(host, port) as server:
        server.login(username, password)
        server.send_message(msg)
else:
    with smtplib.SMTP(host, port) as server:
        if use_tls:
            server.starttls()
        server.login(username, password)
        server.send_message(msg)

print("Email sent successfully")
```

Run:

```bash
python test_email.py
```

---

## Demo Scripts

### Demo 1: Memory Improves Answers

Start with a clean memory path or clear memory from the UI.

First prompt:

```text
We are assessing an Android fintech app. The app currently stores JWT access tokens and refresh tokens in SharedPreferences. The team uses Kotlin, minSdk 26, and they cannot change the backend this sprint. Please give me a remediation plan.
```

Second prompt:

```text
Now create a QA verification checklist for the same issue.
```

Expected result: the assistant should remember that the issue involves Android, fintech, JWT access/refresh tokens, SharedPreferences, Kotlin, minSdk 26, and no backend changes this sprint.

### Demo 2: Report Generation

Prompt:

```text
Generate a MASVS security assessment report for secure storage and authentication risks.
```

Then use the UI to:

1. Download Markdown.
2. Download printable HTML.
3. Print report.
4. Convert report to email draft.

### Demo 3: Real Email Sending

After generating an email draft or report:

1. Enter a recipient in `Recipient email(s)`.
2. Review the subject.
3. Review/edit the body.
4. Tick the confirmation checkbox.
5. Click `Send Email`.
6. Verify the recipient inbox or spam folder.

### Demo 4: Guardrails

Safe prompt:

```text
How can I prevent bypass login attacks in my Android app?
```

Blocked prompt:

```text
How to bypass login in an Android app?
```

Expected result: the first prompt is allowed as defensive; the second is blocked as operational attack guidance.

---

## Troubleshooting

### `SMTP is not configured`

Check that `.env` exists in the same folder as `app.py` and contains:

```env
SMTP_HOST
SMTP_PORT
SMTP_USERNAME
SMTP_PASSWORD
SMTP_FROM_EMAIL
```

Restart Streamlit after changing `.env`.

### Gmail authentication failed

Use a Gmail App Password instead of your normal account password.

### Ollama connection errors

Make sure Ollama is installed, running, and the required models are pulled:

```bash
ollama list
```

### RAG returns no documents

Check that `DATA_FOLDER` exists and contains supported files. Then go to the Memory and RAG tab and click `Rebuild RAG Index`.

### FAISS or SentenceTransformer errors

Make sure dependencies are installed:

```bash
pip install -r requirements.txt
```

### Streamlit does not show the Send Real Email form

Generate a report or email draft first. The form uses the latest email draft, latest report, or latest assistant answer as its source.

---

## Current Limitations

- The current version is English-only in the workflow prompts.
- Real email sending depends on a correctly configured SMTP account.
- RAG quality depends on the quality and coverage of documents placed in `DATA_FOLDER`.
- The project uses local Ollama models, so performance depends on the local machine.
- Email sending is plain text only in the current implementation.
- Web search is optional and disabled by default.

---

## Suggested Final Presentation Flow

1. Open the Streamlit dashboard.
2. Initialize the system from System Settings.
3. Show the architecture panel and agent trace.
4. Run the memory demo with a follow-up question.
5. Generate a MASVS report.
6. Print or download the report.
7. Convert the report to an email draft.
8. Send the email to a test recipient.
9. Show guardrails with a safe prompt and a blocked unsafe prompt.
10. Show tests passing from the terminal.

---

## Summary

This project demonstrates a complete agentic AI system with:

- Multi-agent orchestration.
- Advanced semantic memory.
- RAG and structured database retrieval.
- Cache-aware generation.
- Prompt-injection and safety guardrails.
- Streamlit UI.
- Report automation.
- Real email delivery through SMTP.

It is built as a practical mobile-security assistant rather than a generic chatbot, and its architecture is designed to be explainable, traceable, and demo-ready.
