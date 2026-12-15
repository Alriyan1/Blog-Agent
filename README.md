# Draftly — AI Blog Studio

An end-to-end multi-agent technical blog generator powered by **LangGraph**, **FastAPI**, **OpenAI**, **Tavily**, and **React**.

Given a topic, format, target audience, tone, and reference date, Draftly routes whether live web research is needed, gathers and filters sources, plans a structured multi-section outline, drafts sections in parallel, generates technical diagrams where helpful, and renders the final Markdown article with embedded visuals in a studio UI.

---

## Workflow Architecture

```mermaid
flowchart TD
    START([START]) --> router[Router Node<br/>closed_book / hybrid / open_book]
    router -->|needs_research = true| research[Research Node<br/>Tavily Search + Deduplication]
    router -->|needs_research = false| orchestrator[Orchestrator Node<br/>5-9 Section Structured Plan]
    research --> orchestrator
    orchestrator -->|LangGraph Send| worker[Parallel Worker Nodes<br/>Draft Sections in Markdown]
    worker --> merge[Reducer: merge_content]
    merge --> decide[Reducer: decide_images<br/>Max 3 Diagram Placeholders]
    decide --> gen[Reducer: generate_and_place_images<br/>OpenAI Image API]
    gen --> END([END])
```

### How It Works

1. **Router (`router_node`)** — Classifies the topic into one of three modes using `gpt-4.1-mini`:
   - `closed_book`: Evergreen concepts; skips web search (`recency_days = 3650`).
   - `hybrid`: Evergreen topic needing up-to-date examples/tools (`recency_days = 45`).
   - `open_book`: Time-sensitive topics, news roundups, pricing, or latest developments (`recency_days = 7`).
2. **Research (`research_node`)** — When `needs_research` is `true` and `TAVILY_API_KEY` is configured, runs up to 10 scoped Tavily queries, extracts `EvidenceItem` records, deduplicates by URL, and filters by `published_at` cutoff in `open_book` mode.
3. **Orchestrator (`orchestrator_node`)** — Produces a structured `Plan` (`blog_title`, `audience`, `tone`, `blog_kind`, `constraints`, and 5–9 `Task` items with goals, bullets, and target word counts).
4. **Parallel Workers (`fanout` → `worker_node`)** — Uses LangGraph `Send` to generate each section concurrently in Markdown, enforcing bullet coverage, code snippets when flagged, and source citations (`[Source](URL)`) when grounded in evidence.
5. **Reducer & Image Pipeline (`reducer_subgraph`)**:
   - `merge_content`: Orders and combines sections into a unified Markdown document.
   - `decide_images`: Selects up to 3 places where technical diagrams/flows add clarity and inserts `[[IMAGE_1]]`–`[[IMAGE_3]]` placeholders.
   - `generate_and_place_images`: Generates PNG assets via OpenAI (`gpt-image-2.5-sunburst`), saves them under `backend/images/`, embeds `![alt](images/<filename>)` links, and writes `<slug>.md` in `backend/`.

---

## Tech Stack

- **Backend & Agent Orchestration:** Python, FastAPI, Uvicorn, LangGraph, LangChain (`langchain-openai`, `langchain-community`), Pydantic, python-dotenv
- **Models & Search:** OpenAI (`gpt-4.1-mini` for text/structured output, `gpt-image-2.5-sunburst` for image generation), Tavily Search
- **Frontend:** React 18, Vite 6, `react-markdown`, `remark-gfm`, `lucide-react`

---

## Project Structure

```text
Blog-Agent/
├── backend/
│   ├── api_server.py               # FastAPI server + LangGraph blog generation workflow
│   ├── requirements.txt            # Python dependencies
│   ├── images/                     # Generated diagram PNGs served at /images
│   ├── 1_basic.ipynb               # Step 1: Basic orchestrator-worker blog graph
│   ├── 2_improved_prompting.ipynb  # Step 2: Richer task schema & prompt engineering
│   ├── 3_research.ipynb            # Step 3: Router + Tavily research grounding
│   ├── 4_image.ipynb               # Step 4: Diagram planning & image generation subgraph
│   └── tevily_test.ipynb           # Tavily search scratchpad
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js              # Vite dev server (port 5173)
    ├── .env                        # Frontend API base URL (VITE_API_URL)
    └── src/
        ├── App.jsx                 # Draftly studio UI, markdown preview, outline & export
        ├── main.jsx                # React entrypoint
        └── style.css               # Studio styling
```

---

## Setup & Running Locally

### 1. Prerequisites

- **Python 3.12+**
- **Node.js 18+** and `npm`
- **API Keys:**
  - `OPENAI_API_KEY` (required for LLM planning/writing and image generation)
  - `TAVILY_API_KEY` (optional; required for live web research in `hybrid` and `open_book` modes)

### 2. Backend Setup

Create and activate a virtual environment (or use the existing `venv/`), install dependencies, and configure `backend/.env`:

```powershell
# From repository root
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
pip install tavily-python python-dotenv openai
```

Create `backend/.env`:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Start the FastAPI backend (from the repository root):

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.api_server:app --reload --port 8000
```

### 3. Frontend Setup

Configure `frontend/.env` (defaults to `http://localhost:8000`):

```env
VITE_API_URL=http://localhost:8000
```

Install packages and start the Vite dev server:

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/api/generate-blog` | Runs the full LangGraph workflow and returns the generated article |
| `GET` | `/images/{filename}` | Serves generated PNG diagrams from `backend/images/` |

### `POST /api/generate-blog`

**Request body:**

```json
{
  "topic": "How retrieval-augmented generation works",
  "audience": "Developers and technology enthusiasts",
  "tone": "Professional and engaging",
  "blog_kind": "explainer",
  "as_of": "2026-12-15"
}
```

Supported `blog_kind` values: `explainer`, `tutorial`, `news_roundup`, `comparison`, `system_design`.

**Response body:**

```json
{
  "topic": "How retrieval-augmented generation works",
  "blog_title": "How Retrieval-Augmented Generation Works",
  "mode": "hybrid",
  "needs_research": true,
  "queries": ["..."],
  "plan": {
    "blog_title": "...",
    "audience": "...",
    "tone": "...",
    "blog_kind": "explainer",
    "constraints": [],
    "tasks": []
  },
  "evidence": [
    {
      "title": "...",
      "url": "https://...",
      "published_at": "2026-12-01",
      "snippet": "...",
      "source": null
    }
  ],
  "image_specs": [],
  "final": "# How Retrieval-Augmented Generation Works\n\n..."
}
```

---

## Frontend Features

- **Topic & Controls:** Enter any topic (or pick a quick example), choose article format, target audience, writing tone, and `Research as of` date.
- **Rendered Article View:** Displays formatted Markdown (via `react-markdown` + `remark-gfm`) with generated diagrams loaded from `/images`.
- **Outline & Research Tab:** Inspect the generated section plan, word targets, and cited research URLs.
- **Markdown Export:** Download the finished article directly as a `.md` file.
