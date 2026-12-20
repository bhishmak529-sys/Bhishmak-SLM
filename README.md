<div align="center">

<!-- HERO BANNER -->
<h1>⚡ Bhishmak-SLM</h1>
<h3>Privacy-First Local Multi-Model AI Workspace Powered by Ollama</h3>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://ollama.com/"><img src="https://img.shields.io/badge/Inference-Ollama_SLM-000000?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama Local SLM"></a>
  <a href="https://www.gradio.app/"><img src="https://img.shields.io/badge/Interface-Gradio_Dark_UI-F97316?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio UI"></a>
  <a href="#-hybrid-rag-document-vault"><img src="https://img.shields.io/badge/RAG-BM25_%2B_Embeddings_%2B_RRF-10B981?style=for-the-badge" alt="Hybrid RAG"></a>
  <a href="#-security--reliability-architecture"><img src="https://img.shields.io/badge/Privacy-100%25_Local_First-6366F1?style=for-the-badge" alt="100% Local First"></a>
</p>

<p>
  <b>Bhishmak-SLM</b> is an engineering-grade, local-first Small Language Model (SLM) workspace built with <b>Python</b>, <b>Gradio</b>, and <b>Ollama</b>.<br>
  Designed for computer science students, full-stack developers, and creators — running open-weights models directly on consumer hardware with zero mandatory paid cloud APIs.
</p>

<h4>
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-16-specialized-ai-modes">16 AI Modes</a> •
  <a href="#-hybrid-rag-document-vault">Hybrid RAG</a> •
  <a href="#-independent-local-slm-lab-benchmark-phi3mini">Lab Benchmark</a> •
  <a href="#-installation--quick-start">Quick Start</a> •
  <a href="#-configuration--hardware-guide">Hardware Guide</a>
</h4>

</div>

---

> [!IMPORTANT]
> **100% Local-First Execution:** Core chat, coding, vision inspection, document RAG, memory persistence, and offline SLM lab benchmarks execute locally through Ollama (`http://127.0.0.1:11434`). Optional online utilities (live web search, website reader, YouTube transcripts, and thumbnail generation) are strictly opt-in.

---

## 📊 Why Bhishmak-SLM?

| Capability | Typical Cloud Chatbots | **Bhishmak-SLM (Local Workspace)** |
| :--- | :--- | :--- |
| **Inference & Privacy** | Cloud servers; prompts leave device | **100% On-Device via Ollama** (zero data leakage) |
| **Model Selection** | Single fixed model per chat | **Capability-Aware Router** (`general` / `coder` / `vision` / `embedding`) |
| **Document Q&A (RAG)** | Basic upload limits or paid tier | **Local Hybrid RAG** (Okapi BM25 + Bigrams + Local Embeddings + RRF) |
| **Long-Term Memory** | Opaque cloud memory | **Inspectable Local JSON** with transient-state filtering & natural forget commands |
| **Live Web Prototyping** | Static code blocks | **Sandboxed Live HTML5 `<iframe>` Preview** with auto-healing mode |
| **Offline Verification** | Requires internet connection | **Built-In Offline Lab Benchmark** with timestamped report export |

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph UI["Gradio Dark-Mode Workspace (127.0.0.1:7920)"]
        direction LR
        Chat["Streaming Chat & 16 Modes"]
        Media["Image Attach / Live Screen"]
        Voice["Web Speech Mic (en-IN) & gTTS"]
        Sandbox["HTML5 Live Sandbox Iframe"]
    end

    subgraph Core["Intent Analyzer & Context Orchestrator"]
        direction LR
        Intent["Language Detection\n(EN / Hindi / Hinglish)"]
        Expand["Follow-Up Query Expander"]
        Mem["Categorized User Memory\n(data/user_memory.json)"]
        Hist["BM25 + Recency Recall\n(data/chat_history.json)"]
    end

    subgraph Retrieval["Context & Local Execution Pipelines"]
        direction LR
        RAG["Hybrid RAG Vault\nBM25 + Bigrams + Ollama Embeddings\n→ Reciprocal Rank Fusion (RRF)"]
        Web["Multi-Source Research\nDDGS → Instant API → Wikipedia\n+ SSRF-Safe Scraper + YouTube"]
        Tools["Action Engines\nPC Commander | 16:9 Thumbnails\nOffline SLM Lab Benchmark"]
    end

    subgraph Router["Capability-Aware Ollama Model Router (/api/tags • 60s Cache)"]
        direction LR
        Gen["General SLMs\nphi3:mini / llama3 / qwen2.5"]
        Code["Coder SLMs\nqwen2.5-coder / deepseek-coder"]
        Vis["Vision Models\nllava / llama3.2-vision"]
        Emb["Embedding Models\nnomic-embed-text / mxbai-embed"]
    end

    UI --> Core
    Core --> Retrieval
    Retrieval --> Router
    Router -->|"Pooled HTTP Streaming + Retry"| Ollama[("Local Ollama Runtime\n[http://127.0.0.1:11434](http://127.0.0.1:11434)")]
```

---

## 🧠 Core Engineering Modules

### 1. Capability-Aware Multi-Model Router
Instead of hardcoding a single model name, Bhishmak-SLM dynamically queries Ollama's `/api/tags` endpoint (cached for 60 seconds), inspects model architecture families (`bert`, `clip`, `mllama`) and naming patterns, and routes every prompt strictly to a compatible model class:
- **General Reasoning (`general`)** → Prefers `llama3.1`, `llama3.2`, `llama3`, `qwen2.5`, `gemma2`, `mistral`, `phi3:mini`.
- **Software Engineering (`coder`)** → Prefers `qwen2.5-coder` (`7b` / `3b` / `1.5b`), `deepseek-coder`, `codellama`.
- **Visual & UI Analysis (`vision`)** → Strictly requires a multimodal model (`llava`, `llama3.2-vision`, `minicpm-v`, `moondream`, `qwen2-vl`) and never silently falls back to a text-only model.
- **Dense Embeddings (`embedding`)** → Auto-detects `nomic-embed-text`, `mxbai-embed-large`, `all-minilm`, or `bge-m3` to upgrade the Document Vault to hybrid semantic retrieval.

### 2. Hybrid RAG Document Vault
Upload academic PDFs, Word documents, Markdown notes, or source code files (`.pdf`, `.docx`, `.txt`, `.md`, `.py`, `.html`, `.css`, `.js`, `.json`, `.csv`, `.c`, `.cpp`, `.sql`, `.java`) into a persistent local index (`data/academic_vault.json`).

<details>
<summary><b>🔬 Click to inspect Hybrid RAG Chunking, BM25 & RRF Retrieval Internals</b></summary>

1. **Structure-Aware Chunking:**
   - Splits documents into `1,000`-character sections with `180`-character overlap while respecting paragraph boundaries, sentence endings, PDF page numbers (`[Page N]`), DOCX tables, and active structural headers (`#`, `UNIT`, `CHAPTER`, `SECTION`, `MODULE`, `TOPIC`).
2. **Stage 1 — Lexical & Phrase Scoring (Okapi BM25+):**
   - Computes IDF-weighted BM25 scores (`k1 = 1.5`, `b = 0.75`) over tokenized chunks (filtering English + Hindi/Hinglish stopwords).
   - Applies **Bigram Phrase Boost** (`+1.25`), **Source Filename Boost** (`+1.5`), and **Query Term Coverage Scaling** (`0.7 + 0.3 × coverage`) with a minimum relevance threshold (`0.85`).
3. **Stage 2 — Local Dense Embeddings (Automatic when available):**
   - Computes vectors locally via Ollama `/api/embeddings` (for documents up to `120` chunks) and ranks candidates via Cosine Similarity (`>= 0.45`).
4. **Stage 3 — Reciprocal Rank Fusion (RRF):**
   - Merges lexical and semantic candidate lists using:
     $$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Semantic}\}} \frac{1}{40 + \text{rank}_r(d)}$$
   - Returns the top `context_depth` (`1–10`, configurable in UI) source-attributed sections directly into the prompt context.

</details>

### 3. Persistent Chat, IDF Turn Recall & Categorized Memory
- **Rolling History + Older-Turn Recall:** Keeps up to `2,000` stored messages (`data/chat_history.json`) and dynamically injects both recent turns (last `24` messages within a `28,000`-char budget) and older relevant turns retrieved via BM25-style IDF + recency bonus scoring.
- **Smart User Profile Extraction (`data/user_memory.json`):** Extracts durable attributes (`name`, `education`, `location`, `goal`, `preference`, `project`, `explicit_note`), upserts singleton fields cleanly, and blocks transient conversational states (`tired`, `stuck`, `right now`, `abhi`, etc.) using an ephemeral disqualifier filter.
- **Natural Forgetting & Safe Archiving:** Say `"forget that ..."` or `"bhool jao ki ..."` to erase stored facts. Clicking **New conversation** archives the session into `data/chat_archive.json` (retaining up to `100` archived sessions) without deleting long-term memory.

### 4. Multi-Source Web, Media & Multimodal Utilities
- **3-Tier Live Web Search:** Queries `duckduckgo-search` (top 5 hits) → falls back to **DuckDuckGo Instant Answer API** → supplements with **Wikipedia Search API**, returning timestamped, source-cited snippets.
- **SSRF-Protected Website Reader:** Strips boilerplate tags (`script`, `style`, `nav`, `footer`, `svg`, `aside`) and extracts clean headings, paragraphs, and code blocks.
- **YouTube Transcript Analyzer:** Parses `youtube.com/watch`, `youtu.be`, `/shorts/`, `/embed/`, and `/live/` URLs to feed video transcripts directly into the SLM.
- **16:9 HD Thumbnail Pipeline:** Uses a 4-stage `flux` / `turbo` Pollinations fallback, rejects generic `1:1` placeholder responses via Pillow dimension checks, and saves `1280×720` LANCZOS-resized HD outputs.
- **Live Screen Capture & Voice I/O:** One-click desktop capture (`PIL.ImageGrab`), Chrome/Edge browser dictation (`en-IN` Web Speech API), and automated `gTTS` audio playback (skipping code blocks cleanly).

---

## 🛠️ 16 Specialized AI Modes

Every mode in `MODE_CONFIG` binds tailored system protocols with calibrated inference budgets (`num_ctx`, `num_predict`, `top_p`, `repeat_penalty`):

| # | Mode Name | Category | Model Class | Context / Max Tokens | Primary Use Case |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Casual Chat & Assistant** | General | `general` | `8192` / `1400` | Everyday Q&A, natural English / Hindi / Hinglish chat & planning |
| 2 | **BCA Exam Mode** | Academic | `general` | `8192` / `2000` | 2 / 5 / 10-mark university answers with ASCII diagrams & summaries |
| 3 | **BCA Mock Test Engine** | Academic | `general` | `8192` / `2000` | Generates Section A/B/C question papers & objectively grades answers |
| 4 | **Deep Coding Tutor Mode** | Engineering | `coder` | `8192` / `2200` | Root-cause debugging, runnable code, edge cases & Big-O complexity |
| 5 | **Web-Dev Sandbox & Auto-Healer** | Engineering | `coder` | `8192` / `2600` | Single-file responsive HTML5/CSS/JS rendered live in a sandboxed `<iframe>` |
| 6 | **Data Structures & Logic Tutor** | Engineering | `coder` | `8192` / `2000` | Dry-run traces, stack/pointer frames, K-Maps, truth tables & C/C++/Python |
| 7 | **Autonomous Code Agent (Self-Healing)** | Engineering | `coder` | `8192` / `2400` | Traceback root-cause isolation, minimal safe patches & local test commands |
| 8 | **Super Vision** | Vision | `vision` | `4096` / `1500` | OCR, error screenshot analysis, chart inspection & live screen debugging |
| 9 | **UI/UX Vision Critic** | Vision | `vision` | `6144` / `1800` | Audits UI screenshots for layout hierarchy, WCAG contrast & CSS fixes |
| 10 | **AI Image & Thumbnail Creator** | Creative | `image` | `4096` / `500` | Generates `1280×720` (16:9) HD thumbnails from natural scene descriptions |
| 11 | **YouTube Vlog Assistant** | Creative | `general` | `8192` / `1800` | 15s retention hooks, shot outlines, high-CTR titles, SEO tags & thumbnails |
| 12 | **Gen-Z Video Scripter** | Creative | `general` | `6144` / `1500` | Short-form Reels/Shorts & kinetic text scripts with 0–2s pattern interrupts |
| 13 | **Community & Visual Aid Creator** | Education | `general` | `8192` / `1800` | Bilingual (Hindi Devanagari + English) charts, posters & awareness tables |
| 14 | **Auto-Recruitment Document Formatter** | Career | `general` | `8192` / `1800` | ATS-friendly resume/cover-letter refinement & Python PDF/image scripts |
| 15 | **Weekend Chill Mode** | Lifestyle | `general` | `6144` / `1400` | Curated movie, series, gaming & weekend plans tailored to mood/vibe |
| 16 | **PC Commander (Local Automation)** | Utility | `general` | `4096` / `600` | Launches Windows workflows (VS Code, Notepad, Calculator, Study/Vlog tabs) |

---

## 🧪 Independent Local SLM Lab Benchmark (`phi3:mini`)

Bhishmak-SLM includes a built-in **Run local lab report** engine that executes standardized offline queries against the local SLM runtime, streams progress inside the UI, and exports a downloadable timestamped benchmark file (`generated/Ollama_Lab_Report_<timestamp>.txt`).

### Terminal Execution Commands
```bash
# 1. Verify Ollama installation
ollama --version

# 2. Download and run the local Small Language Model
ollama run phi3:mini
```

### Benchmark Prompts Evaluated Offline

| # | Prompt | Evaluation Focus |
| :-: | :--- | :--- |
| 1 | *"What is Python?"* | Foundational CS concept accuracy |
| 2 | *"Explain Flask in simple words."* | Technical simplification & clarity |
| 3 | *"Give five task ideas for a to-do app."* | Structured ideation & formatting |
| 4 | *"Break 'Learn Python' into five small steps."* | Actionable step-by-step planning |

### 📝 5-Line Lab Explanation Summary
1. Installed Ollama and executed the `phi3:mini` Small Language Model locally on the laptop.
2. Prompted the local model with four foundational programming and task-planning questions directly from the local runtime.
3. Processed all queries 100% offline using local GPU/CPU hardware resources without relying on ChatGPT or any paid online AI API.
4. Verified low-latency local token streaming, structured technical explanations, and complete on-device data privacy.
5. Confirmed that open-source Small Language Models can independently handle study, coding, and productivity workflows offline.

---

## 🛡️ Security & Reliability Architecture

<details>
<summary><b>🔒 Click to view Production Hardening Details</b></summary>

- **SSRF Network Guard (`_is_safe_public_url`):** Performs pre-request DNS resolution (`socket.getaddrinfo`) and rejects `localhost`, `.local`, loopback, private LAN, link-local, and reserved IP ranges before scraping any URL.
- **Thread-Safe Atomic Persistence:** All JSON state updates (`chat_history`, `chat_archive`, `user_memory`, `academic_vault`) acquire a `threading.RLock`, write to a UUID-tagged `.tmp` file, and commit via atomic `os.replace`.
- **Pooled HTTP Transport with Retries:** Uses a shared `requests.Session` mounted with `HTTPAdapter(pool_connections=10, pool_maxsize=20)` and automatic retry backoff on `502`, `503`, and `504` responses.
- **Bounded Storage Housekeeping:** Automatically prunes old generated audio, image, and lab report artifacts in `generated/` once file count exceeds `60` (`MAX_GENERATED_FILES`).
- **Graceful Optional Degradation:** Safely guards optional packages (`Pillow`, `gTTS`, `youtube-transcript-api`, `python-docx`, `beautifulsoup4`, `duckduckgo-search`) so missing extras disable only their specific utility rather than crashing startup.
- **Auto Free-Port Discovery:** Binds to `BHISHMAK_PORT` (default `7920`) and automatically scans `7860–7959` if the port is already occupied.

</details>

---

## ⚙️ Installation & Quick Start

### 1. Prerequisites
- **Python 3.10+**
- **Ollama** installed and running locally → [Download Ollama](https://ollama.com/download)

### 2. Clone the Repository
```bash
git clone [https://github.com/bhishmak529-sys/Bhishmak-SLM.git](https://github.com/bhishmak529-sys/Bhishmak-SLM.git)
cd Bhishmak-SLM
```

### 3. Create a Virtual Environment *(Recommended)*
```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Python Dependencies
```bash
pip install --upgrade gradio PyPDF2 requests pillow gtts youtube-transcript-api python-docx beautifulsoup4 duckduckgo-search
```

### 5. Pull Recommended Local Models in Ollama
```bash
ollama pull phi3:mini             # Fast lightweight general SLM
ollama pull llama3:latest         # Strong general reasoning model
ollama pull qwen2.5-coder:1.5b    # Fast specialized coding SLM
ollama pull llava:latest          # Multimodal vision & UI analysis
ollama pull nomic-embed-text      # Optional: upgrades RAG Vault to Hybrid Semantic + BM25
```

### 6. Launch Bhishmak-SLM
```bash
python app.py
```

> [!TIP]
> The app automatically scans for an available local port (default `http://127.0.0.1:7920`) and opens directly in your default web browser.

---

## 🖥️ Configuration & Hardware Guide

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local or LAN Ollama runtime endpoint |
| `OLLAMA_KEEP_ALIVE` | `45m` | Keeps loaded SLM weights warm in RAM/VRAM between turns |
| `BHISHMAK_PORT` | `7920` | Preferred local Gradio server port (auto-scans `7860–7959`) |
| `POLLINATIONS_API_KEY` | `""` *(optional)* | Routes thumbnail generation through `gen.pollinations.ai` with Bearer auth |

### Recommended Local Model Tier by Hardware

| Machine Profile | General Model | Coder Model | Vision & Embeddings |
| :--- | :--- | :--- | :--- |
| **8 GB RAM (CPU / Integrated GPU)** | `phi3:mini` | `qwen2.5-coder:1.5b` | `nomic-embed-text` |
| **16 GB RAM + 6 GB VRAM (e.g., RTX 4050)** | `llama3.2:latest` / `phi3:mini` | `qwen2.5-coder:3b` or `7b` | `llava:latest` + `nomic-embed-text` |
| **32 GB+ RAM / 12 GB+ VRAM** | `llama3.1:latest` / `qwen2.5:latest` | `qwen2.5-coder:7b` | `llama3.2-vision:latest` + `mxbai-embed-large` |

---

## 📂 Project Structure

```text
Bhishmak-SLM/
├── app.py                        # Core application: Router, Hybrid RAG, Memory, Tools & Gradio UI
├── README.md                     # Technical documentation & Local SLM Lab Benchmark report
├── data/                         # Auto-created atomic JSON storage
│   ├── chat_history.json         # Active conversation history (up to 2,000 messages)
│   ├── chat_archive.json         # Archived conversation sessions (up to 100 sessions)
│   ├── user_memory.json          # Extracted durable user profile facts (up to 100 facts)
│   └── academic_vault.json       # Structure-aware RAG chunks & optional local embeddings
└── generated/                    # Auto-created bounded media outputs (max 60 files)
    ├── screen_capture.png        # Live desktop screenshot buffer
    ├── image_<seed>.jpg          # Generated 1280x720 HD thumbnails
    ├── voice_<ts>.mp3            # gTTS voice replies
    └── Ollama_Lab_Report_*.txt   # Exported offline SLM benchmark reports
```

---

## 🔧 Troubleshooting

<details>
<summary><b>❌ "I cannot connect to Ollama"</b></summary>

Ensure the Ollama background daemon is running before sending a prompt:
```bash
ollama serve
```
Verify the API is live at `http://127.0.0.1:11434/api/tags`.
</details>

<details>
<summary><b>👁️ "Visual analysis requires a vision-capable model"</b></summary>

`Super Vision`, `UI/UX Vision Critic`, and image uploads require a multimodal Ollama model. Pull one and retry:
```bash
ollama pull llava:latest
```
</details>

<details>
<summary><b>🎙️ Microphone dictation button displays a browser alert</b></summary>

Speech recognition uses the browser Web Speech API (`webkitSpeechRecognition`), which requires **Google Chrome** or **Microsoft Edge** running on `127.0.0.1` / `localhost`.
</details>

<details>
<summary><b>🌐 Website reader refuses a URL</b></summary>

For SSRF safety, `_is_safe_public_url()` blocks `localhost`, `.local`, loopback, and private network IPs. Provide a public `http://` or `https://` URL.
</details>

---

<div align="center">

### 👤 Author
**Bhishmak**  
GitHub: [@bhishmak529-sys](https://github.com/bhishmak529-sys)

<sub>Built for fast, private, offline-first AI workflows. If you found <b>Bhishmak-SLM</b> useful, consider leaving a ⭐ on the repository!</sub>

</div>
