<div align="center">

# 🧠 Bhishmak AI
### Local-First Multimodal Small Language Model (SLM) Workspace Powered by Ollama

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Runtime-Ollama_Local_SLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio_Dark_Workspace-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Architecture](https://img.shields.io/badge/RAG-Hybrid_BM25_%2B_Embeddings_%2B_RRF-10B981?style=for-the-badge)](#hybrid-rag-document-vault)
[![Privacy](https://img.shields.io/badge/Privacy-100%25_Local_First-6366F1?style=for-the-badge)](#key-engineering-highlights)

<p align="center">
  A privacy-first, multi-mode local AI assistant built around Ollama SLMs — featuring dynamic model routing, Hybrid RAG with Reciprocal Rank Fusion (RRF), persistent user memory, live HTML sandboxing, SSRF-hardened web reading, vision analysis, voice I/O, and automated offline SLM benchmarking.
</p>

[Architecture](#-system-architecture) •
[16 AI Modes](#-16-specialized-ai-modes) •
[Hybrid RAG](#-hybrid-rag-document-vault) •
[Installation](#-quick-start--installation) •
[Configuration](#%EF%B8%8F-environment-variables) •
[Troubleshooting](#-troubleshooting)

</div>

---

## ✨ Key Engineering Highlights

- **100% Local SLM Execution:** Runs directly on your local machine through Ollama with zero mandatory paid APIs and full data privacy.
- **Dynamic Multi-Model Routing:** Automatically inspects installed Ollama models (`/api/tags`), classifies them by architecture/family (`general`, `coder`, `vision`, `embedding`), and routes each request to the most suitable model without falling back to incompatible weights.
- **Hybrid RAG Document Vault:** Combines **Structure-Aware Chunking**, **BM25 + Bigram Phrase Matching**, and **Local Dense Vector Embeddings** merged via **Reciprocal Rank Fusion (RRF)**.
- **Long-Term Memory & Context Retrieval:** Extracts durable user profile facts while filtering ephemeral states, supports natural forget commands, and retrieves relevant older chat turns using BM25-style IDF + recency scoring.
- **Multimodal & Live Sandboxing:** Supports image/screen analysis (`PIL.ImageGrab` + vision SLMs), 16:9 HD thumbnail generation with automatic fallback models, live sandboxed `<iframe>` HTML execution, voice dictation (`en-IN`), and TTS responses.
- **Security & Reliability First:** Built with SSRF IP-range blocking for web scraping, thread-safe atomic JSON writes (`RLock` + temp-file `os.replace`), HTTP connection pooling with retry backoff, automatic free-port discovery, and graceful degradation when optional libraries are absent.

---

## 🏗️ System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        Gradio Dark-Mode Workspace                          │
│  [Chat UI] [16 Modes] [Voice Mic/TTS] [Live Screen] [Doc Vault] [Sandbox]  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                   Intent Analyzer & Context Orchestrator                   │
│  • Language Detection (English / Hindi Devanagari / Hinglish)              │
│  • Follow-Up Query Expansion & Multi-Step Reasoning Detection              │
│  • Persistent Memory Injection (data/user_memory.json)                     │
│  • BM25 + Recency Older-Turn Recall (data/chat_history.json)               │
└───────────┬────────────────────────┬────────────────────────┬──────────────┘
            │                        │                        │
            ▼                        ▼                        ▼
┌───────────────────────┐ ┌───────────────────────┐ ┌────────────────────────┐
│   Hybrid RAG Vault    │ │   External Research   │ │  Local Action Engines  │
│ • PDF / DOCX / Code   │ │ • DDGS + Instant API  │ │ • PC Commander (Win)   │
│ • Heading-Aware Split │ │ • Wikipedia Fallback  │ │ • 16:9 Image Generator │
│ • BM25 + Bigrams      │ │ • SSRF-Safe Scraper   │ │ • HTML5 Live Iframe    │
│ • Ollama Embeddings   │ │ • YouTube Transcripts │ │ • Offline Lab Benchmark│
│ • RRF Fusion Ranking  │ │                       │ │                        │
└───────────┬───────────┘ └───────────┬───────────┘ └───────────┬────────────┘
            └─────────────────────────┼─────────────────────────┘
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     Intelligent Ollama Model Router                        │
│   [General SLMs]    [Coder SLMs]    [Vision Models]    [Embedding Models]  │
│      (phi3,          (qwen2.5-coder,    (llava,         (nomic-embed-text, │
│    llama3, qwen)      deepseek)       llama3.2-vision)   mxbai-embed)      │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ Streaming / Single-Shot HTTP Pool
                                     ▼
                       ┌───────────────────────────┐
                       │   Local Ollama Runtime    │
                       │  [http://127.0.0.1:11434](http://127.0.0.1:11434)   │
                       └───────────────────────────┘
