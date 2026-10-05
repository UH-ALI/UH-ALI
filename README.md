# Hafiz Muhammad Umair Ali

AI/ML engineer in Karachi. I build LLM applications end to end: QLoRA fine-tuning and retrieval for small language models, LLM agents whose tool calls are validated before they run, and on-device pose estimation on mobile.

BS Computer Science, DHA Suffa University (CGPA 3.89/4.00, 2026) · 1st place, AI Seekho Google Antigravity Hackathon · Data Science Intern, 10Pearls

[Portfolio](https://umair-ali.vercel.app) · [LinkedIn](https://www.linkedin.com/in/hafiz-umair-ali/) · [Resume](https://umair-ali.vercel.app/assets/Hafiz_Umair_Ali_Resume.pdf) · [umairalih6@gmail.com](mailto:umairalih6@gmail.com)

---

## Selected work

### SLM Studio: no-code QLoRA fine-tuning and RAG for small language models

Final-year project, 4-person team · project lead; co-owned model fine-tuning and the RAG pipeline · [Repository](https://github.com/UH-ALI/SLM-STUDIO)

**Problem:** small businesses want an assistant trained on their own documents, without sending those documents to a hosted model API or buying datacenter GPUs.

- Model selection: we compared FLAN-T5, Qwen base models and Gemma on an 8 GB RTX 5060. The final setup picks the model by use case: Qwen3-1.7B for general and education, Qwen3-4B for business, finance and legal, and Phi-3.5-mini for medical.
- Training: Llama-3.3-70B (Groq) generates instruction pairs from the uploaded documents, then a 4-bit QLoRA adapter is trained with Unsloth. LoRA rank 16 (32 for finance, legal and medical), alpha = 2 × rank, on all attention and MLP projections, with 2,048-token sequences and an effective batch of 8.
- Retrieval: SHA-256 deduplication, header-aware chunking (1,500 characters, tables kept whole), `bge-small-en-v1.5` embeddings in ChromaDB, top-5 retrieval with a 0.45 cosine-distance cutoff.
- Serving on limited VRAM: each project's LoRA adapter is hot-swapped onto a shared 4-bit base model, with LRU eviction of base models, so many projects share one GPU. FastAPI, a Celery/Redis job queue and a Next.js front end with live training logs. Trained projects deploy as an embeddable chat widget.

`Python` `PyTorch` `Unsloth` `PEFT` `bitsandbytes` `ChromaDB` `FastAPI` `Celery` `Redis` `PostgreSQL` `Next.js`

### RepRush: on-device rep counting from phone-camera pose estimation

Hackathon, 3-person team · owned the capture track (camera → pose → rep counting → evidence) · [Repository](https://github.com/UH-ALI/RepRush)

**Problem:** count bodyweight reps and grade form from a propped-up phone camera. No video may leave the device, and the server must score each set from measurements alone.

- Pipeline: Google ML Kit pose landmarks → EMA smoothing (α = 0.35) → joint-angle signal → a two-state REST/PEAK machine with hysteresis. Thresholds are offsets from each athlete's calibrated rest angle; for a squat with rest ≈ 175°, a rep reaches peak at 110° and counts on the return past 150°. Any rep faster than 400 ms is rejected.
- Per-athlete calibration, left/right side selection, and presence and idle monitors. The pipeline emits a normalized evidence payload (angles, confidences, timestamps) and never sends pixels or a client-side score.
- The counting core is ~2,500 lines of pure Dart with no Flutter imports, so recorded landmark traces replay in unit tests without a device. That gives 182 capture tests, including 6 real-phone recordings (105 reps across squats, push-ups and pull-ups) kept as regression fixtures. One is a 20-rep push-up set with known ground truth. In one pull-up recording the posture rule rejects 7 hand drops.

`Dart` `Flutter` `Google ML Kit` `Riverpod` `Supabase`

### STRUGGLER: LLM-generated platformer levels from player telemetry

1st place, AI Seekho Google Antigravity Hackathon (Google, Telenor, MoITT) · team lead, AI systems · [Overview](https://github.com/UH-ALI/Struggler-overview) (source is private)

**Problem:** fixed level design can't respond to how a particular player is actually struggling.

- An Architect agent (Gemini 2.5 Flash on Vertex AI) generates level N+1 from level-N telemetry. It also adjusts difficulty and events live from in-level telemetry.
- Each generated layout passes a playability validator before it is cached. Unsolvable layouts trigger repair or a fallback level.
- The next level is generated asynchronously during play. A Cloud Functions relay keeps model credentials off the client. The project has 44 unit tests.

`Flutter` `Flame` `Gemini 2.5 Flash` `Vertex AI` `Cloud Functions`

### AQI Forecasting: scheduled feature, training and inference pipelines

10Pearls Data Science internship · [Repository](https://github.com/UH-ALI/air-quality-aqi-forecast)

**Problem:** produce 72-hour PM2.5/AQI forecasts for Delhi, with retraining that runs without manual steps.

- Data and features: one year of hourly weather (Open-Meteo) and pollution (OpenWeather) history. Lag, rolling-window, cyclical-time and interaction features are built from past hours only, and tests check this along with train/serve parity. They are published to a Hopsworks feature group.
- Models: a persistence baseline, Ridge, Random Forest and XGBoost on a chronological split. The champion is registered in the Hopsworks model registry, with SHAP for feature attribution.
- Evaluation: a rolling-origin backtest replays the production recursive forecaster over the held-out period and reports error by horizon (1–72 h) against naive baselines.
- Automation: GitHub Actions runs features hourly, inference every 6 hours and retraining weekly; the Actions history shows 2,000+ feature-pipeline runs.

`Python` `scikit-learn` `XGBoost` `SHAP` `Hopsworks` `GitHub Actions` `Streamlit`

### Sabaq: syllabus-grounded question generation with a verification pass

Independent project · [Repository](https://github.com/UH-ALI/Sabaq)

**Problem:** LLM-generated practice questions drift outside the syllabus or state facts the textbook doesn't support.

- Retrieval: the Sindh board Class 9 Biology textbook is split into 132 passages and embedded with `multilingual-e5-base` (asymmetric `query:`/`passage:` prefixes). Search is cosine similarity over a FAISS `IndexFlatIP`.
- Generation: Gemini 2.5 Flash writes MCQs and short-answer questions from the retrieved passages only, with Flash Lite as a fallback. A separate LLM pass rejects any question the source passage doesn't support.
- Grading and language: free-text answers are graded 0–10 against the textbook, with feedback in English, Urdu script or Roman Urdu.

`Python` `FAISS` `sentence-transformers` `Gemini` `Streamlit`

### TaskBuster: plan-then-execute agent with validated tool calls

Independent project · [Repository](https://github.com/UH-ALI/TaskBuster)

- Gemini returns a typed plan. Pydantic checks step order, tool names against an allowlist, and references to earlier step results before any tool runs.
- Tools: web search (Tavily), a calculator, a math solver, and document QA over local `all-MiniLM-L6-v2` embeddings. Only the retrieved snippets reach the model.
- The user sees an execution trace with sources. CI runs offline pytest and gitleaks secret scanning on every push.

`Python` `Gemini` `Pydantic` `sentence-transformers` `Streamlit` `pytest`

---

## Stack

| Area | Tools |
|---|---|
| Languages | Python, Dart, SQL, C++, SystemVerilog |
| LLMs & retrieval | LoRA/QLoRA (Unsloth, PEFT, bitsandbytes), Hugging Face Transformers, ChromaDB, FAISS, sentence-transformers (bge, e5, MiniLM), Gemini API / Vertex AI, Groq, Pydantic-validated tool calls |
| Machine learning | PyTorch, scikit-learn, XGBoost, pandas, SHAP |
| Computer vision | Google ML Kit pose detection (on-device) |
| MLOps & backend | Hopsworks feature store and model registry, GitHub Actions, FastAPI, Celery, Redis, PostgreSQL, Docker, Supabase |
| Apps | Flutter, Streamlit |

## Experience

| Role | Organization | Dates |
|---|---|---|
| Data Science Intern | 10Pearls (Shine program) | Apr – Jun 2026 |
| Mobile Development Trainee | Bano Qabil | Jun – Aug 2024 |
| Research Intern | MERL Lab (FPGA processor control and logic units) | Feb – Mar 2024 |

Also in digital design: an [AXI4-Lite to APB4 bridge](https://github.com/UH-ALI/axi4lite-to-apb4-bridge) and [AHB-Lite, AXI4-Lite and VGA RTL](https://github.com/UH-ALI/RTL-Design) in SystemVerilog, each verified with self-checking testbenches.
