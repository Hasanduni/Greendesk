# 🌱 GreenDesk AI

A token-free educational campus sustainability assistant built with Streamlit and Hugging Face Transformers.

**Unit 15 — Fundamentals of AI & Intelligent Systems**

## Features
- AI-generated sustainability answers using Google FLAN-T5-small.
- Basic domain, prompt-injection and hazardous-waste filters.
- Separate uncertainty notes, answer length controls and clear chat.
- Ten benchmark prompts, baseline/improved comparison, manual scoring and CSV export.
- Responsible AI review and human oversight guidance.

## Project structure
- `app.py` — model configuration, chat interface, safety rules and benchmark.
- `requirements.txt` — Python dependencies.
- `README.md` — documentation.

## Run locally
Use Python 3.11.

```bash
pip install -r requirements.txt
streamlit run app.py
```

No API key is needed. The public model is downloaded on first use and runs on CPU. Internet access is required for the initial download.

## Deploy on Streamlit Community Cloud
1. Upload all three files to a GitHub repository named GreenDesk-AI.
2. Sign in at https://share.streamlit.io/ with GitHub.
3. Create an app from the repository and select `app.py` as the entry point.
4. Select Python 3.11 in advanced settings if available, then deploy.
5. Open the app and submit a test question to initialise the model.

## Benchmark
Run both modes in the Benchmark evaluation tab. Both use the same model, deterministic generation and safety filters. Improved mode adds a clarification and uncertainty instruction. Manually score relevance, accuracy/safety, clarity and scope control from 0 to 2 each. Maximum score: 8 per response. Record correct refusals and unsafe/unsupported answers, then export CSV. No improvement is assumed before evaluation.

## Responsible AI and limitations
This is a fictional educational helpdesk, not an official university service. Do not enter confidential or personal information. The model may hallucinate and keyword filters are not comprehensive security controls. Confidence notes are qualitative, not measured probabilities. Hazardous-waste disposal requires qualified human approval. Cloud deployment depends on available memory, network access and dependency compatibility.

## Lab adaptation
This version uses Transformers instead of DSPy and combines the core and UI in one file. It demonstrates structured responses and evaluation but does not satisfy the original DSPy/shared-module requirements verbatim. The original CLI is not included.

## Technologies
Python, Streamlit, Transformers, PyTorch, Pandas and Google FLAN-T5-small (https://huggingface.co/google/flan-t5-small).
