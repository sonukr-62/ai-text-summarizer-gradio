# 📝 AI Text Summarizer (Qwen2.5 + Gradio)

A free, API-key-less summarizer that turns pasted text or PDF/TXT files into a **short summary**, **bullet points**, or an **"Explain like I'm 12"** version. It runs an open-source LLM (**Qwen2.5-3B-Instruct**, float16) on a single GPU such as the free Colab Tesla T4, and handles long documents with a **map-reduce** strategy.

> GenAI & LLM Project · Sonu Kumar (SCA25MSD066) · School of Computer Applications, Dayananda Sagar University

**Demo video:** [YouTube link here] &nbsp;|&nbsp; **Colab:** open `notebooks/AI_Text_Summarizer_LLM_Gradio.ipynb`

## Features
- No API key, no per-token cost, documents stay on your machine
- Input: pasted text, PDF or TXT (an uploaded file takes priority)
- Three styles × three lengths, creativity (temperature) slider
- Long documents: sentence-aligned chunks (~1,500 tokens) → bullet notes → bounded compression (≤3 rounds) → final style prompt
- Grounding rule in every prompt (use only information in the text)
- Run statistics: words, tokens, chunks, LLM calls, output words, time

## How it works
![Architecture](docs/architecture.png)

| Parameter | Value |
|---|---|
| `DIRECT_LIMIT` | 2,500 tokens (single-call path) |
| `MAX_DOC_TOKENS` | 40,000 tokens (longer input truncated, user notified) |
| Chunk size | 1,500 tokens, whole sentences only |
| Notes per chunk | ≤ 8 bullets, ≤ 250 new tokens, temperature 0.2 |
| Compression rounds | up to 3 |

## Installation
Requirements: Python 3.9+, an NVIDIA GPU with ~16 GB memory recommended (a free Colab T4 works), ~6 GB disk for the model download on first run.

```bash
git clone https://github.com/<your-username>/ai-text-summarizer.git
cd ai-text-summarizer
pip install -r requirements.txt
```

## Usage
```bash
python app.py                  # local app on http://127.0.0.1:7860
python app.py --share          # also create a temporary public gradio.live link
python app.py --model Qwen/Qwen2.5-1.5B-Instruct   # if the GPU runs out of memory
```

Use it from Python:
```python
from summarizer import Summarizer
from summarizer.llm import LLM

s = Summarizer(LLM())
text, stats = s.summarize(open("examples/sample_article.txt").read(), "Bullet points", "Medium", 0.3)
print(text); print(stats)
```

**On Google Colab:** Runtime → Change runtime type → T4 GPU, then `!git clone ...`, `%cd ai-text-summarizer`, `!pip install -r requirements.txt`, `!python app.py --share`. Or just run the notebook in `notebooks/`.

## Project structure
```
app.py                 Gradio web app
summarizer/            config, prompts, text_utils, llm, pipeline
tests/                 offline unit tests (no GPU needed)
notebooks/             original Colab notebook
examples/              sample_article.txt
docs/                  report, IEEE paper, video script, diagram
requirements.txt  LICENSE  README.md
```

## Tests
```bash
python -m unittest discover -s tests -v
```
Nine offline tests use a stub tokenizer and fake LLM to check cleaning, sentence-aligned chunking, routing (direct vs map-reduce), truncation and prompt grounding. They verify logic, not summary quality.

## Results (recorded test)
262-word article, Medium length, temperature 0.3, Tesla T4:

| Style | Calls | Time | Output |
|---|---|---|---|
| Short summary | 1 | 10.3 s | 90 words, one paragraph |
| Bullet points | 1 | 7.3 s | 85 words, 7 bullets |
| Explain like I'm 12 | 1 | 15.0 s | 155 words, analogy style |

The map-reduce path is implemented but has **not** been formally benchmarked; no ROUGE/BERTScore results are reported yet.

## Limitations
No OCR for scanned PDFs · grounding is prompt-based only, so a 3B model can still make slips · text beyond 40,000 tokens is cut · length targets are soft guidance · notes can lose fine detail.

## Future work
OCR, multilingual support, ROUGE/BERTScore/human evaluation, 4-bit quantization or a larger model, streaming and download, chat with PDF, permanent hosting (Hugging Face Spaces / Cloud Run).

## Documentation
`docs/Project_Report.docx|pdf` · `docs/Research_Paper_IEEE.docx|pdf` · `docs/YouTube_Video_Script.docx`

## Credits & licence
Qwen2.5 (Qwen Team), Hugging Face Transformers, PyTorch, Gradio, pypdf. Code released under the [MIT License](LICENSE).
