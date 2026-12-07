# CPU image for the demo API. Build from the project folder (it needs checkpoints/, demo/backend/assets, demo/demo_data):
#   docker build -f demo/backend/Dockerfile -t cs-demo .
#   docker run -p 8000:8000 cs-demo
# The image contains the checkpoints and dataset text (replay sentences): do not push it to a public registry.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/app/.hf CS_DEMO_DEVICE=cpu
WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY demo/backend/requirements.txt demo/backend/requirements.txt
RUN pip install --no-cache-dir -r demo/backend/requirements.txt

# Bake the base configs / tokenizers, the suggestion LM and the Hinglish LID into the image (no network at runtime)
RUN python -c "from transformers import AutoConfig, AutoTokenizer, AutoModelForMaskedLM, AutoModelForTokenClassification as T; \
[AutoConfig.from_pretrained(m) or AutoTokenizer.from_pretrained(m) for m in ('xlm-roberta-base', 'bert-base-multilingual-cased')]; \
AutoModelForMaskedLM.from_pretrained('xlm-roberta-base'); \
h = 'sagorsarker/codeswitch-hineng-lid-lince'; AutoTokenizer.from_pretrained(h); T.from_pretrained(h)"
ENV HF_HUB_OFFLINE=1

COPY demo/backend/cs_demo demo/backend/cs_demo
COPY demo/backend/assets/baseline_xlmr_keep.json demo/backend/assets/
COPY demo/demo_data demo/demo_data
COPY checkpoints checkpoints
COPY data data

EXPOSE 8000
CMD ["uvicorn", "cs_demo.app:app", "--app-dir", "demo/backend", "--host", "0.0.0.0", "--port", "8000"]
