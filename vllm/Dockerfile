# vLLM (CPU) serving one exported tiny GPT behind the OpenAI API.
#
# Build from the repository folder (the model is copied into the image):
#   uv run --with safetensors --with numpy vllm/export_hf.py --config configs/luna-ctx128.toml
#   docker build -f vllm/Dockerfile -t tinygpt-vllm .
#   docker run -d --name tinygpt --shm-size 1g -p 127.0.0.1:8010:8000 tinygpt-vllm
# Or simply:  docker compose -f vllm/compose.yaml up -d --build
#
# Another model:  --build-arg MODEL=hf_models/<run>/<rl or finetuned>
# The tag is multi-arch: Docker picks arm64 (Apple Silicon) or x86_64 by itself.

FROM vllm/vllm-openai-cpu:v0.36.0

ARG MODEL=hf_models/luna-ctx128/rl
COPY ${MODEL} /model

# 1 GB for the KV cache (each seat's label and message, kept while writing)
ENV VLLM_CPU_KVCACHE_SPACE=1

EXPOSE 8000
# The image's entrypoint is `vllm serve`; these are its arguments.
# The context length (max_model_len) comes from the model's config.json (n_positions).
CMD ["/model", "--served-model-name", "tinygpt", "--dtype", "float32", "--max-num-seqs", "8"]
