"""Shared, dependency-free classification of canonical HF architectures."""

ARCHITECTURE_TO_MODEL_FAMILY: dict[str, str] = {
    "Qwen3ForCausalLM": "LLAMA",
    "Qwen2ForCausalLM": "LLAMA",
    "LlamaForCausalLM": "LLAMA",
    "MiMoForCausalLM": "LLAMA",
    "DeepseekV3ForCausalLM": "DEEPSEEK",
    "KimiK25ForConditionalGeneration": "KIMIK25",
    "Qwen3_5MoeForConditionalGeneration": "QWEN35",
    "KimiK3ForConditionalGeneration": "KIMIK3",
    "MiniMaxM3SparseForConditionalGeneration": "DEEPSEEKV32",
    "DeepseekV32ForCausalLM": "DEEPSEEKV32",
    "GlmMoeDsaForCausalLM": "DEEPSEEKV32",
    "Glm5NextForConditionalGeneration": "GLM5NEXT",
    "DeepseekV4ForCausalLM": "DEEPSEEKV4",
    "DeepseekV41ForCausalLM": "DEEPSEEKV41",
    "Qwen3_5MoeForCausalLM": "QWEN35",
    "Qwen4ExpForConditionalGeneration": "QWEN4EXP",
}
