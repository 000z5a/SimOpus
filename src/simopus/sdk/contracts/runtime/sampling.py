"""The fields of the complete before-worker sampling recipe a native record observed."""

from __future__ import annotations

# Named fields of the exact source-pinned, normalized SamplingParams Struct.
# Keep the complete recipe until a separate source audit proves cost equivalence.
SAMPLING_FIELDS = frozenset(
    "beam_width custom_params ebnf ebnf_full_assistant frequency_penalty ignore_eos "
    "is_normalized json_schema logit_bias max_new_tokens min_new_tokens min_p n "
    "no_stop_trim presence_penalty regex repetition_penalty sampling_seed "
    "skip_special_tokens spaces_between_special_tokens stop stop_regex "
    "stop_regex_max_len stop_regex_strs stop_str_max_len stop_strs stop_token_ids "
    "stream_interval structural_tag temperature top_k top_p watermark".split()
)
