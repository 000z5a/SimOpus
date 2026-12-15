# Reuse a prefix with chunked prefill

**Level: Intermediate**

Keep the visible Kimi-K3 prompt at 32768 tokens and vary how much is already
cached. This CPU exercise runs a recipe of three points. Use the CPU
environment and PerfDB from
[the first estimation](../first-prediction/README.md): the recipe names the
same two collections.

| Input | Value |
| --- | --- |
| Model / modeled deployment | Kimi-K3 / MI355X, SGLang 0.5.19, TP8/EP1 |
| Batch / output length | 1 / 128 tokens |
| Total visible input length | 32768 tokens |
| Cached prefix | 0, 8192, 16384 tokens |
| Prefill chunk budget | 16384 tokens |
| Attention / KV | BF16 / FP8 |
| Prefill / decode execution | Eager / CUDA Graph |

## Run the three prefixes

Read [the complete recipe](recipe.yaml),
then run:

```bash
simopus estimator --run \
  --recipe docs/examples/estimator/prefix-and-chunking/recipe.yaml \
  --perfdb-dir "<path of perfDB>" --output results/examples/prefix-and-chunking
```

Expect three cases and three data rows in the printed `summary.csv`, and a
warning that the three cases used configuration substitutions.

## Total input, cached input and new work

`isl` is the total visible prompt length, including the prefix.
The new prefill inputs are therefore:

| Cached prefix | New input tokens |
| --- | --- |
| 0 | 32768 |
| 8192 | 24576 |
| 16384 | 16384 |

The 16384-token chunk budget bounds new work in one prefill step. Earlier chunks
also become visible history for later chunks. Cached-prefix attention still
has work to perform, so a longer cached prefix is not a promise of proportionally
lower TTFT.

Compare `ttft_ms` across the three rows: it falls as the cached prefix grows.
`tpot_ms` is the same in all three, because decode begins with the same full
visible prompt and output length 128. A blank `prefix_len` cell in the CSV is
the zero-prefix case.

Read `has_substitutions` and `substitutions` too. Each row reports that an
FP8-KV query used BF16 KV measurements; the
[result reader](../read-results/README.md#read-the-actual-data-source) shows that query.
An attention lookup does not substitute the other
[execution mode](../../../user/reference/api.md#phase-execution-modes): it fails.

Edit `prefix_len` and `chunked_prefill_size` in
`search_space.static` for another study with matching measurements. These
three configurations do not certify every possible prefix or chunk size.
For cache state that changes across arriving requests, use the
[SGLang Simulator guide](../../../user/sglang-simulator-guide.md).
