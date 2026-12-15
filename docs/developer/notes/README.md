# Modeling notes

These short notes explain cost-model choices. Architecture and reference pages
own the current contracts; the [support matrices](../../user/README.md) and
[validation scope](../validation.md) own supported configurations and conclusions.

| Question | Note |
| --- | --- |
| How do execution mode and whole-forward profiles affect decode? | [Decode cost and TPOT](decode-tpot.md) |
| How does a prefill estimate differ from serving TTFT? | [Prefill and TTFT](prefill-ttft.md) |
| Why must collection and prediction use the same expert distribution? | [MoE routing](moe-routing.md) |

Original investigations, experiment tables and completed comparison reports are
retained outside Git. The [source index](../validation.md#sources-and-retained-material)
identifies their original revision. Keep new raw runs and investigations there;
add a maintained explanation here only when it answers a distinct modeling question.
