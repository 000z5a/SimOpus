# Choose a serving configuration

**Level: Intermediate · Application example**

Explore how an AI infrastructure team can use CPU simulation results to choose
which serving configurations to test on hardware. The five results below were
saved for the [video](../../README.md?start=268.208#walkthrough) using the earlier
image and `simulator --fixed`. They were computed on DeepSeek-V4.1-Flash costs of
SGLang 0.5.22. Each request had 131072 input
tokens, including a cached prefix of 129024. Change the mean targets to filter those
recorded runs.

<iframe className="simopus-study-frame" src="/assets/serving-configuration-study.html" title="Choose a serving configuration with SimOpus" loading="lazy"></iframe>

[Open the interactive example](../../../assets/serving-configuration-study.html)

## Read the decision

The rule is deliberately simple: among the supplied configurations that meet
both mean-based targets, choose the one with the greatest recorded output
throughput per modeled GPU. The three presets select concurrency 8, 32 and 16
respectively. Selecting a point shows its metrics and supplied token advance;
**See all five inputs** opens the complete comparison.

The first-token target illustrates why the two-axis plot is only part of a
decision. A configuration with greater output throughput may miss a mean TTFT
target. Raising the interactivity target to 400 tokens/s/user leaves no
candidate among these five points; untested configurations need their own runs.

Each point retains its supplied progress and calibration inputs, so the
comparison does not isolate concurrency or predict acceptance; see
[scope and limits](../../../user/sglang-simulator-support.md#scope-and-limits).
Mean-based targets cannot establish a P99 SLA.

This Fixed workload represents a controlled serving slice with a shared long
context. To study multi-turn request dependencies, changing arrivals and
reused context across a complete agent workflow, continue with
[the AgentX example](../agentx-replay/README.md).

## Apply it to your service

1. Run the [five-configuration tutorial](../pareto-scan/README.md) to build the current
   image and plot your own `simopus simulator --run` results. Its workloads
   have 133120 input tokens with 131072 cached. Both studies add 2048 new
   input tokens per request.
2. Read the saved configuration and results together. Preserve the supplied
   progress assumptions, software and data identity when repeating this study.
3. For a different service, use [explicit server and workload
   configurations](../../../user/reference/cli.md#simulator---run), with compatible cost
   profiles and data coverage.
4. Test the shortlisted candidate on the target hardware with the same model,
   software and workload. Check request distributions, cache behavior, memory
   and performance against the actual service objectives.
