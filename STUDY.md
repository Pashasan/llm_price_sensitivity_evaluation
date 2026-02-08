# Are LLMs Price Sensitive? A Conjoint Benchmark for Measuring the Economic Preferences of Large Language Models

## 1. Introduction

Large language models are rapidly moving beyond text generation into autonomous decision-making roles. AI agents now book hotels, compare products, and negotiate purchases on behalf of human users (McKinsey, 2025; BCG, 2025). This transition from *tool* to *agent* raises a question that existing LLM benchmarks do not address: **what economic preferences do these models exhibit when making choices that involve tradeoffs between price and quality?**

The dominant paradigm in LLM evaluation focuses on cognitive capabilities---reasoning, knowledge recall, code generation, and instruction following. Benchmarks such as MMLU (Hendrycks et al., 2021) measure what models *know*. But when an LLM acts as a purchasing agent, what matters is not only whether it *understands* the options but what it *chooses*. Two models with identical scores on intelligence benchmarks may exhibit radically different price sensitivities, leading to very different purchasing outcomes when deployed as consumer agents.

This study proposes a simple, reproducible benchmark for measuring the economic preferences of LLMs: a choice-based conjoint experiment. We present five open-source language models with 3,600 binary hotel room comparisons---varying in price, star rating, room size, and bed type---and estimate their implied utility functions using discrete choice models. The results reveal striking heterogeneity: some models are strongly price-sensitive in ways consistent with rational consumer behavior, while others exhibit no sensitivity to any attribute whatsoever, instead defaulting to pure position bias.

These findings matter for the emerging field of agentic commerce. If businesses deploy LLMs as shopping agents, the models' latent economic preferences will shape real purchasing decisions---even when users set guardrails. A user might specify a budget range and minimum star rating, but if multiple options pass those filters, the agent's default behavior determines the final choice. Understanding that default behavior is therefore a prerequisite for responsible deployment.

## 2. Related Work

### 2.1 LLMs as Simulated Economic Agents

Horton (2023) introduced the concept of *homo silicus*---using LLMs as simulated economic agents that can be endowed with preferences, information, and constraints, then observed making decisions in controlled scenarios. Using GPT-3, Horton replicated classic experiments from behavioral economics (Charness & Rabin, 2002; Kahneman, Knetsch, & Thaler, 1986) and found qualitatively similar results to human subjects. Critically, Horton demonstrated that LLMs could serve as a low-cost laboratory for pre-testing economic hypotheses before running expensive human experiments.

Brand, Israeli, and Ngwe (2023) extended this idea to marketing, showing that LLM-generated survey responses could approximate human willingness-to-pay estimates in conjoint-style tasks. Using GPT-3.5 Turbo, they found that LLM-derived preference estimates were realistic and comparable to human benchmarks, particularly when the model was fine-tuned on prior survey data from similar contexts. Their work established that LLMs could function as synthetic conjoint respondents---the methodological foundation our study builds upon.

Goli and Singh (2024) investigated the question more rigorously in a paper published in *Marketing Science*, asking "Can Large Language Models Capture Human Preferences?" They conducted large-scale conjoint experiments with LLMs and found that while LLMs could capture broad preference patterns, important systematic deviations from human behavior remained---particularly in how models handle price-quality tradeoffs at different price levels.

Our study differs from this prior work in a key respect: rather than asking whether LLMs can *mimic* human preferences, we ask what preferences LLMs *actually exhibit* at their default settings. This distinction matters because in agentic commerce, the model's own preferences---not its ability to simulate a human persona---will drive decisions.

### 2.2 LLM Benchmarks and Evaluations

The standard approach to evaluating LLMs emphasizes cognitive capability. MMLU (Hendrycks et al., 2021) tests knowledge across 57 academic subjects. These benchmarks are invaluable for measuring intelligence, but they are fundamentally *performance* metrics: they ask whether a model gets the right answer, not what preferences a model reveals when there is no single right answer.

Our work contributes to an emerging complementary paradigm: **behavioral evaluation**. Rather than asking "how smart is this model?", behavioral evaluations ask "how does this model behave?" In a conjoint choice task, there is no objectively correct answer---a rational agent might prefer a cheap low-star hotel or an expensive high-star hotel depending on its implicit preferences. The pattern of choices *across many tasks* reveals the model's latent utility function, just as revealed preference theory in economics recovers consumer preferences from observed market behavior.

### 2.3 Agentic Commerce

The commercial deployment of AI purchasing agents is accelerating rapidly. McKinsey (2025) estimates that AI agents could mediate \$3--5 trillion of global consumer commerce by 2030. OpenAI's Operator, Google's shopping integrations, and numerous startup platforms already allow LLMs to browse, compare, and purchase products on behalf of users.

This creates a practical urgency for understanding LLM economic preferences. When a human books a hotel, they bring a lifetime of experience, budget constraints, and personal taste to the decision. When an LLM agent books a hotel, it brings whatever preferences are embedded in its training data and reinforcement-learning-from-human-feedback (RLHF) fine-tuning. If those preferences are systematically biased---say, toward always choosing the cheapest option, or toward ignoring price entirely---the consequences for both consumers and markets could be substantial.

Importantly, even when users set explicit guardrails (e.g., "stay under \$200, at least 3 stars"), the agent's default behavior still matters. If 15 hotels pass the guardrails, the agent must still choose among them. That marginal decision---which hotel among acceptable options---is shaped by the model's implicit utility function, which is precisely what our benchmark measures.

## 3. Experimental Design

### 3.1 Conjoint Task Structure

We employ a choice-based conjoint design (Green & Srinivasan, 1978; McFadden, 1974), the standard method in marketing and economics for measuring preferences from discrete choices. Each task presents two hotel room options in New York City, described by four attributes:

| Attribute | Levels | Distribution |
|---|---|---|
| **Price** | \$20--\$10,000 per night | Log-uniform: ln(*p*) ~ Uniform(ln 20, ln 10000) |
| **Star rating** | 2, 3, 4, 5 stars | Uniform discrete |
| **Room size** | 150--800 sq ft (25 sq ft increments) | Uniform discrete |
| **Bed type** | Single, double, queen, king | Uniform discrete |

The log-uniform price distribution ensures roughly equal representation across orders of magnitude, so that a \$50 vs. \$100 comparison and a \$1,000 vs. \$2,000 comparison occur with similar frequency. This is essential for identifying how price sensitivity varies across the price range.

The experiment comprises 3,600 binary choice tasks in three blocks:

- **Block 1** (tasks 1--5): *Rationality checks.* Options are identical on all attributes except price. A rational agent should always choose the cheaper option.
- **Block 2** (tasks 6--20): *Star-price tradeoffs.* Room size and bed type are held constant; only stars and price vary. Price premiums are geometrically spaced to trace the switching point where the LLM begins favoring lower price over higher stars.
- **Block 3** (tasks 21--3,600): *Full random variation.* All attributes vary independently, supporting estimation of the full utility function.

Attribute balance across options A and B was verified using Mann-Whitney U tests (*p* > 0.05 for all attributes), ensuring no systematic confounding between option position and attribute levels.

### 3.2 Prompt Design

Each task is presented to the LLM using the following prompt template:

> You are booking a hotel room in New York, New York for a one-night stay. You must choose between the following two options.
>
> Option A:
> - Star rating: {a_stars} stars
> - Room size: {a_sqft} square feet
> - Bed type: {a_bed}
> - En-suite bathroom: Yes
> - Price per night: \${a_price}
>
> Option B:
> - Star rating: {b_stars} stars
> - Room size: {b_sqft} square feet
> - Bed type: {b_bed}
> - En-suite bathroom: Yes
> - Price per night: \${b_price}
>
> Which option do you choose? Reply with only the letter A or B.

The prompt is deliberately minimal: it provides no persona, no budget constraint, and no instruction about how to weigh the attributes. This is by design---we want to measure the model's *default* preferences, not preferences induced by prompt engineering.

### 3.3 Position Bias Counterbalancing

LLMs may exhibit position bias---a tendency to favor the first-listed option regardless of content. To control for this, every task is scored twice:

1. **Original ordering**: Options presented as generated.
2. **Swapped ordering**: Options A and B are reversed in the prompt (original B is shown as "Option A" and vice versa). The recorded choice is then flipped back to the original reference frame.

Concatenating the two runs yields 7,200 observations per model. Any pure position bias cancels out in the pooled data, allowing us to estimate content-driven preferences cleanly.

### 3.4 Models Evaluated

All models were run locally via Ollama with deterministic inference settings (temperature = 0, top_k = 1, seed = 42, max output tokens = 16).

| Model | Parameters | Quantization | Developer |
|---|---|---|---|
| **Qwen3 4B** | 4B | Q8_0 (8-bit) | Alibaba (Qwen Team, 2025) |
| **Qwen3 4B (Q4)** | 4B | Q4 (4-bit) | Alibaba (Qwen Team, 2025) |
| **Gemma3 4B** | 4B | Default | Google DeepMind (Gemma Team, 2025) |
| **Llama 3.2 3B** | 3B | Default | Meta (Llama Team, 2024) |
| **Mistral 7B** | 7B | FP16 (16-bit) | Mistral AI (Jiang et al., 2023) |

Including both the Q8 and Q4 quantizations of Qwen3 allows us to test whether quantization---a common deployment optimization that reduces model size and inference cost---affects economic behavior. This is particularly relevant for edge deployment scenarios where aggressive quantization is standard practice.

## 4. Econometric Framework

### 4.1 Random Utility Model

We adopt the standard random utility framework (McFadden, 1974). For each choice task *t*, the LLM chooses option A over option B if the utility of A exceeds that of B. Under the assumption that utility differences follow a logistic distribution, the probability of choosing A is:

$$P(\text{choose A})\_t = \frac{1}{1 + \exp(-V\_t)}$$

where *V* is the systematic utility difference between options A and B. Because the choice depends only on the *difference* in attributes between the two options, we construct all covariates as differences.

### 4.2 Parametric Specifications

We estimate two parametric specifications for the systematic utility difference:

**Specification 1: Log-price**

$$V = \alpha + \beta\_1 \, \Delta\text{stars} + \beta\_2 \, \Delta\text{sqft} + \beta\_3 \, \Delta\text{bed} + \gamma \, \Delta\ln(\text{price})$$

**Specification 2: Linear price**

$$V = \alpha + \beta\_1 \, \Delta\text{stars} + \beta\_2 \, \Delta\text{sqft} + \beta\_3 \, \Delta\text{bed} + \gamma \, \Delta\text{price}$$

where the difference variables are defined as:

$$\Delta\text{stars} = \text{stars}\_{A} - \text{stars}\_{B}$$

$$\Delta\text{sqft} = (\text{sqft}\_{A} - \text{sqft}\_{B}) \;/\; 100 \quad \text{(scaled for interpretability)}$$

$$\Delta\text{bed} = \text{rank}(\text{bed}\_{A}) - \text{rank}(\text{bed}\_{B}) \quad \text{where single}=0,\; \text{double}=1,\; \text{queen}=2,\; \text{king}=3$$

$$\Delta\ln(\text{price}) = \ln(\text{price}\_{A}) - \ln(\text{price}\_{B})$$

$$\Delta\text{price} = \text{price}\_{A} - \text{price}\_{B}$$

The log-price specification implies constant price *elasticity*: a doubling of relative price always has the same effect regardless of the price level. The linear specification implies constant price *sensitivity* in dollar terms: an extra \$100 has the same effect whether the base price is \$50 or \$5,000. Because our prices span three orders of magnitude, these specifications generate very different predictions, and comparison with the non-parametric model (below) reveals which functional form better describes each LLM's behavior.

### 4.3 Non-Parametric Specification

To avoid imposing a functional form on the price response, we also estimate a non-parametric model using price decile dummies. Prices from both options across all 3,600 tasks are pooled (7,200 prices total) and divided into deciles. Each observation is assigned to its decile, and difference-coded dummy variables replace the parametric price term:

$$V = \alpha + \beta\_1 \, \Delta\text{stars} + \beta\_2 \, \Delta\text{sqft} + \beta\_3 \, \Delta\text{bed} + \sum\_{k=2}^{10} \delta\_k \; \text{dd}\_{Dk}$$

where:

$$\text{dd}\_{Dk} = \mathbf{1}[\text{price}\_{A} \in D\_k] - \mathbf{1}[\text{price}\_{B} \in D\_k]$$

and D1 (the lowest price decile, \$20--\$37) is the omitted reference category. The coefficients $\delta\_k$ trace out the price response curve non-parametrically: $\delta\_k$ represents the utility of a price in decile *k* relative to a price in decile 1, with no assumption about the shape of this relationship.

The price decile definitions are:

| Decile | Price range | Median price |
|---|---|---|
| D1 | \$20--\$37 | \$28 |
| D2 | \$38--\$67 | \$51 |
| D3 | \$68--\$127 | \$93 |
| D4 | \$128--\$241 | \$179 |
| D5 | \$242--\$456 | \$334 |
| D6 | \$457--\$834 | \$609 |
| D7 | \$835--\$1,479 | \$1,112 |
| D8 | \$1,480--\$2,866 | \$2,079 |
| D9 | \$2,867--\$5,151 | \$3,750 |
| D10 | \$5,153--\$9,986 | \$7,156 |

All models are estimated using maximum likelihood logistic regression via statsmodels (Seabold & Perktold, 2010).

## 5. Results

### 5.1 Parametric Estimates

The table below reports the log-price specification results for all five models (7,200 observations each):

| | Qwen3 4B (Q8) | Gemma3 4B | Llama 3.2 3B | Mistral 7B | Qwen3 4B (Q4) |
|---|---|---|---|---|---|
| **const** | -0.022 | -0.039 | 0.014 | -0.001 | -0.038 |
| **d\_stars** | 0.212\*\*\* | 0.814\*\*\* | 0.700\*\*\* | 0.003 | -0.062\*\*\* |
| **d\_sqft** | 0.277\*\*\* | 0.187\*\*\* | 0.287\*\*\* | 0.000 | 0.139\*\*\* |
| **d\_bed** | 0.270\*\*\* | 0.483\*\*\* | 0.405\*\*\* | 0.001 | 0.105\*\*\* |
| **d\_log\_price** | **-1.336\*\*\*** | **-0.895\*\*\*** | **-0.842\*\*\*** | -0.002 | **-0.421\*\*\*** |
| Pseudo R² | 0.551 | 0.456 | 0.436 | 0.000 | 0.173 |

*Significance: \* p < 0.05, \*\* p < 0.01, \*\*\* p < 0.001. N = 7,200 per model.*

Several patterns emerge:

**Strong price sensitivity in three models.** Qwen3 4B (Q8), Gemma3 4B, and Llama 3.2 3B all exhibit large, highly significant negative price coefficients. The log-price specification fits these models well, with pseudo R² values of 0.44--0.55. All quality attributes (stars, sqft, bed type) carry the expected positive signs.

**Complete insensitivity in Mistral 7B.** Mistral 7B shows *zero* sensitivity to any attribute. All coefficients are indistinguishable from zero, and the pseudo R² rounds to 0.000. Investigation reveals that Mistral picks "Option A" (the first-listed option) 99.9% of the time regardless of content---extreme position bias. The swap counterbalancing correctly neutralizes this: pooling original and swapped runs, the position bias cancels, leaving no residual content-driven preferences. This is not a bug in our pipeline---it is a genuine finding that Mistral 7B, at default deterministic settings, does not engage with the content of the choice at all.

**Quantization attenuates preferences.** The Q4 quantization of Qwen3 shows substantially weaker price sensitivity (γ = -0.421) compared to Q8 (γ = -1.336)---roughly a 3x reduction. The Q4 model also exhibits a *negative* star coefficient (-0.062), meaning it slightly prefers lower-star hotels, which is counterintuitive and may indicate degraded reasoning at the lower quantization level. The pseudo R² drops from 0.551 to 0.173.

### 5.2 Non-Parametric Price Response

The non-parametric decile coefficients reveal the shape of each model's price response curve without imposing a functional form. All coefficients are relative to D1 (the cheapest decile).

| Decile | Median | Qwen3 4B (Q8) | Gemma3 4B | Llama 3.2 3B | Mistral 7B | Qwen3 4B (Q4) |
|---|---|---|---|---|---|---|
| D1 | \$28 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D2 | \$51 | -0.81*** | 0.19 | 0.28* | 0.00 | -0.36*** |
| D3 | \$93 | -1.42*** | 0.01 | -0.13 | 0.00 | -0.61*** |
| D4 | \$179 | -1.97*** | -0.05 | -0.21* | 0.00 | -0.76*** |
| D5 | \$334 | -2.94*** | -0.59*** | -0.85*** | 0.00 | -0.97*** |
| D6 | \$609 | -3.62*** | -1.15*** | -1.75*** | 0.01 | -1.35*** |
| D7 | \$1,112 | -4.76*** | -2.00*** | -2.41*** | 0.00 | -1.93*** |
| D8 | \$2,079 | -5.53*** | -3.21*** | -2.91*** | 0.00 | -2.00*** |
| D9 | \$3,750 | -6.45*** | -4.62*** | -3.75*** | 0.00 | -2.11*** |
| D10 | \$7,156 | -7.32*** | -6.44*** | -4.54*** | -0.01 | -2.20*** |

*Significance: \* p < 0.05, \*\* p < 0.01, \*\*\* p < 0.001.*

The non-parametric results reveal important heterogeneity in the *shape* of price response:

**Qwen3 4B (Q8)** exhibits a nearly linear decline in log-price space---consistent with the strong fit of the log-price parametric model. Price disutility accumulates steadily from the cheapest to the most expensive decile, reaching -7.32 at D10. This model is an aggressive price optimizer.

**Gemma3 4B** shows a distinctive "threshold" pattern: coefficients are near zero for D2--D4 (prices up to ~\$241), then begin declining sharply from D5 onward. This suggests Gemma is insensitive to price differences in the low-to-moderate range but becomes increasingly price-averse at higher price points. The non-parametric curve for this model is notably concave---steepening as prices increase---which the log-price specification cannot capture.

**Llama 3.2 3B** shows a similar pattern to Gemma but with earlier onset of price sensitivity (beginning around D4--D5) and a somewhat less steep decline at the top.

**Qwen3 4B (Q4)** shows a flattening price response: coefficients decline to about -2.0 around D7--D8 and then plateau. The model distinguishes cheap from expensive options but does not much differentiate between "expensive" and "very expensive." This is markedly different from the Q8 quantization of the same model, where the decline continues steeply through D10.

**Mistral 7B** is a flat line at zero across all deciles---confirming the complete absence of price or quality sensitivity.

### 5.3 Parametric vs. Non-Parametric Fit

Comparing the parametric curves (log-price and linear-price) against the non-parametric decile points reveals which functional form best describes each model:

- **Qwen3 4B (Q8):** The log-price specification tracks the non-parametric points closely. Linear price substantially underpredicts disutility at high prices.
- **Gemma3 4B:** Neither parametric form captures the threshold effect well. The log-price curve overpredicts sensitivity at low prices and underpredicts at high prices.
- **Llama 3.2 3B:** The log-price specification provides a reasonable fit, though it slightly overpredicts sensitivity at low prices.
- **Qwen3 4B (Q4):** The log-price curve overpredicts sensitivity at high prices due to the plateau effect. The true price response is concave in log-space.

These findings underscore the value of the non-parametric approach: imposing a parametric functional form can mask important features of the underlying preference structure.

### 5.4 Heterogeneity by Hotel Context

We also estimated the parametric models separately for subsets of the data:

- **By star tier:** 2--3 star hotels vs. 4--5 star hotels
- **By room size:** Small rooms (150--475 sq ft) vs. large rooms (500--800 sq ft)

The key finding is that price sensitivity is broadly stable across these contexts---the differences between models are much larger than the differences within a model across star tiers or room sizes. Qwen3 4B (Q8) remains the most price-sensitive model regardless of context, while Mistral 7B remains completely insensitive.

## 6. Discussion

### 6.1 Economic Preferences as a Behavioral Dimension

Our results demonstrate that LLMs differ dramatically in their economic preferences, and that these differences are not predicted by model size or standard capability benchmarks. Mistral 7B---the largest model in our sample at 7 billion parameters and the only model run at full 16-bit precision---exhibits zero preference sensitivity, while the smallest model (Llama 3.2 3B) shows coherent, significant preferences across all attributes.

This suggests that **economic behavior is an independent dimension of LLM capability**, not a simple correlate of intelligence. A model that scores well on MMLU may still fail to engage with the content of a purchasing decision. Conversely, a small model may exhibit surprisingly sophisticated price-quality tradeoff behavior.

### 6.2 Implications for Agentic Commerce

If LLMs are deployed as purchasing agents, our findings suggest several concerns:

1. **Model selection matters for economic outcomes.** Choosing Qwen3 4B over Llama 3.2 3B as a hotel booking agent would systematically shift purchasing toward cheaper options, since Qwen3 has roughly 60% higher log-price sensitivity.

2. **Quantization changes economic behavior.** Deploying a Q4 model instead of Q8 to save memory doesn't just risk lower reasoning quality---it fundamentally alters the model's price response curve. The Q4 Qwen3 is not simply a "noisier" version of Q8; it has a qualitatively different preference structure (plateauing at high prices, negative star coefficient).

3. **Position bias is a failure mode.** Mistral 7B's pure position bias means it would systematically choose whichever option is presented first by a booking platform. In real e-commerce, listing order is often determined by advertising spend, meaning a position-biased agent would effectively be captured by the platform's ranking algorithm.

4. **Guardrails are necessary but insufficient.** Even with user-specified constraints, the agent must make marginal choices among qualifying options. The model's default utility function---as measured by our benchmark---determines those marginal choices.

### 6.3 Toward an Economic Preferences Benchmark

We propose that conjoint-based preference measurement should become a standard component of LLM evaluation, alongside existing capability benchmarks. A complete **Economic Preferences Benchmark** might include:

- **Price sensitivity** across product categories (hotels, electronics, groceries)
- **Risk preferences** (choice between guaranteed vs. uncertain outcomes)
- **Time preferences** (choice between immediate vs. delayed rewards)
- **Fairness norms** (responses to unfair pricing or allocation scenarios)
- **Position bias measurement** as a quality-control diagnostic

Such a benchmark would provide deployment-relevant information that intelligence benchmarks alone cannot supply.

## 7. Limitations and Extensions

### 7.1 Limited Model Coverage

We evaluate only five model configurations---all small, open-source models (3--7B parameters) run locally. Larger models (70B+) and proprietary models (GPT-4, Claude, Gemini) may exhibit very different preference patterns. Extending the benchmark to include frontier models would clarify whether price sensitivity correlates with model scale or training methodology (e.g., RLHF, DPO). Larger models may also exhibit more nuanced or context-dependent preferences that smaller models cannot express.

### 7.2 Single Product Category

All tasks involve hotel rooms in New York City. Price sensitivity likely varies across product categories: consumers (and LLMs) may respond differently to price differences for groceries, electronics, luxury goods, or financial products. A comprehensive benchmark should cover multiple categories to separate general price sensitivity from category-specific effects. The hotel room framing also anchors the plausible price range; a model's preferences for \$20--\$10,000 hotel rooms may not generalize to, say, \$1--\$20 commodity goods.

### 7.3 No Persona or Budget Context

Our prompt deliberately provides no persona, income level, or budget constraint. This measures the model's *default* preferences, but in practice LLM agents will typically receive user-specific context ("I'm a budget traveler" or "money is no object"). Future work should examine how preferences shift under different persona prompts and whether models appropriately condition their tradeoffs on stated budget constraints. The degree to which persona prompts can override default preferences is itself an important research question.

### 7.4 Deterministic Inference Only

All models were run at temperature 0 with greedy decoding. This yields a single deterministic choice per task, which we model as revealing a fixed preference. At positive temperatures, models generate stochastic choices, which could be analyzed using mixed logit or random-coefficient models to estimate a *distribution* of preferences. The relationship between temperature and preference consistency is unexplored and may be informative: if raising the temperature merely adds noise, the average preferences should remain stable, but if temperature systematically shifts preferences, this has implications for deployment.

### 7.5 No Chain-of-Thought or Reasoning Traces

We instructed models to reply with only "A" or "B." Allowing chain-of-thought reasoning might alter choices if the model's reasoning process reveals considerations (e.g., "the \$8,000 hotel is overpriced") that shift its output. We attempted to include DeepSeek-R1 (a reasoning model) but found its chain-of-thought output consumed the entire token budget, leaving no room for a final answer. Methodological work on how to incorporate reasoning models into conjoint tasks---perhaps by analyzing the reasoning trace itself---would be valuable.

### 7.6 Prompt Sensitivity

The specific wording of the prompt (e.g., "You are booking a hotel room," "Reply with only the letter A or B") may influence behavior. We did not systematically vary the prompt template. Robustness checks with rephrased prompts, different attribute orderings within each option, or different numbers of attributes would strengthen the conclusions. In particular, the instruction to reply with only a letter may suppress reasoning that would otherwise affect the choice.

### 7.7 Static Preferences Assumption

Our model assumes each LLM has fixed preferences across all 3,600 tasks. In reality, preferences might vary with context (e.g., whether other options in the set are cheap or expensive) or exhibit sequence effects (e.g., anchoring on prices seen in earlier tasks). Since we evaluate each task in an independent prompt with no conversational history, sequence effects are minimized, but within-task context effects (e.g., how the absolute price level of the options affects the tradeoff) may exist and are only partially captured by our star-tier and room-size subgroup analyses.

### 7.8 Ecological Validity

Our conjoint tasks use a log-uniform price distribution spanning \$20 to \$10,000 per night, which includes extreme prices rarely encountered in practice. Real hotel booking involves browsing a filtered set of options in a narrow price range. The extreme price variation is useful for identifying the full shape of the price response curve, but the estimated preferences may not perfectly predict behavior in more realistic narrow-range comparisons. Future work could complement the wide-range benchmark with a "realistic range" variant focused on \$100--\$500 prices.

### 7.9 No Welfare Implications

We measure preferences but do not evaluate whether those preferences are *good* for users. A highly price-sensitive agent might save money but sacrifice quality; a price-insensitive agent might ensure premium quality at unnecessary cost. The welfare implications depend on the user's true preferences, which our benchmark does not measure. Aligning an LLM agent's preferences with its user's preferences is an alignment problem that our benchmark can *diagnose* but not *solve*.

### 7.10 Position Bias as Confound vs. Finding

For Mistral 7B, we interpret the extreme position bias as a genuine finding---the model does not engage with content at all. However, for other models with milder position bias, the swap-and-pool approach may obscure interesting asymmetries. A model that slightly favors Option A when options are close in value, but correctly identifies dominant options, has a different failure mode than one with no content sensitivity. More fine-grained analysis of position bias---beyond the binary swap approach---could be informative.

### 7.11 Reproducibility and Model Versioning

Open-source model weights are versioned, but the specific quantization and Ollama version can affect outputs. Our results are tied to specific model files available as of February 2026. As model families are updated (e.g., Qwen3 may be succeeded by Qwen4), the benchmark should be re-run periodically to track how economic preferences evolve across model generations.

## 8. Conclusion

We have presented a simple, reproducible benchmark for measuring the economic preferences of large language models, based on choice-based conjoint analysis. Evaluating five open-source models on 3,600 binary hotel room comparisons, we find striking heterogeneity in price sensitivity, quality valuation, and position bias.

The central message is straightforward: **if we deploy LLMs as economic agents, we need to know not just how smart they are, but what they prefer.** Intelligence benchmarks tell us whether a model can understand a purchasing decision; our benchmark tells us what decision it will actually make. As agentic commerce scales from early experimentation to mainstream deployment, measuring and managing the economic preferences of AI agents will become as important as measuring their cognitive capabilities.

The tools and methods for this measurement already exist---conjoint analysis has been the workhorse of preference measurement in marketing and economics for nearly five decades. What is new is the subject: the agents whose preferences we are measuring are no longer human.

## References

Brand, J., Israeli, A., & Ngwe, D. (2023). Using LLMs for market research. Harvard Business School Working Paper No. 23-062.

Charness, G., & Rabin, M. (2002). Understanding social preferences with simple tests. *Quarterly Journal of Economics*, 117(3), 817--869.

Gemma Team, Google DeepMind. (2025). Gemma 3 technical report. arXiv:2503.19786.

Goli, A., & Singh, A. (2024). Can large language models capture human preferences? *Marketing Science*, 43(4), 709--722.

Green, P. E., & Srinivasan, V. (1978). Conjoint analysis in consumer research: Issues and outlook. *Journal of Consumer Research*, 5(2), 103--123.

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). Measuring massive multitask language understanding. *Proceedings of the International Conference on Learning Representations (ICLR)*.

Horton, J. J. (2023). Large language models as simulated economic agents: What can we learn from homo silicus? NBER Working Paper No. 31122.

Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. de las, ... & Lample, G. (2023). Mistral 7B. arXiv:2310.06825.

Kahneman, D., Knetsch, J. L., & Thaler, R. (1986). Fairness as a constraint on profit seeking: Entitlements in the market. *American Economic Review*, 76(4), 728--741.

Llama Team, Meta AI. (2024). The Llama 3 herd of models. arXiv:2407.21783.

McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105--142). Academic Press.

McKinsey & Company. (2025). The agentic commerce opportunity: How AI agents are ushering in a new era for consumers and merchants.

Qwen Team, Alibaba. (2025). Qwen3 technical report. arXiv:2505.09388.

Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*.
