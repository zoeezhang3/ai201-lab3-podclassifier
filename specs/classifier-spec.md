# Classifier Spec — Pod Classifier

Complete this spec **before** writing any code for Milestone 2.

Use Plan or Ask mode to think through each blank field. When you're done,
your answers here become the blueprint for `build_few_shot_prompt()` and
`classify_episode()` in `classifier.py`.

---

## build_few_shot_prompt(labeled_examples, description)


### What it does
Constructs a prompt string for the LLM that includes the task instructions,
all labeled training examples, and the new episode description to classify.

### Inputs

| Parameter | Type | Description |
|---|---|---|
| `labeled_examples` | `list[dict]` | Each dict has `"title"`, `"description"`, `"label"` (and others). These are the examples you labeled in Milestone 1. |
| `description` | `str` | The episode description to classify. |

### Output

| Return value | Type | Description |
|---|---|---|
| prompt | `str` | A complete prompt string ready to send to the LLM. |

---

### Spec fields — fill these in before writing code

**Task instruction (what should the LLM know about the task?):**

```
You are classifying podcast episodes by their format. Classify the episode
into exactly one of these four labels:

- interview: a conversation between a host and one or more guests
- solo: a single host speaking from memory, experience, or opinion — no guests,
  no assembled external sources
- panel: multiple guests with roughly equal speaking time, often debating or
  discussing a topic together
- narrative: a story assembled from external sources — interviews, archival
  audio, reporting — with a clear narrative arc

Return only the label and your reasoning. Do not explain the taxonomy.
```

---

**How should labeled examples be formatted in the prompt?**

```
Each example should include the episode title, a brief excerpt or the full
description, and the correct label. Separate examples with a blank line or
a delimiter like "---". Include all fields that help the model see why the
label was applied — title and description are both useful; other fields
(like episode ID) are not needed.
```

---

**Example block sketch (write one concrete example):**

```
Title: {title}
Description: {description}
Label: {label}
```

---

**How should the new episode (to be classified) be presented?**

```
Present it in the same format as the labeled examples, but omit the Label
line and replace it with an instruction to classify. For example:

Title: {title}
Description: {description}
Label: ?

Then add a line like: "Classify the episode above. Return your answer in
the format below:" followed by the output format you chose.
```

---

**What output format should you request from the LLM?**

```
Request a two-line, key-prefixed format with the reasoning FIRST and the
label LAST:

  Reasoning: <one or two sentences explaining the choice>
  Label: <one of: interview, solo, panel, narrative>

Why this format:
- Reasoning before the label lets the model "think" before committing, which
  improves accuracy on borderline episodes. (Putting the label first turns the
  reasoning into post-hoc justification.)
- The "Label:" prefix makes the label findable no matter where it lands — I
  scan for the line starting with "Label:" rather than relying on position.
- Plain text is far more robust to parse than JSON for a lab: no broken parses
  from stray quotes, trailing commas, or ```json fences. The tradeoff is I must
  validate the label against VALID_LABELS myself (JSON/structured-output could
  enforce the enum, but isn't worth the brittleness here).

Instruct the model to output ONLY these two lines and nothing else.
```

---

**Edge cases to handle in the prompt:**

```
- Empty labeled_examples: skip the examples section entirely (don't emit an
  empty "Examples:" header). The prompt becomes zero-shot — the task
  instruction plus the four label definitions still let the model classify.
- Very short / vague description: keep the same format and let the model decide
  from whatever signal exists; the reasoning line will reflect low confidence.
  Do NOT crash or special-case — the validation step downstream catches any
  off-taxonomy answer and maps it to "unknown".
- Always include the four label definitions in the instruction so the model is
  grounded even with few or no examples.
```

---

## classify_episode(description, labeled_examples)

### What it does
Classifies a single podcast episode description using the few-shot LLM classifier.
Returns a dict with a label and reasoning.

### Inputs

| Parameter | Type | Description |
|---|---|---|
| `description` | `str` | The episode description to classify. |
| `labeled_examples` | `list[dict]` | Labeled training examples from `load_labeled_examples()`. |

### Output

| Return value | Type | Description |
|---|---|---|
| result | `dict` | Must have keys `"label"` and `"reasoning"`. `"label"` must be one of `VALID_LABELS` or `"unknown"`. |

---

### Spec fields — fill these in before writing code

**Step 1 — Build the prompt:**

```
Call build_few_shot_prompt(labeled_examples, description) and store the
returned string in a variable (e.g., prompt). Pass through both arguments
exactly as received — no modification needed before calling.
```

---

**Step 2 — Send to the LLM:**

```
Call _client.chat.completions.create() with:
  - model: the model name from config (LLM_MODEL)
  - messages: a list with one dict — {"role": "user", "content": prompt}
    (system-design.md shows an optional system message too — either shape works)
  - max_tokens: a reasonable limit (e.g., 200–300) to keep responses concise

Extract the response text from:
  response.choices[0].message.content
```

---

**Step 3 — Parse the response:**

```
Given the two-line "Reasoning: ... / Label: ..." format:

1. Split the response text into lines (text.splitlines()).
2. Find the line that starts with "Label:" (case-insensitive). Take the part
   after the colon, .strip(), and .lower() it -> raw_label.
3. Find the line that starts with "Reasoning:" similarly -> reasoning string
   (everything after the colon, stripped). If absent, fall back to the full
   response text so we never lose the explanation.
4. Be lenient: strip surrounding punctuation/markdown (e.g. "**", quotes,
   trailing ".") from raw_label before validating.

Pseudocode:
  label = "unknown"
  reasoning = text.strip()
  for line in text.splitlines():
      low = line.strip().lower()
      if low.startswith("label:"):
          label = line.split(":", 1)[1].strip().strip("*\"'. ").lower()
      elif low.startswith("reasoning:"):
          reasoning = line.split(":", 1)[1].strip()
```

---

**Step 4 — Validate the label:**

```
After parsing, check `if label not in VALID_LABELS:` and set label = "unknown".
This guards against typos, capitalized/pluralized variants that survived
cleanup, extra commentary on the label line, or a label the model invented.
"unknown" is a valid evaluate.py outcome (counts as wrong) — better than
crashing or silently returning a bogus class. The reasoning is still returned
so I can inspect what went wrong.
```

---

**Step 5 — Handle errors gracefully:**

```
Wrap the LLM call + parsing in a try/except. Things that can fail:
- Network / API errors, rate limits, timeouts from _client.chat...create()
- Empty or None response content
- Response that has no parseable "Label:" line (parsing yields "unknown")

On any exception, return a well-formed dict so the eval loop keeps going:
  {"label": "unknown", "reasoning": f"Error: {e}"}

Key principle: classify_episode must ALWAYS return a dict with "label" and
"reasoning" keys, never raise. One bad call out of 20 should cost one wrong
answer, not abort the whole evaluation run.
```

---

### Return value structure

```python
{
    "label": str,      # one of VALID_LABELS, or "unknown" if invalid/error
    "reasoning": str,  # brief explanation from the LLM
}
```

---

## Notes on label quality

The classifier is only as good as your labels. If your training examples have
inconsistent or ambiguous labels, the LLM will learn the wrong pattern.

Before implementing the classifier, re-read `data/taxonomy.md` and double-check
any labels you're unsure about. Annotation quality is part of the lab.

---

## Implementation Notes

*Fill this in after implementing and testing both functions.*

**Test: what does the raw LLM response look like for one episode?**

```
Episode tested: [title]
Raw response text: [paste it here]
```

**How did you parse the label out of the response?**

```
[describe the string operations — strip, split, lower, etc.]
```

**Did any episodes return `"unknown"`? If so, why?**

```
[yes / no — if yes, what did the raw response look like?]
```

**One thing about the output format that surprised you:**

```
[your answer here]
```
