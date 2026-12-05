
# Data Cleaning Documentation

## Subscribers
- Removed duplicate rows.
- Standardized city names and whitespace.
- Standardized auto_renew values to Yes/No.
- Replaced ages outside 10-100 with missing values.
- Removed recharge records belonging to unknown subscribers.

## Recharges
- Removed duplicate rows.
- Standardized status values to lowercase.
- Converted amount_inr to numeric.
- Rebuilt invalid recharge amounts using subscriber monthly_recharge_inr.
- Total amounts rebuilt: 364
- Parsed recharge_date into datetime format.

## Status Counts
- Success: 11442
- Failed: 1422
- Pending: 121

## Financial Validation
- Total successful recharge amount: INR 6,457,573

## Plans
- Copied unchanged.

## Output Files
- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv


##Churn Prediction: Problem Framing

### 1. Problem Framing

- Identify subscribers likely to cancel in April 2026 so that the retention desk can take preventive action.
- The retention desk prioritises high-risk subscribers for proactive calls, messages and retention offers. Lower-risk subscribers continue with regular service.
- The exact target column is `churned`, derived from `next_cycle_recharge_inr`.
- The target column is a Binary categorical target with two classes: 0 = Stay and 1 = Churn. It is stored using integer values.
- Wrong prediction costs False Negative: INR 1,200 due to lost revenue. A subscriber is actually going to cancel, but the model fails to identify them. The business loses ₹1,200.
 False Positive: INR 300 due to an unnecessary retention offer. A subscriber would have stayed, but the model incorrectly identifies them as likely to cancel and gives them a retention offer. The business spends ₹300 unnecessarily.


### 2. Target Definition

The target column `churned` is derived from `next_cycle_recharge_inr`.

- Missing `next_cycle_recharge_inr` = Churn (1).
- Available `next_cycle_recharge_inr` = Stay (0).

### 3. Class Balance

| Class | Meaning | Subscribers | Percentage |
|---|---|---:|---:|
| 0 | Stay | 1,886 | 78.58% |
| 1 | Churn | 514 | 21.42% |
| **Total** | | **2,400** | **100%** |

The dataset contains 514 churned subscribers out of 2,400 subscribers, giving a churn rate of 21.42%.

This is a binary classification problem with an imbalanced class distribution. The model should pay particular attention to identifying subscribers who are likely to churn because missing them has a higher business cost.


###Part-B
The model with leakage achieves artificially high validation scores 
because it uses information that would not be available at the prediction 
time of March 31, 2026. These columns cannot be used in a deployed model 
because they contain future outcome information, 
so the model without leakage provides a more realistic estimate of actual churn prediction performance.


### Baseline, Simple Models and Overfitting

Overfitting means the model learns the training dataset too closely, including patterns that do not generalise to unseen records. Test data accuracy is less. Variance is high.

The gap between training accuracy and validation performance shows that the decision tree is learning the training data better than it generalises to unseen subscribers. A greedy decision tree overfits because it repeatedly selects the locally best splits to reduce impurity, potentially capturing noise and specific patterns in the training data rather than generalisable churn behaviour.



### Hyperparameter Tuning Using Cross-Validation

StratifiedKFold with 5 splits, shuffle=True and random_state=42 was used with GridSearchCV and scoring="f1". Both hyperparameter searches were conducted using training data only.

**Logistic Regression**

- Hyperparameter: C = [0.01, 0.1, 1, 10, 100].
- Combinations: 5.
- Cross-validation model fits: 25.
- Best parameter: C = 100.
- Best mean CV F1: 0.507.
- CV F1 standard deviation: 0.035.

**Random Forest**

- n_estimators = [50, 100, 150].
- max_depth = [3, 4, 5, 6, 8].
- max_features = [3, 4, 5].
- Total combinations: 45.
- Cross-validation model fits: 225.
- Best parameters: max_depth = 8, max_features = 5, n_estimators = 100.
- Best mean CV F1: 0.434.
- CV F1 standard deviation: 0.060.

Logistic Regression is more consistent across folds because its standard deviation (0.035) is lower than Random Forest's (0.060). Lower fold-to-fold variation indicates more stable model performance across different training and validation partitions.
After performing Stratified K-Fold, Logistic Regression is more consistent across folds because its standard deviation (0.035) is lower than Random Forest's (0.060). Lower standard deviation means more stable.

Logistic Regression has a higher mean F1 (0.507 versus 0.434).



**Model Selection and Justification**

Random Forest model achieved a lower validation cost of INR 53,100 with threshold 0.3 compared with INR 56,400 for Logistic Regression with threshold 0.2. Although Logistic Regression is easier to explain to the retention desk through its coefficients, Random Forest can capture more complex relationships between customer characteristics and churn behaviour. Its lower validation cost makes it the preferred model under the specified business cost function, despite its greater complexity. On the test set, Random Forest also satisfies all three acceptance criteria, achieving a recall of 0.718, an F1 score of 0.609 and a total cost of INR 54,600.




## Model Training, Data Leakage Prevention and Scoring

### 1. Dataset Splitting

The complete dataset contains 2,400 subscribers. The data was divided using stratified train-test splitting with `random_state=42`.

The splitting procedure was:

1. First, 20% of the complete dataset (480 subscribers) was reserved as the final test set.
2. The remaining 80% (1,920 subscribers) was divided into training and validation sets.
3. From the remaining data, 75% (1,440 subscribers) was used for training and 25% (480 subscribers) was used for validation.

Final distribution:

| Dataset | Number of subscribers |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |
| Total | 2,400 |

### 2. Prevention of Data Leakage

All preprocessing operations were fitted using training data only.

- Numerical missing values were handled using median imputation.
- Numerical features were standardized using StandardScaler.
- Categorical missing values were handled using most-frequent imputation.
- Categorical features were transformed using OneHotEncoder.

The fitted preprocessing pipeline was applied to validation and test data using `transform()` without fitting or learning new preprocessing parameters from those datasets.

No imputer, scaler or encoder was fitted or refitted using test rows.

### 3. Model Training and Hyperparameter Tuning

Logistic Regression and Random Forest pipelines were trained using the training dataset.

Stratified 5-fold cross-validation and GridSearchCV were used for hyperparameter tuning. The preprocessing steps were included inside each pipeline so that they were fitted within the training folds.

The best models were selected using cross-validation F1 scores.

### 4. Validation and Threshold Selection

The validation dataset was used to:

- Evaluate the tuned models.
- Calculate churn probabilities using `predict_proba()`.
- Search thresholds from 0.10 to 0.90 in increments of 0.05.
- Select the minimum-cost threshold for each model.
- Select the final model based on validation cost.

The test dataset was not used for model selection or threshold selection.

### 5. Final Test Evaluation

The test dataset was used only after the models and alert thresholds had been selected.

Both models were evaluated on the test dataset using the fixed validation-selected thresholds. Final performance was reported using the confusion matrix, precision, recall, F1 score and business cost.

The selected trained pipeline was saved as `outputs/churn_model.joblib`, reloaded using Joblib, and checked to confirm that it reproduced the original test predictions exactly.

### 6. Test Scoring Output

The file `outputs/test_scores.csv` contains one row per test subscriber and the following columns:

- `subscriber_id`
- `churn_probability`
- `churned` (predicted churn label using the selected threshold)

The output contains 480 unique test subscribers.


### Segmentation
K=8 has lower inertia because increasing the number of clusters creates smaller, more closely grouped clusters, reducing the within-cluster sum of squared distances. 
K=2 has the best silhouette score(0.420) here because its two broad groups have the strongest average separation and cohesion. 
However, inertia naturally favours larger K values, while the best silhouette score may favour an overly broad segmentation, so we consider the elbow, silhouette scores and business interpretability together.

As K increases, inertia decreases. However, the improvement becomes smaller as we add more clusters. The elbow is around K=3 because the largest initial improvement occurs when moving from K=2 to K=3.


Linear Regression coefficients can change significantly when the training sample changes because highly correlated features compete to explain similar information. Ridge regression reduces this instability through L2 regularisation, producing more stable coefficients across different samples.


### Revenue-at-risk
This list is built from test-set subscribers whose outcomes are already known, so it illustrates the revenue-at-risk prioritisation method and is not a forward-looking evaluation.

# Reliable LLM client

## 1. Files and setup

Keep `llm_client.py` in the same project folder as the assignment-provided
`mock_llm.py` file. The mock module is supplied by the assignment; do not replace
it with a real network service.

```text
project/
├── mock_llm.py
├── llm_client.py
└── README.md
```

Install the HTTP client dependency:

```bash
python -m pip install requests
```

The client uses mock mode by default. No real API call is made during the
examples below.

## 2. `llm_client.py` behavior

`call_llm(messages, temperature=0.0, max_tokens=300)` sends this payload:

```python
{
    "model": "openai/gpt-4o-mini",
    "messages": messages,
    "temperature": temperature,
    "max_tokens": max_tokens,
}
```

It sends an `Authorization: Bearer ...` header and
`Content-Type: application/json`. In the default mock mode it calls
`mock_llm.post(mock_llm.URL, headers=headers, json=payload)`. It returns only
`choices[0].message.content` after HTTP 200.

HTTP 429 is retried up to three times. The waits before the retries are
`0.05`, `0.10`, and `0.20` seconds. HTTP 400, 401, and 404 fail immediately;
other non-200 statuses also fail without retrying. If `finish_reason` is
`"length"`, the client emits a `RuntimeWarning` because the answer may have
been cut off by the token limit.

## 3. Experiment (a): 401 when Authorization is missing, 404 for a wrong URL

Run this in a Python file or notebook from the project folder:

```python
import os
import mock_llm

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
    "temperature": 0.0,
    "max_tokens": 300,
}

mock_key = os.getenv("MOCK_LLM_API_KEY", "mock-key")
valid_headers = {
    "Authorization": f"Bearer {mock_key}",
    "Content-Type": "application/json",
}

# No Authorization header: expect HTTP 401.
mock_llm.reset()
no_auth_headers = {"Content-Type": "application/json"}
response_401 = mock_llm.post(
    mock_llm.URL,
    headers=no_auth_headers,
    json=payload,
)
print(response_401.status_code)  # Expected: 401

# Correct Authorization header but a wrong URL: expect HTTP 404.
mock_llm.reset()
response_404 = mock_llm.post(
    mock_llm.URL + "/wrong-path",
    headers=valid_headers,
    json=payload,
)
print(response_404.status_code)  # Expected: 404
```

## 4. Experiment (b): `max_tokens=3` produces `finish_reason="length"`

First, inspect the mock response's `finish_reason` directly. Then call the
client to confirm it reports the truncation warning while returning the text.

```python
import os
import warnings
import mock_llm
from llm_client import call_llm

short_payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Explain braking systems."}],
    "temperature": 0.0,
    "max_tokens": 3,
}

mock_llm.reset()
raw_response = mock_llm.post(
    mock_llm.URL,
    headers={
        "Authorization": f"Bearer {os.getenv('MOCK_LLM_API_KEY', 'mock-key')}",
        "Content-Type": "application/json",
    },
    json=short_payload,
)
print(raw_response.json()["choices"][0]["finish_reason"])  # Expected: length

mock_llm.reset()
with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    answer = call_llm(
        [{"role": "user", "content": "Explain braking systems."}],
        max_tokens=3,
    )

print(answer)
print([str(item.message) for item in caught_warnings])
# Expected warning mentions that max_tokens was reached and text may be incomplete.
```

## 5. Experiment (c): the model has no memory between separate calls

A new call contains only the messages passed to that call. To let the model use
earlier conversation context, include the earlier user and assistant messages in
the same `messages` list.

```python
from llm_client import call_llm
import mock_llm

# No prior context in this request: expected "I do not know your name."
mock_llm.reset()
answer_without_context = call_llm(
    [{"role": "user", "content": "What is my name?"}]
)
print(answer_without_context)

# Include both the earlier user turn and the assistant reply: expected
# "Your name is Asha."
mock_llm.reset()
conversation = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"},
]
answer_with_context = call_llm(conversation)
print(answer_with_context)
```

## 6. Experiment (d): 30 logical calls, 3 rate limits, 33 POST calls total

The wrapper below counts every actual call to `mock_llm.post`, including the
retry requests. It also counts how many of those HTTP responses were 429.

```python
import mock_llm
from llm_client import call_llm

mock_llm.reset()
original_post = mock_llm.post
post_counts = {"total": 0, "rate_limited": 0}


def counting_post(*args, **kwargs):
    """Count mock POST attempts and HTTP 429 responses."""
    response = original_post(*args, **kwargs)
    post_counts["total"] += 1
    if response.status_code == 429:
        post_counts["rate_limited"] += 1
    return response


mock_llm.post = counting_post
try:
    for _ in range(30):
        call_llm([{"role": "user", "content": "Say hello."}])
finally:
    # Restore the original mock function even if a request raises an error.
    mock_llm.post = original_post

print("Logical calls:", 30)
print("POST calls:", post_counts["total"])           # Expected: 33
print("HTTP 429 responses:", post_counts["rate_limited"])  # Expected: 3

assert post_counts["total"] == 33
assert post_counts["rate_limited"] == 3
```

The expected arithmetic is `30` original requests plus `3` retry requests,
which equals `33` calls to `mock_llm.post`. The retry logic should recover each
of the three temporary 429 responses, so all 30 calls to `call_llm` complete.

## 7. Optional live mode (configuration only)

The client remains in mock mode unless `LLM_MODE=live` is set. In live mode it
uses `requests.post` and reads the secret from the `OPENROUTER_API_KEY`
environment variable. The default live URL is
`https://openrouter.ai/api/v1/chat/completions`; an OpenAI-compatible URL can be
overridden with `LLM_URL`.

Windows PowerShell:

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = "your-key"
# Optional custom compatible endpoint:
# $env:LLM_URL = "https://openrouter.ai/api/v1/chat/completions"
```

macOS/Linux shell:

```bash
export LLM_MODE=live
export OPENROUTER_API_KEY="your-key"
# Optional custom compatible endpoint:
# export LLM_URL="https://openrouter.ai/api/v1/chat/completions"
```

Do not put an actual API key in `llm_client.py`, README examples, source control,
or screenshots. The snippets above only show how to set an environment
variable; do not run live mode during the mock-based grading tests.

To return to the assignment's mock mode, set `LLM_MODE=mock` or remove the
`LLM_MODE` environment variable.



# 2. Prompt Design and Few-Shot Ticket Classification

## 2.1 Objective

The objective of this task is to build a support-ticket classification system using prompt engineering and few-shot learning.

The classifier categorizes customer-support tickets into four predefined categories:

- `billing`
- `signal`
- `plan_change`
- `cancellation`

Three different system prompts are evaluated:

1. Weak prompt
2. Strong zero-shot prompt
3. Few-shot prompt

A total of 146 readable tickets from `tickets.csv` are classified. Four tickets containing only `...` are excluded.

The performance of each prompt is measured using:
- Number of valid labels.
- Number of correct predictions.
- Classification accuracy.
- Number of recovered HTTP 429 rate-limit responses.

## 2.2 Project Files

| File | Description |
|---|---|
| `mock_llm.py` | Provides the deterministic offline mock chat API. |
| `llm_client.py` | Contains the reusable `call_llm()` API client. |
| `ticket_classifier.py` | Implements prompt design, LangChain pipeline, classification and evaluation. |
| `tickets.csv` | Contains the original customer-support tickets. |
| `few_shot_examples.csv` | Contains 13 labelled examples for few-shot classification. |
| `outputs/ticket_classification.csv` | Stores zero-shot and few-shot predictions. |

## 2.3 Installation

Install the required LangChain dependency in the Python virtual environment:

```bash
python -m pip install langchain-core
```

Pandas, requests and the other project dependencies are also required.

## 2.4 Dataset Preparation

The original `tickets.csv` contains 150 tickets.

Four tickets containing only `...` are removed before classification.

Therefore:

**Readable tickets = 150 - 4 = 146**

The dataset is filtered using:

```python
readable = tickets.loc[
    tickets["text"].notna()
    & tickets["text"].astype(str).str.strip().ne("...")
].copy()

readable = readable.reset_index(drop=True)
```

The 13 labelled examples are loaded from `few_shot_examples.csv`.

## 2.5 LangChain Classification Architecture

The classification pipeline uses:

```python
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{ticket_text}")
    ]
)

chain = prompt | your_function | StrOutputParser()
```

The pipeline has three stages:

1. `ChatPromptTemplate.from_messages()` creates the system and human messages.
2. `your_function()` receives the prompt value, converts the messages using `.to_messages()`, maps LangChain message types to API roles, and calls `call_llm()`.
3. `StrOutputParser()` converts the model output into plain text.

### Message role mapping

| LangChain message type | API message role |
|---|---|
| `system` | `system` |
| `human` | `user` |
| `ai` | `assistant` |

The custom Python function reuses the existing `llm_client.py` rather than creating another API client.

## 2.6 Prompt Design

### A. Weak Prompt

```python
WEAK_SYSTEM_PROMPT = (
    "TICKET CLASSIFIER. Classify the ticket."
)
```

This prompt provides only a basic classification instruction. It does not explicitly specify the allowed categories or restrict the response to a single label.

Consequently, the mock returns explanatory sentences instead of valid category labels.

### B. Strong Zero-Shot Prompt

```python
STRONG_SYSTEM_PROMPT = """TICKET CLASSIFIER
Role: You are a customer-support ticket classification assistant.
Task: Classify the customer's ticket into the single category that best represents the customer's main issue.
Exactly four allowed labels: billing, signal, plan_change, cancellation.
Respond with only the label.
Do not create, invent, or return any labels other than the four allowed labels."""
```

The strong zero-shot prompt includes:
- A `TICKET CLASSIFIER` marker.
- An explicit classification role.
- A clearly defined classification task.
- Exactly four allowed labels.
- An instruction to respond with only the label.
- A restriction against creating new labels.

No labelled examples are supplied to the zero-shot classifier.

### C. Few-Shot Prompt

The few-shot prompt uses the strong zero-shot instructions together with 13 labelled examples from `few_shot_examples.csv`.

The examples are formatted exactly as expected by the mock:

```text
Ticket: <ticket text>
Label: <category>
```

The example prompt is constructed using:

```python
formatted_examples = "\n\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}"
    for row in examples.itertuples(index=False)
)
```

The formatted examples are appended to the strong system prompt.

This provides the classifier with examples of the expected ticket-to-category mapping.

## 2.7 Mock Reset and Rate-Limit Handling

Before each independent classification run:

```python
mock_llm.reset()
```

This resets the mock API call counter.

The existing `call_llm()` function automatically retries HTTP 429 responses using exponential backoff.

The classification code temporarily wraps `mock_llm.post()` to count:
- Total POST attempts.
- HTTP 429 responses.

The original mock POST function is restored after each run.

Each experiment processes 146 logical tickets and recovers from 18 rate-limited responses.

Therefore:

**Total POST attempts = 146 + 18 = 164 per experiment.**

## 2.8 Classification Results

The following table presents the results obtained from the three prompt experiments.

| Metric | Weak Prompt | Strong Zero-Shot | Few-Shot |
|---|---:|---:|---:|
| Total readable tickets | 146 | 146 | 146 |
| Valid labels | 0 | 146 | 146 |
| Correct predictions | 0 | 123 | 142 |
| Accuracy | 0.00% | 84.25% | 97.26% |
| Recovered HTTP 429 responses | 18 | 18 | 18 |
| Total POST attempts | 164 | 164 | 164 |

### Accuracy Calculation

Accuracy is calculated using:

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Tickets}\times100
\]

**Weak prompt:**

\[
\frac{0}{146}\times100 = 0.00\%
\]

**Strong zero-shot prompt:**

\[
\frac{123}{146}\times100 = 84.25\%
\]

**Few-shot prompt:**

\[
\frac{142}{146}\times100 = 97.26\%
\]

### Results Interpretation

The weak prompt produces explanatory text rather than valid category labels.

The strong zero-shot prompt improves classification by explicitly defining the four allowed labels and constraining the output format.

The few-shot prompt achieves the highest accuracy of 97.26%, demonstrating that providing 13 labelled examples improves classification performance compared with zero-shot prompting.

## 2.9 Misclassified Few-Shot Tickets

The few-shot classifier incorrectly classifies four out of the 146 readable tickets.

| Ticket ID | True Category | Few-Shot Prediction |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

### Common Characteristics

All four incorrectly classified tickets contain two competing intents or category signals.

For example:
- T0041 mentions a completed recharge before requesting a move to the Premium plan.
- T0094 combines a cancellation request with a picture-freezing complaint.
- T0110 and T0136 explicitly reject cancellation while reporting a signal problem.

### Proposed Improvement

First, revise the system prompt to identify the customer's primary requested action, distinguish positive requests from negated intents, and prioritize explicit intent over background context.

Second, add few-shot examples containing two competing categories and establish a tie-breaking rule to select the primary issue.

## 2.10 Chain-of-Thought Prompting

Chain-of-thought prompting is worth its additional token cost when a ticket requires multiple dependent reasoning steps, such as resolving several requests or applying policy constraints.

It is unnecessary here because the classifier chooses among four predefined labels, the 13 demonstrations provide strong classification patterns, and the required output is only one label.

## 2.11 Output CSV Generation

The classification results are saved to:

```text
outputs/ticket_classification.csv
```

The output contains 146 rows and the following four columns:

| Column | Description |
|---|---|
| `ticket_id` | Unique customer-support ticket identifier. |
| `true_category` | Original category assigned to the ticket. |
| `zero_shot` | Prediction generated using the strong zero-shot prompt. |
| `few_shot` | Prediction generated using the few-shot prompt. |

The CSV is generated using:

```python
output = readable[
    ["ticket_id", "true_category"]
].copy()

output["zero_shot"] = zero_shot_predictions
output["few_shot"] = few_shot_predictions

output.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)
```

The weak predictions are used for performance comparison but are not included in the output CSV, as required by the assignment.

## 2.12 Execution

Run the classifier from the activated Python virtual environment:

```powershell
python ticket_classifier.py
```

The program:
1. Reads the two CSV files.
2. Removes the four unreadable tickets.
3. Builds the three prompt configurations.
4. Runs the three classification experiments.
5. Measures valid labels, accuracy and recovered rate limits.
6. Displays the four few-shot misclassifications.
7. Generates `outputs/ticket_classification.csv`.

## 2.13 Final Conclusion

The experiments demonstrate the importance of prompt design in LLM-based classification.

The weak prompt fails to produce valid category labels, while the strong zero-shot prompt achieves 84.25% accuracy through explicit instructions and output constraints.

The few-shot prompt achieves 97.26% accuracy by incorporating 13 labelled examples, correctly classifying 142 out of 146 readable tickets. This demonstrates that carefully selected examples can significantly improve the classification performance of an LLM without requiring model fine-tuning.

1. Four incorrectly classified tickets
You must show all four tickets, including their ticket text, actual category and few-shot prediction.
Ticket ID	Actual category	Few-shot prediction
T0041	plan_change	billing
T0094	cancellation	signal
T0110	signal	cancellation
T0136	signal	cancellation

What they have in common:

Each of the four tickets mentions two intents, which creates ambiguity for the classifier.

Proposed fix — exactly two sentences:
1. Improve the system prompt to identify the customer's primary intent, distinguish positive requests from negated intents, and prioritize the actual requested action over background information.
2. Add more few-shot examples containing two competing intents and introduce a tie-breaking rule to select the customer's primary issue.
2. Chain-of-thought prompting — exactly two sentences
When is it worth the extra token cost?

Chain-of-thought prompting is worthwhile when a ticket requires multiple dependent reasoning steps, such as interpreting several requests or applying multiple policy conditions.

Why is it not needed here?

It is unnecessary here because the classification task has only four predefined labels, 13 labelled examples provide sufficient guidance, and the required output is just one category.

### Chunk
Why semantic retrieval performs better than keyword matching:

Semantic embeddings compare the meaning of the question with the policy text, so they can identify relevant passages even when the user uses different wording or paraphrases. Keyword matching only counts literal shared words, meaning that it can miss relevant passages when the question and policy use different vocabulary.


## Retrieval-Augmented Policy Assistant

### Chunking

| Configuration | Chunk Size | Overlap | Step Size | Chunk Count |
|---|---:|---:|---:|---:|
| Main experiment | 400 | 60 | 340 | 13 |
| Smaller chunks | 200 | 30 | 170 | 25 |

### Embedding

- Model: all-MiniLM-L6-v2
- Backend: SentenceTransformerEmbeddingFunction (PyTorch)
- Distance metric: Cosine
- Similarity calculation: 1 - cosine distance
- Vector database: ChromaDB
- Storage: In-memory

### Retrieval Evaluation

| Metric | Reference Result |
|---|---:|
| Top-3 file accuracy | 12/12 |
| Top-1 file accuracy | 12/12 |
| Keyword baseline accuracy | 9/12 |
| Grounded answers containing expected facts | 12/12 |
| Unanswerable questions receiving fallback | 4/4 |

### Chunk Size Comparison

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Number of chunks | 13 | 25 |
| Correct facts in top 3 | 12/12 | 11/12 |
| Grounded answers containing expected facts | 12/12 | 8/12 |



Semantic embeddings identify the meaning of a question and can retrieve relevant policy passages even when the question uses different wording. Keyword matching only counts shared words, so it can miss relevant information when the policy and question use different vocabulary.

The international roaming question, Is international roaming available on the mobile app?, has the highest unanswerable similarity of 0.3037. It is close to the rejection threshold because its mobile-service and subscription-related meaning overlaps with the policy documents, although no policy actually provides the requested roaming information.



### Retention Copilot Results

| Metric | Actual Result |
|---|---:|
| Total subscribers processed | 15 |
| Valid briefs | 15 |
| High risk | 15 |
| Medium risk | 0 |
| Low risk | 0 |
| Auto-renew setup call | 3 |
| 15% loyalty discount | 6 |
| Free add-on pack | 6 |
| No retention offer | 0 |
| Required policy source compliance | 15/15 |
| JSONL records generated | 15 |



### Overall Capstone project creation:
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.venv\Scripts\Activate.ps1

# 3. Install project dependencies
python -m pip install -r requirements.txt

# 4. Generate input data
python generate_data.py

# 5. Run Part A
python clean_and_analyse.py

# 6. Run Part B
python Churn_prediction.py

# 7. Run Part C
python Churn_Segmentation.py

# 8. Run ticket classification
python ticket_classifier.py

# 9. Run ticket extraction
python ticket_extraction.py

# 10. Run Retrieval-Augmented Policy Assistant
python Retrieval_aug_gen.py

# 11. Run Retention Copilot
python copilot.py