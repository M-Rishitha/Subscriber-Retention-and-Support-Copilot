
"""Compare weak, zero-shot, and few-shot ticket classifiers."""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Literal, Optional, Any

import pandas as pd
import mock_llm

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm_client import call_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

#====================================================
#Step-2: Prompt design and few-shot classification
#====================================================


# --------------------------------------------------
# 1. CONSTANTS AND PROMPTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

#Ticket classification
OUTPUT_PATH = (
    PROJECT_DIR / "outputs" / "ticket_classification.csv"
)

#Ticket extraction
EXTRACTION_OUTPUT_PATH = (
    PROJECT_DIR / "outputs" / "ticket_extractions.jsonl"
)

ALLOWED_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


# Weak prompt
WEAK_SYSTEM_PROMPT = (
    "TICKET CLASSIFIER. Classify the ticket."
)


# Strong zero-shot prompt
STRONG_SYSTEM_PROMPT = """TICKET CLASSIFIER
Role: You are a customer-support ticket classification assistant.
Task: Classify the customer's ticket into the single category that best represents the customer's main issue.
Exactly four allowed labels: billing, signal, plan_change, cancellation.
Respond with only the label.
Do not create, invent, or return any labels other than the four allowed labels."""


# --------------------------------------------------
# 2. LOCATE INPUT FILES
# --------------------------------------------------

def locate_input_file(filename: str) -> Path:
    """Find an input CSV in the project root or data folders."""

    candidates = (
        PROJECT_DIR / filename,
        PROJECT_DIR / "data" / filename,
        PROJECT_DIR / "data" / "raw" / filename,
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = "\n".join(str(path) for path in candidates)

    raise FileNotFoundError(
        f"Could not find {filename}. Searched:\n{searched}"
    )


# --------------------------------------------------
# 3. CUSTOM PYTHON FUNCTION FOR LANGCHAIN
# --------------------------------------------------

def your_function(prompt_value: Any) -> str:
    """
    Convert LangChain messages into API messages
    and call the existing call_llm function.
    """

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    api_messages = []

    for message in prompt_value.to_messages():

        if message.type not in role_mapping:
            raise ValueError(
                f"Unsupported message type: {message.type}"
            )

        api_messages.append(
            {
                "role": role_mapping[message.type],
                "content": message.content,
            }
        )

    return call_llm(
        api_messages,
        temperature=0.0,
        max_tokens=300
    )


# --------------------------------------------------
# 4. BUILD LANGCHAIN CLASSIFIER
# --------------------------------------------------

def build_classifier_chain(system_prompt: str):
    """Create a LangChain classification pipeline."""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket_text}"),
        ]
    )

    chain = (
        prompt
        | your_function
        | StrOutputParser()
    )

    return chain


# --------------------------------------------------
# 5. BUILD FEW-SHOT PROMPT USING 13 EXAMPLES
# --------------------------------------------------

def build_few_shot_prompt(examples: pd.DataFrame) -> str:
    """Format the 13 examples exactly as required by mock_llm."""

    formatted_examples = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )

    return (
        STRONG_SYSTEM_PROMPT
        + "\n\nUse the following labeled examples "
        "as classification guidance.\n"
        + formatted_examples
    )


# --------------------------------------------------
# 6. RUN CLASSIFIER AND COUNT RATE LIMITS
# --------------------------------------------------

def run_classifier(
    chain: Any,
    ticket_texts: list[str]
) -> tuple[list[str], dict[str, int]]:
    """
    Reset the mock, classify all tickets, and count
    POST attempts and recovered HTTP 429 responses.
    """

    mock_llm.reset()

    original_post = mock_llm.post

    stats = {
        "post_calls": 0,
        "rate_limited": 0
    }

    def counting_post(*args: Any, **kwargs: Any):
        """Count mock POST attempts and HTTP 429 responses."""

        response = original_post(*args, **kwargs)

        stats["post_calls"] += 1

        if response.status_code == 429:
            stats["rate_limited"] += 1

        return response

    mock_llm.post = counting_post

    try:

        predictions = [
            chain.invoke({"ticket_text": ticket_text})
            for ticket_text in ticket_texts
        ]

    finally:

        mock_llm.post = original_post

    return predictions, stats


# --------------------------------------------------
# 7. CALCULATE CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_metrics(
    predictions: list[str],
    true_labels: list[str]
) -> dict[str, float | int]:
    """Calculate valid labels, correct predictions, and accuracy."""

    valid_count = sum(
        prediction.strip() in ALLOWED_LABELS
        for prediction in predictions
    )

    correct_count = sum(
        prediction.strip() == true_label
        for prediction, true_label in zip(
            predictions,
            true_labels
        )
    )

    accuracy = (
        correct_count / len(true_labels)
        if true_labels else 0.0
    )

    return {
        "valid": valid_count,
        "correct": correct_count,
        "accuracy": accuracy
    }


# --------------------------------------------------
# 8. MAIN FUNCTION
# --------------------------------------------------

def run_ticket_classification() -> None:
    """Run three prompt experiments and save ticket predictions."""

    # Always use the offline mock for this assignment.
    os.environ["LLM_MODE"] = "mock"

    # Read input CSV files.
    tickets_path = locate_input_file("tickets.csv")

    examples_path = locate_input_file(
        "few_shot_examples.csv"
    )

    tickets = pd.read_csv(tickets_path)

    examples = pd.read_csv(examples_path)

    # Validate required columns.
    required_ticket_columns = {
        "ticket_id",
        "text",
        "true_category"
    }

    required_example_columns = {
        "text",
        "label"
    }

    if not required_ticket_columns.issubset(
        tickets.columns
    ):
        raise ValueError(
            f"Missing ticket columns: {required_ticket_columns}"
        )

    if not required_example_columns.issubset(
        examples.columns
    ):
        raise ValueError(
            f"Missing example columns: {required_example_columns}"
        )

    if len(examples) != 13:
        raise ValueError(
            f"Expected 13 examples, found {len(examples)}"
        )

    # --------------------------------------------------
    # 9. REMOVE FOUR UNREADABLE TICKETS
    # --------------------------------------------------

    readable = tickets.loc[
        tickets["text"].notna()
        & tickets["text"].astype(str).str.strip().ne("...")
    ].copy()

    readable = readable.reset_index(drop=True)

    if len(readable) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, found {len(readable)}"
        )

    print("Original tickets:", len(tickets))

    print("Readable tickets:", len(readable))

    true_labels = (
        readable["true_category"].astype(str).tolist()
    )

    ticket_texts = (
        readable["text"].astype(str).tolist()
    )

    # --------------------------------------------------
    # 10. BUILD THREE CLASSIFICATION CHAINS
    # --------------------------------------------------

    weak_chain = build_classifier_chain(
        WEAK_SYSTEM_PROMPT
    )

    zero_shot_chain = build_classifier_chain(
        STRONG_SYSTEM_PROMPT
    )

    few_shot_system_prompt = build_few_shot_prompt(
        examples
    )

    few_shot_chain = build_classifier_chain(
        few_shot_system_prompt
    )

    # --------------------------------------------------
    # 11. RUN THREE EXPERIMENTS
    # --------------------------------------------------

    weak_predictions, weak_stats = run_classifier(
        weak_chain,
        ticket_texts
    )

    zero_shot_predictions, zero_shot_stats = run_classifier(
        zero_shot_chain,
        ticket_texts
    )

    few_shot_predictions, few_shot_stats = run_classifier(
        few_shot_chain,
        ticket_texts
    )

    all_results = [
        ("Weak", weak_predictions, weak_stats),
        ("Strong zero-shot", zero_shot_predictions, zero_shot_stats),
        ("Few-shot", few_shot_predictions, few_shot_stats),
    ]

    # --------------------------------------------------
    # 12. PRINT RESULTS
    # --------------------------------------------------

    print("\nTICKET CLASSIFICATION RESULTS")

    print("=" * 68)

    for name, predictions, stats in all_results:

        metrics = calculate_metrics(
            predictions,
            true_labels
        )

        print(f"\n{name}")

        print(
            f"Valid labels: {metrics['valid']} / 146"
        )

        print(
            f"Correct predictions: {metrics['correct']} / 146"
        )

        print(
            f"Accuracy: {metrics['accuracy']:.2%}"
        )

        print(
            "Recovered HTTP 429 responses:",
            stats["rate_limited"]
        )

        print(
            "Total POST attempts:",
            stats["post_calls"]
        )

    # --------------------------------------------------
    # 13. GENERATE CLASSIFICATION CSV
    # --------------------------------------------------

    output = readable[
        ["ticket_id", "true_category"]
    ].copy()

    output["zero_shot"] = zero_shot_predictions

    output["few_shot"] = few_shot_predictions

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nClassification CSV saved successfully!")

    print("Output path:", OUTPUT_PATH)

    # --------------------------------------------------
    # 14. SHOW FOUR FEW-SHOT MISCLASSIFICATIONS
    # --------------------------------------------------

    wrong = readable[
        ["ticket_id", "text", "true_category"]
    ].copy()

    wrong["few_shot"] = few_shot_predictions

    wrong = wrong.loc[
        wrong["few_shot"] != wrong["true_category"]
    ]

    print("\nFEW-SHOT MISCLASSIFIED TICKETS")

    print(wrong.to_string(index=False))

    print("\nNumber of incorrect few-shot predictions:", len(wrong))

    # --------------------------------------------------
    # 15. COMMON PATTERN AND PROPOSED FIX
    # --------------------------------------------------

    print("COMMON PATTERN AND PROPOSED FIX")

    print(
        "These four errors share two competing intents or cues: "
        "T0041 mentions a recharge before requesting a plan change, "
        "T0094 combines cancellation with picture freezing, and "
        "T0110/T0136 explicitly reject cancellation while reporting "
        "a signal problem."
    )

    print(
    "First, revise the system prompt to identify the customer's "
    "primary requested action, distinguish positive requests from "
    "negated intents, and prioritize explicit intent over background context. "
    "Second, add few-shot examples containing two competing categories "
    "and establish a tie-breaking rule to select the primary issue.")

    # --------------------------------------------------
    # 16. CHAIN-OF-THOUGHT DISCUSSION
    # --------------------------------------------------

    print("CHAIN-OF-THOUGHT PROMPTING")

    print(
        "Chain-of-thought prompting is worth the extra token cost "
        "when a ticket requires multiple dependent reasoning steps, "
        "such as resolving several requests or applying policy constraints."
    )

    print(
        "It is unnecessary here because the classifier chooses among "
        "four defined labels, the 13 demonstrations provide strong patterns, "
        "and the required output is only one label."
    )

    # --------------------------------------------------
    # 17. CHECK REFERENCE RESULTS
    # --------------------------------------------------

    expected = {
        "Weak": (0, 0),
        "Strong zero-shot": (146, 123),
        "Few-shot": (146, 142),
    }

    print("\nREFERENCE RESULT VALIDATION")

    for name, predictions, _ in all_results:

        metrics = calculate_metrics(
            predictions,
            true_labels
        )

        actual = (
            int(metrics["valid"]),
            int(metrics["correct"])
        )

        print(name, ":", actual)

        if actual != expected[name]:

            print(
                "WARNING: Expected",
                expected[name],
                "but obtained",
                actual
            )

        else:

            print("Reference result matched!")

#==============================================
#Step-3:
#==============================================


# ---------------------------------------------------------------------
# 9. MAIN: LOAD ALL 150 TICKETS, RUN, SAVE JSONL, AND REPORT METRICS
# ---------------------------------------------------------------------

class TicketRecord(BaseModel):
    """
    Pydantic model for validating extracted ticket information.
    """

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


def demonstrate_pydantic_validation():
    """Demonstrate Pydantic type conversion and validation errors."""

    from pydantic import ValidationError

    print("PYDANTIC VALIDATION DEMONSTRATION")

    # Test 1: String "3" converted into integer 3
    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=False
    )

    print("Test 1: String conversion")
    print("Urgency:", record.urgency)
    print("Data type:", type(record.urgency).__name__)

    # Test 2: Invalid urgency = 9
    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=False
        )

    except ValidationError as exc:
        print("Test 2: Invalid urgency")

        for error in exc.errors():
            print("Field:", error["loc"][0])
            print("Error type:", error["type"])

    # Test 3: Invalid category = refund
    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True
        )

    except ValidationError as exc:
        print("\nTest 3: Invalid category")

        for error in exc.errors():
            print("Field:", error["loc"][0])
            print("Error type:", error["type"])

def build_extraction_chain():
    """
    Build the structured extraction chain using Pydantic.
    """

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR\n"
                "Extract the subscriber identifier, issue category, "
                "urgency, and whether the customer wants a refund. "
                "Use null when the subscriber identifier is not present. "
                "Follow the schema exactly.\n"
                "{format_instructions}"
            ),

            # Human message must contain only the ticket text.
            ("human", "{ticket_text}"),

            # Additional messages are used only during retries.
            MessagesPlaceholder(
                variable_name="retry_messages",
                optional=True
            )
        ]
    )

    prompt = prompt_template.partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = (prompt | your_function | parser)

    return chain

def run_extraction(tickets, chain):
    """
    Process all tickets using the Pydantic extraction chain.
    Retry parsing failures up to two times and record
    tickets that still fail as manual_review.
    """

    # Reset mock once before the complete extraction run.
    mock_llm.reset()

    original_post = mock_llm.post

    api_stats = {
        "post_calls": 0,
        "rate_limited": 0
    }

    outcome_counts = {
        "valid_first_attempt": 0,
        "valid_after_retry": 0,
        "manual_review": 0
    }

    failure_counts = {
        "invalid_json": 0,
        "chatty_prose": 0,
        "unreadable_ticket": 0,
        "schema_violations": 0,
        "urgency_out_of_range": 0,
        "category_outside_allowed_list": 0
    }

    def counting_post(*args, **kwargs):
        """Count POST attempts and HTTP 429 responses."""

        response = original_post(*args, **kwargs)

        api_stats["post_calls"] += 1

        if response.status_code == 429:
            api_stats["rate_limited"] += 1

        return response

    mock_llm.post = counting_post

    jsonl_rows = []

    try:

        # Process all 150 tickets in original file order.
        for row in tickets.itertuples(index=False):

            ticket_id = str(row.ticket_id)

            ticket_text = (
                ""
                if pd.isna(row.text)
                else str(row.text)
            )

            retry_messages = []

            parsed_record = None

            status = "manual_review"

            attempts = 0

            # Initial attempt + maximum two retries.
            for attempt in range(1, 4):

                attempts = attempt

                try:

                    parsed_record = chain.invoke(
                        {
                            "ticket_text": ticket_text,
                            "retry_messages": retry_messages
                        }
                    )

                    status = "valid"

                    if attempt == 1:
                        outcome_counts["valid_first_attempt"] += 1

                    else:
                        outcome_counts["valid_after_retry"] += 1

                    break

                except OutputParserException as exc:

                    # Obtain the model's original invalid response.
                    bad_reply = getattr(
                        exc,
                        "llm_output",
                        ""
                    ) or ""

                    # Categorize only first-attempt failures.
                    if attempt == 1:

                        if ticket_text.strip() in ("", "..."):

                            failure_counts["invalid_json"] += 1

                            failure_counts["unreadable_ticket"] += 1

                        else:

                            try:
                                parsed_data = json.loads(bad_reply)

                            except (json.JSONDecodeError, TypeError):

                                failure_counts["invalid_json"] += 1

                                failure_counts["chatty_prose"] += 1

                            else:

                                failure_counts["schema_violations"] += 1

                                urgency = parsed_data.get("urgency")

                                category = parsed_data.get("category")

                                if (
                                    not isinstance(urgency, int)
                                    or isinstance(urgency, bool)
                                    or not 1 <= urgency <= 5
                                ):

                                    failure_counts[
                                        "urgency_out_of_range"
                                    ] += 1

                                elif category not in {
                                    "billing",
                                    "signal",
                                    "plan_change",
                                    "cancellation",
                                    "other"
                                }:

                                    failure_counts[
                                        "category_outside_allowed_list"
                                    ] += 1

                    # Do not retry after the third failed attempt.
                    if attempt == 3:

                        status = "manual_review"

                        outcome_counts["manual_review"] += 1

                        break

                    # Append the bad response as an assistant message.
                    retry_messages.append(
                        AIMessage(content=str(bad_reply))
                    )

                    # Append validation feedback as a user message.
                    retry_messages.append(
                        HumanMessage(
                            content=f"VALIDATION ERROR: {exc}"
                        )
                    )
            # Convert Pydantic record into a dictionary
            record_json = (
                json.loads(parsed_record.model_dump_json())
                if parsed_record is not None
                else None
            )

            # Store one result for every ticket
            jsonl_rows.append({
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_json
            })
    finally:

        # Restore the original mock POST function.
        mock_llm.post = original_post

    # Build one JSONL row for every ticket.
    #for row, record_row in zip(
    #    tickets.itertuples(index=False),
    #    []
    #):
    #    pass

    return jsonl_rows, outcome_counts, failure_counts, api_stats

def run_ticket_extraction() -> None:
    """Run structured extraction for all 150 tickets and write JSONL results."""

    # Ensure this assignment uses the deterministic offline mock, not a live API.
    os.environ["LLM_MODE"] = "mock"

    tickets_path = locate_input_file("tickets.csv")
    tickets = pd.read_csv(tickets_path)

    required_columns = {"ticket_id", "text"}
    missing_columns = required_columns - set(tickets.columns)
    if missing_columns:
        raise ValueError(
            f"tickets.csv is missing required columns: {sorted(missing_columns)}"
        )

    if len(tickets) != 150:
        raise ValueError(
            f"Expected all 150 tickets; found {len(tickets)} rows."
        )

    print("Original tickets to process:", len(tickets))

    # These Pydantic demonstrations do not call the mock API.
    demonstrate_pydantic_validation()

    chain = build_extraction_chain()

    jsonl_rows, outcome_counts, failure_counts, api_stats = run_extraction(
        tickets,
        chain,
    )

    EXTRACTION_OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
    )
    with EXTRACTION_OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for result in jsonl_rows:
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")

    valid_records = [
        row["record"]
        for row in jsonl_rows
        if row["status"] == "valid" and row["record"] is not None
    ]

    wants_refund_true = sum(
        record["wants_refund"] is True
        for record in valid_records
    )
    null_subscriber_ids = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    first_attempt_failures = (
        failure_counts["invalid_json"]
        + failure_counts["schema_violations"]
    )

    print("\nSTRUCTURED EXTRACTION OUTCOMES")
    print("=" * 64)
    print("Total tickets:", len(tickets))
    print("Valid on first attempt:", outcome_counts["valid_first_attempt"])
    print("Valid after one retry:", outcome_counts["valid_after_retry"])
    print("Valid on first attempt:", outcome_counts["valid_first_attempt"])
    print("Valid after one retry:", outcome_counts["valid_after_retry"])
    print("Manual review:", outcome_counts["manual_review"])
    

    print("\nFIRST-ATTEMPT FAILURE BREAKDOWN")
    print("Total first-attempt failures:", first_attempt_failures)
    print("Invalid JSON:", failure_counts["invalid_json"])
    print("  Chatty prose around JSON:", failure_counts["chatty_prose"])
    print("  Unreadable '...' tickets:", failure_counts["unreadable_ticket"])
    print("Valid JSON with schema violations:", failure_counts["schema_violations"])
    print("  Urgency outside 1-5:", failure_counts["urgency_out_of_range"])
    print("  Category outside allowed Literal:", failure_counts["category_outside_allowed_list"])

    print("\nRATE-LIMIT RESULTS")
    print("Recovered HTTP 429 responses:", api_stats["rate_limited"])
    print("Total mock POST attempts:", api_stats["post_calls"])

    print("\nVALID RECORD CHECKS")
    print("Valid records:", len(valid_records))
    print("wants_refund = true:", wants_refund_true)
    print("subscriber_id = null:", null_subscriber_ids)

    print("OUTPUT")
    print("JSONL rows written:", len(jsonl_rows))
    print("Output path:", EXTRACTION_OUTPUT_PATH)

    print("PRODUCTION HANDLING")
    print(
        "Records marked manual_review should be routed to a human support "
        "review queue with the original ticket, failed model replies, and "
        "validation errors. A reviewer should correct or approve the record, "
        "and the correction should be logged for quality monitoring and future "
        "prompt/schema improvements."
    )

    # Print explicit checks against the assignment's reference figures.
    expected_checks = {
        "valid_first_attempt": (outcome_counts["valid_first_attempt"], 118),
        "valid_after_one_retry": (outcome_counts["valid_after_retry"], 28),
        "manual_review": (outcome_counts["manual_review"], 4),
        "first_attempt_failures": (first_attempt_failures, 32),
        "invalid_json": (failure_counts["invalid_json"], 16),
        "chatty_prose": (failure_counts["chatty_prose"], 12),
        "unreadable_ticket": (failure_counts["unreadable_ticket"], 4),
        "schema_violation": (failure_counts["schema_violations"], 16),
        "urgency_out_of_range": (failure_counts["urgency_out_of_range"], 6),
        "invalid_category": (failure_counts["category_outside_allowed_list"], 10),
        "rate_limited_responses": (api_stats["rate_limited"], 23),
        "wants_refund_true": (wants_refund_true, 31),
        "null_subscriber_ids": (null_subscriber_ids, 75),
    }

    print("REFERENCE VALIDATION")
    for metric, (actual, expected) in expected_checks.items():
        result = "MATCH" if actual == expected else "MISMATCH"
        print(f"{metric}: actual={actual}, expected={expected} -> {result}")



if __name__ == "__main__":

    # Run ticket classification
    run_ticket_classification()

    # Run structured ticket extraction
    run_ticket_extraction()