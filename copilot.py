"""Retention Copilot: score, retrieve policy context, validate, and write JSONL."""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
from chromadb.utils import embedding_functions
from pydantic import BaseModel, ValidationError

import mock_llm
from features import (
    FEATURE_COLUMNS,
    build_feature_row,
    read_subscriber_recharge_facts,
)
from llm_client import call_llm


# ---------------------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"
PRIORITY_PATH = BASE_DIR / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = BASE_DIR / "outputs" / "segments.csv"
MODEL_PATH = BASE_DIR / "outputs" / "churn_model.joblib"
POLICY_DIR = BASE_DIR / "data" / "policies"
OUTPUT_PATH = BASE_DIR / "outputs" / "retention_briefs.jsonl"

AS_OF_DATE = "2026-03-31"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
MAX_PARSER_RETRIES = 2
REQUIRED_POLICY_SOURCE = "retention_offers_policy.txt"

# This assignment uses the provided deterministic offline mock.
os.environ["LLM_MODE"] = "mock"


# ---------------------------------------------------------------------
# 2. PYDANTIC OUTPUT SCHEMA
# ---------------------------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


SYSTEM_PROMPT = """RETENTION BRIEF
Return exactly one JSON object and no Markdown or additional commentary.
Use only the policy context supplied in the user message. Do not invent or
assume retention rules. The JSON object must contain these fields:
subscriber_id, risk_band, recommended_action, policy_source.
If the policy context does not support a recommendation, say so in
recommended_action and identify the actual supporting policy source."""


# build_brief(subscriber_id) reads all of its reusable resources from this
# runtime dictionary. main() fills it once before processing the 15 IDs.
RUNTIME: dict = {}


# ---------------------------------------------------------------------
# 3. CHUNK POLICY DOCUMENTS AND BUILD A COSINE CHROMA COLLECTION
# ---------------------------------------------------------------------

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Use the same 400/60 character chunking rule as the RAG assignment."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")

    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_policy_collection():
    """Create a fresh in-memory Chroma collection from the five policy files."""

    if not POLICY_DIR.is_dir():
        raise FileNotFoundError(f"Policy folder not found: {POLICY_DIR}")

    files = sorted(POLICY_DIR.glob("*.txt"), key=lambda p: p.name.lower())
    if len(files) != 5:
        raise ValueError(f"Expected 5 policy .txt files in {POLICY_DIR}, found {len(files)}.")

    policy_names = {path.name for path in files}
    if REQUIRED_POLICY_SOURCE not in policy_names:
        raise FileNotFoundError(
            f"Required policy source {REQUIRED_POLICY_SOURCE!r} is missing from {POLICY_DIR}."
        )

    # Match the embedding backend used in Retrieval_aug_gen.py.
    use_onnx = False
    if use_onnx:
        embedding_function = embedding_functions.ONNXMiniLM_L6_V2()
        embedding_backend = "ONNXMiniLM_L6_V2"
    else:
        embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        embedding_backend = "SentenceTransformerEmbeddingFunction (PyTorch)"

    ids = []
    documents = []
    metadatas = []
    counts = {}

    for path in files:
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        counts[path.name] = len(chunks)

        for chunk_index, chunk in enumerate(chunks):
            ids.append(f"{path.stem}__chunk_{chunk_index:03d}")
            documents.append(chunk)
            metadatas.append({"source": path.name, "chunk": int(chunk_index)})

    client = chromadb.Client()
    collection = client.create_collection(
        name="retention_copilot_policy_400_60",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    if collection.count() != 13:
        raise AssertionError(
            f"Expected 13 policy chunks with 400/60, found {collection.count()}. "
            f"Per-file counts: {counts}"
        )

    print("Policy embedding backend:", embedding_backend)
    print("Policy chunk count:", collection.count())
    return collection, policy_names, counts


def retrieve_policy_chunks(query: str, k: int = 3) -> list[dict]:
    """Return the k nearest policy chunks in similarity order."""

    collection = RUNTIME["policy_collection"]
    number_to_retrieve = min(k, collection.count())

    result = collection.query(
        query_texts=[query],
        n_results=number_to_retrieve,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        chunks.append({
            "source": metadata["source"],
            "chunk": int(metadata["chunk"]),
            "text": document,
            "similarity": 1.0 - float(distance),
        })

    return chunks


# ---------------------------------------------------------------------
# 4. DERIVE RISK BAND AND THE ACTION THAT THE POLICY RULE ALLOWS
# ---------------------------------------------------------------------

def assign_risk_band(probability: float) -> str:
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_policy_action(risk_band: str, tenure_months: int, n_failed_6m: int) -> str:
    """Implement the exact priority order stated in the assignment."""

    if risk_band == "High" and n_failed_6m >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."

    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."

    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return "No retention offer applies; keep monitoring the account."


# ---------------------------------------------------------------------
# 5. Pydantic PARSING PLUS CONSISTENCY VALIDATION
# ---------------------------------------------------------------------

def parse_retention_brief(raw_text: str) -> RetentionBrief:
    """Support both Pydantic v2 (model_validate_json) and v1 (parse_raw)."""

    if hasattr(RetentionBrief, "model_validate_json"):
        return RetentionBrief.model_validate_json(raw_text)
    return RetentionBrief.parse_raw(raw_text)


def brief_to_dict(brief: RetentionBrief) -> dict:
    if hasattr(brief, "model_dump"):
        return brief.model_dump()
    return brief.dict()


def validate_brief_consistency(
    brief: RetentionBrief,
    subscriber_id: str,
    risk_band: str,
    tenure_months: int,
    n_failed_6m: int,
) -> None:
    """Check IDs, risk, real source, required source, and the policy rule."""

    if brief.subscriber_id != subscriber_id:
        raise ValueError(
            f"subscriber_id mismatch: expected {subscriber_id}, got {brief.subscriber_id}"
        )

    if brief.risk_band != risk_band:
        raise ValueError(
            f"risk_band mismatch: expected {risk_band}, got {brief.risk_band}"
        )

    real_policy_names = RUNTIME["policy_names"]
    if brief.policy_source not in real_policy_names:
        raise ValueError(
            f"policy_source is not a real policy file: {brief.policy_source!r}"
        )

    if brief.policy_source != REQUIRED_POLICY_SOURCE:
        raise ValueError(
            f"Every retention brief must cite {REQUIRED_POLICY_SOURCE!r}; "
            f"received {brief.policy_source!r}."
        )

    expected_action = expected_policy_action(
        risk_band, tenure_months, n_failed_6m
    )
    if brief.recommended_action != expected_action:
        raise ValueError(
            "Recommended action violates the policy rule. "
            f"Expected {expected_action!r}, received {brief.recommended_action!r}."
        )


def call_and_validate_with_retries(
    subscriber_id: str,
    risk_band: str,
    tenure_months: int,
    n_failed_6m: int,
    user_message: str,
) -> tuple[RetentionBrief, int]:
    """One model call plus up to two parse/consistency repair attempts."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for attempt in range(1, MAX_PARSER_RETRIES + 2):
        raw_reply = call_llm(messages, temperature=0.0, max_tokens=300)

        try:
            brief = parse_retention_brief(raw_reply)
            validate_brief_consistency(
                brief=brief,
                subscriber_id=subscriber_id,
                risk_band=risk_band,
                tenure_months=tenure_months,
                n_failed_6m=n_failed_6m,
            )
            return brief, attempt

        except (ValidationError, ValueError, TypeError) as exc:
            if attempt > MAX_PARSER_RETRIES:
                raise RuntimeError(
                    f"Retention brief for {subscriber_id} failed validation "
                    f"after {attempt} attempts. Last error: {exc}. "
                    f"Last model reply: {raw_reply!r}"
                ) from exc

            # Same repair pattern as Task 3: include the failed assistant reply,
            # then a user validation error. Repeat FACTS/POLICY CONTEXT so the
            # mock and a real model still have the original required context.
            repair_user_message = (
                user_message
                + "\n\nVALIDATION ERROR: "
                + str(exc)
                + "\nReturn one corrected JSON object only."
            )
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": repair_user_message})

    raise RuntimeError("Unexpected validation retry loop exit.")


# ---------------------------------------------------------------------
# 6. BUILD ONE RETENTION BRIEF
# ---------------------------------------------------------------------

def build_brief(subscriber_id: str) -> dict:
    """Build and validate one subscriber's retention brief."""

    subscriber_id = str(subscriber_id).strip()

    connection = RUNTIME["connection"]
    model = RUNTIME["model"]
    priority_row = RUNTIME["priority_by_id"][subscriber_id]
    segment_name = RUNTIME["segment_by_id"].get(subscriber_id)

    if segment_name is None or pd.isna(segment_name) or not str(segment_name).strip():
        raise KeyError(f"No segment_name found for subscriber {subscriber_id}.")

    # (i-a) Read tenure_months and n_failed_6m explicitly with SQL.
    sql_facts = read_subscriber_recharge_facts(connection, subscriber_id)
    tenure_months = int(sql_facts["tenure_months"])
    n_failed_6m = int(sql_facts["n_failed_6m"])

    # (i-b) Build the full row using the same shared function used by Part B.
    feature_row = build_feature_row(connection, subscriber_id)
    feature_row = feature_row.replace({None: np.nan})

    # Cross-check the independently queried facts against the shared feature row.
    feature_tenure = int(feature_row.iloc[0]["tenure_months"])
    feature_failed = int(feature_row.iloc[0]["n_failed_6m"])
    if feature_tenure != tenure_months or feature_failed != n_failed_6m:
        raise AssertionError(
            f"Feature SQL mismatch for {subscriber_id}: "
            f"facts=({tenure_months}, {n_failed_6m}), "
            f"features=({feature_tenure}, {feature_failed})."
        )

    X_one = feature_row[FEATURE_COLUMNS].replace({None: np.nan})

    # (ii) Read probability written by Part B/Part C and re-score with joblib.
    probability_from_file = float(priority_row["churn_probability"])
    if not 0.0 <= probability_from_file <= 1.0:
        raise ValueError(
            f"Invalid churn_probability for {subscriber_id}: {probability_from_file}"
        )

    model_classes = list(model.classes_)
    if 1 not in model_classes:
        raise ValueError("Loaded churn model does not have churn class 1.")
    churn_index = model_classes.index(1)

    probability_from_model = float(
        model.predict_proba(X_one)[0, churn_index]
    )

    assert round(probability_from_file, 4) == round(probability_from_model, 4), (
        f"Churn probability mismatch for {subscriber_id}: "
        f"retention_priority.csv={probability_from_file:.8f}, "
        f"model={probability_from_model:.8f}; "
        f"rounded to 4 decimals: {probability_from_file:.4f} vs "
        f"{probability_from_model:.4f}. Check that Part B, Part C, and "
        f"features.py use the same saved model and feature builder."
    )

    # Derive the policy band from the probability in retention_priority.csv.
    risk_band = assign_risk_band(probability_from_file)

    # (iv) Retrieve top three chunks with the exact requested query template.
    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed_6m} failed recharges"
    )
    retrieved_chunks = retrieve_policy_chunks(retrieval_query, k=3)

    if len(retrieved_chunks) != 3:
        raise RuntimeError(
            f"Expected 3 policy chunks for {subscriber_id}, got {len(retrieved_chunks)}."
        )

    # (v) Construct the user message in the exact required FACTS / POLICY CONTEXT form.
    policy_context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(n_failed_6m)}\n"
        f"segment: {str(segment_name).strip()}\n"
        "\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    # (vi) Parse with Pydantic, retrying parse or consistency failures.
    brief, attempts = call_and_validate_with_retries(
        subscriber_id=subscriber_id,
        risk_band=risk_band,
        tenure_months=tenure_months,
        n_failed_6m=n_failed_6m,
        user_message=user_message,
    )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": probability_from_file,
        "rescored_churn_probability": probability_from_model,
        "risk_band": risk_band,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(n_failed_6m),
        "segment": str(segment_name).strip(),
    }

    return {
        "subscriber_id": subscriber_id,
        "facts": facts,
        "brief": brief_to_dict(brief),
        "validation_attempts": attempts,
        "retrieved_sources": [chunk["source"] for chunk in retrieved_chunks],
    }


# ---------------------------------------------------------------------
# 7. LOAD INPUTS, RUN THE 15 SUBSCRIBERS, WRITE JSONL, AND REPORT COUNTS
# ---------------------------------------------------------------------

def main() -> None:
    required_paths = [DB_PATH, PRIORITY_PATH, SEGMENTS_PATH, MODEL_PATH, POLICY_DIR]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Retention Copilot input(s) not found:\n" + "\n".join(missing)
        )

    priority_df = pd.read_csv(
        PRIORITY_PATH,
        dtype={"subscriber_id": "string"},
    )
    if not {"subscriber_id", "churn_probability"}.issubset(priority_df.columns):
        raise ValueError(
            "retention_priority.csv must contain subscriber_id and churn_probability."
        )
    if len(priority_df) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority_df)}."
        )

    priority_df["subscriber_id"] = priority_df["subscriber_id"].astype(str).str.strip()
    if priority_df["subscriber_id"].duplicated().any():
        duplicates = priority_df.loc[
            priority_df["subscriber_id"].duplicated(), "subscriber_id"
        ].tolist()
        raise ValueError(f"Duplicate subscriber IDs in retention_priority.csv: {duplicates}")

    segments_df = pd.read_csv(
        SEGMENTS_PATH,
        dtype={"subscriber_id": "string"},
    )
    if not {"subscriber_id", "segment_name"}.issubset(segments_df.columns):
        raise ValueError("segments.csv must contain subscriber_id and segment_name.")
    segments_df["subscriber_id"] = segments_df["subscriber_id"].astype(str).str.strip()
    if segments_df["subscriber_id"].duplicated().any():
        raise ValueError("segments.csv contains duplicate subscriber_id values.")

    model = joblib.load(MODEL_PATH)
    policy_collection, policy_names, policy_counts = build_policy_collection()

    priority_by_id = {
        row["subscriber_id"]: row
        for _, row in priority_df.iterrows()
    }
    segment_by_id = dict(
        zip(segments_df["subscriber_id"], segments_df["segment_name"])
    )

    missing_segments = sorted(set(priority_by_id) - set(segment_by_id))
    if missing_segments:
        raise KeyError(
            f"Priority subscribers missing from segments.csv: {missing_segments}"
        )

    print("\nPolicy chunks by file:")
    for source, count in policy_counts.items():
        print(f"{source}: {count}")

    mock_llm.reset()
    results = []

    with sqlite3.connect(DB_PATH) as connection:
        RUNTIME.clear()
        RUNTIME.update({
            "connection": connection,
            "model": model,
            "policy_collection": policy_collection,
            "policy_names": policy_names,
            "priority_by_id": priority_by_id,
            "segment_by_id": segment_by_id,
        })

        for subscriber_id in priority_df["subscriber_id"].tolist():
            print(f"\nBuilding retention brief for {subscriber_id}...")
            result = build_brief(subscriber_id)
            results.append(result)
            print("Risk band:", result["facts"]["risk_band"])
            print("Recommended action:", result["brief"]["recommended_action"])
            print("Policy source:", result["brief"]["policy_source"])
            print("Probability (file/model):",
                  f"{result['facts']['churn_probability']:.4f} / "
                  f"{result['facts']['rescored_churn_probability']:.4f}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for result in results:
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")

    risk_counts = Counter(item["facts"]["risk_band"] for item in results)
    action_counts = Counter(item["brief"]["recommended_action"] for item in results)
    valid_count = len(results)  # only validated results are added to this list

    print("\n========== RETENTION COPILOT RESULTS ==========")
    print("Valid briefs:", valid_count, "out of", len(priority_df))

    print("\nRisk-band counts:")
    for band in ("High", "Medium", "Low"):
        print(f"{band}: {risk_counts.get(band, 0)}")

    print("\nRecommended-action counts:")
    for action, count in sorted(action_counts.items()):
        print(f"{action}: {count}")

    print("\nAll briefs use the required policy source:",
          all(item["brief"]["policy_source"] == REQUIRED_POLICY_SOURCE for item in results))
    print("Output file:", OUTPUT_PATH)
    print("JSONL lines:", len(results))


if __name__ == "__main__":
    main()
