import re
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path

import mock_llm
from llm_client import call_llm


# Project folders

BASE_DIR = Path(__file__).resolve().parent

# Project folders
POLICY_DIR = BASE_DIR / "data" / "policies"

EVAL_PATH = BASE_DIR / "data" / "raw" / "policy_eval.csv"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Select the embedding backend
USE_ONNX = False

EMBEDDING_BACKEND = None

if USE_ONNX:

    embedding_function = embedding_functions.ONNXMiniLM_L6_V2()

    EMBEDDING_BACKEND = "ONNXMiniLM_L6_V2"

else:

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    EMBEDDING_BACKEND = "SentenceTransformerEmbeddingFunction (PyTorch)"


print("Embedding model initialized successfully.", flush=True)

print("Embedding backend:", EMBEDDING_BACKEND, flush=True)


# One in-memory Chroma client
client = chromadb.Client()


# Exact fallback response required by the assignment
FALLBACK = "I don't have enough information to answer that."



#============================================
#Step-4: a- chunking function
#============================================

def chunk_text(text, size=400, overlap=60):

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be between 0 and size - 1.")

    chunks = []

    start = 0

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += size - overlap

    return chunks

#=========================================================
#Load the five policy files and build the Chroma collection
#==========================================================

def load_policy_files():

    policy_files = sorted(
        POLICY_DIR.glob("*.txt"),
        key=lambda p: p.name.lower()
    )

    if len(policy_files) != 5:
        raise ValueError(
            f"Expected 5 policy files, but found {len(policy_files)}."
        )

    policy_texts = {}

    for file_path in policy_files:

        text = file_path.read_text(encoding="utf-8")

        policy_texts[file_path.name] = text

    return policy_texts


# Load the policy documents
policy_texts = load_policy_files()

print("Policy files loaded:")

for filename in policy_texts:
    print(filename)


#create the function to generate chunks and store
def build_collection(size, overlap, collection_name):

    all_records = []
    chunk_counts = {}

    # Process every policy file
    for source, text in policy_texts.items():

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap
        )

        chunk_counts[source] = len(chunks)

        # Give every chunk a unique ID
        for chunk_number, chunk in enumerate(chunks):

            chunk_id = (
                f"{Path(source).stem}__chunk_{chunk_number:03d}"
            )

            all_records.append({
                "id": chunk_id,
                "source": source,
                "chunk": chunk_number,
                "text": chunk
            })

    # Remove an existing collection with the same name
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    # Explicitly configure cosine distance
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    # Store the chunks in Chroma
    if all_records:

        collection.add(
            ids=[record["id"] for record in all_records],

            documents=[
                record["text"] for record in all_records
            ],

            metadatas=[
                {
                    "source": record["source"],
                    "chunk": record["chunk"]
                }
                for record in all_records
            ]
        )

    return collection, all_records, chunk_counts


#Build the first collection: 400/60

policy_collection, chunks_400, counts_400 = build_collection(
    size=400,
    overlap=60,
    collection_name="policy_400_60"
)

print("\nChunk counts for each policy:")

for source, count in counts_400.items():
    print(f"{source}: {count}")

print("\nTotal chunks:", policy_collection.count())


#====================================================
#Step-4: b -  Implement the retrieval function
#====================================================

def retrieve(query, k=3, collection_to_search=None):

    if collection_to_search is None:
        collection_to_search = policy_collection

    total_chunks = collection_to_search.count()

    if total_chunks == 0:
        return []

    # Do not request more chunks than the collection contains
    number_to_retrieve = min(k, total_chunks)

    results = collection_to_search.query(

        query_texts=[query],

        n_results=number_to_retrieve,

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        # Convert cosine distance into similarity
        similarity = 1 - float(distance)

        retrieved_chunks.append({

            "source": metadata["source"],

            "similarity": similarity,

            "text": document,

            "chunk": metadata["chunk"]
        })

    return retrieved_chunks

test_question = "How can I change my current subscription plan?"

test_results = retrieve(test_question, k=3)

print("\nRetrieval results:")

for result in test_results:

    print("\nSource:", result["source"])

    print("Similarity:", round(result["similarity"], 4))

    print("Chunk number:", result["chunk"])

    print("Text:", result["text"])

#====================================================
#Step-4 : c - Evaluate retrieval on all 16 questions
#====================================================

print("\nChecking evaluation CSV...", flush=True)

print("Current file location:", BASE_DIR)

print("Expected CSV location:", EVAL_PATH)

print("CSV exists:", EVAL_PATH.exists())

if not EVAL_PATH.exists():

    print("Files available inside data folder:")

    for file in (BASE_DIR / "data").glob("*"):
        print(file.name)

    raise FileNotFoundError(
        f"Cannot find policy_eval.csv at: {EVAL_PATH}"
    )

eval_df = pd.read_csv(EVAL_PATH)

print("Evaluation CSV loaded successfully!")

print("Shape:", eval_df.shape)

print(eval_df.head())

eval_df = pd.read_csv(EVAL_PATH)

print("\nEvaluation dataset shape:", eval_df.shape)

print("\nEvaluation columns:")
print(eval_df.columns.tolist())

print("\nFirst five questions:")
print(eval_df.head())


def normalise_source(filename):

    filename = str(filename).replace("\\", "/")

    filename = filename.split("/")[-1]

    filename = Path(filename).stem

    filename = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        filename
    )

    return filename.lower().strip("_")


def is_answerable(expected_file):

    if pd.isna(expected_file):
        return False

    value = str(expected_file).strip().lower()

    unanswerable_values = {
        "",
        "none",
        "nan",
        "null",
        "na",
        "n/a",
        "unanswerable",
        "-"
    }

    return value not in unanswerable_values

#
#Semantic retrieval with a keyword-based method.

def get_words(text):

    words = set(
        re.findall(
            r"[a-z]+",
            str(text).lower()
        )
    )

    # Remove the mock LLM stop words
    words = words - mock_llm.STOP

    return words


def keyword_baseline(question):

    question_words = get_words(question)

    best_source = None
    best_score = -1

    # Sort filenames alphabetically.
    # This ensures ties go to the alphabetically first file.
    for source in sorted(policy_texts.keys(), key=str.lower):

        policy_words = get_words(policy_texts[source])

        shared_words = question_words.intersection(
            policy_words
        )

        score = len(shared_words)

        if score > best_score:

            best_score = score

            best_source = source

    return best_source, best_score


retrieval_records = []

for _, row in eval_df.iterrows():

    question = str(row["question"])

    expected_file = row["expected_file"]

    answerable = is_answerable(expected_file)

    # Semantic retrieval
    retrieved = retrieve(question, k=3)

    if retrieved:

        top1_source = retrieved[0]["source"]

        top1_similarity = retrieved[0]["similarity"]

    else:

        top1_source = None

        top1_similarity = None

    # Check whether the correct file appears in the top 3
    if answerable:

        expected_normalised = normalise_source(expected_file)

        retrieved_sources = [
            normalise_source(item["source"])
            for item in retrieved
        ]

        hit_at_3 = (
            expected_normalised in retrieved_sources
        )

        top1_correct = (
            normalise_source(top1_source)
            == expected_normalised
            if top1_source else False
        )

    else:

        hit_at_3 = None

        top1_correct = None

    # Keyword baseline
    baseline_source, baseline_count = keyword_baseline(
        question
    )

    if answerable:

        baseline_correct = (
            normalise_source(baseline_source)
            == normalise_source(expected_file)
        )

    else:

        baseline_correct = None

    retrieval_records.append({

        "question": question,

        "expected_file": expected_file,

        "answerable": answerable,

        "top1_source": top1_source,

        "top1_similarity": top1_similarity,

        "hit_at_3": hit_at_3,

        "top1_correct": top1_correct,

        "baseline_source": baseline_source,

        "baseline_count": baseline_count,

        "baseline_correct": baseline_correct,

        "retrieved": retrieved

    })

# Aggregate retrieval evaluation

answerable_metric_records = [
    r for r in retrieval_records
    if r["answerable"]
]

top3_hits = sum(
    r["hit_at_3"] for r in answerable_metric_records
)

top1_hits = sum(
    r["top1_correct"] for r in answerable_metric_records
)

keyword_hits = sum(
    r["baseline_correct"] for r in answerable_metric_records
)

print("\n========== FINAL RETRIEVAL METRICS ==========")

print("Top-3 file hits:", top3_hits, "/ 12")

print("Top-1 file hits:", top1_hits, "/ 12")

print("Keyword baseline:", keyword_hits, "/ 12")

#==================================
#Step-4: d - Calibrate and ground
#==================================

# Separate answerable and unanswerable questions

answerable_records = [
    record for record in retrieval_records
    if record["answerable"]
]

unanswerable_records = [
    record for record in retrieval_records
    if not record["answerable"]
]


# Collect top-1 similarities

answerable_similarities = [
    record["top1_similarity"]
    for record in answerable_records
    if record["top1_similarity"] is not None
]

unanswerable_similarities = [
    record["top1_similarity"]
    for record in unanswerable_records
    if record["top1_similarity"] is not None
]


print("\nAnswerable similarity count:",
      len(answerable_similarities))

print("Unanswerable similarity count:",
      len(unanswerable_similarities))

minimum_answerable = min(answerable_similarities)

maximum_unanswerable = max(unanswerable_similarities)

threshold = (
    minimum_answerable + maximum_unanswerable
) / 2

margin = minimum_answerable - maximum_unanswerable


print("\n========== THRESHOLD CALIBRATION ==========")

print(
    "Minimum answerable similarity:",
    round(minimum_answerable, 4)
)

print(
    "Maximum unanswerable similarity:",
    round(maximum_unanswerable, 4)
)

print(
    "Rejection threshold:",
    round(threshold, 4)
)

print(
    "Separation margin:",
    round(margin, 4)
)


POLICY_SYSTEM_PROMPT = (
    "POLICY ASSISTANT. "
    "Answer using only the context below. "
    "If the context does not contain enough information, "
    "say exactly: I don't have enough information to answer that."
)


def answer(question, retrieved_results=None):

    # Retrieve the top 3 chunks if not already supplied
    if retrieved_results is None:

        retrieved_results = retrieve(question, k=3)

    # Preserve the retrieved source information
    sources = [

        {
            "source": item["source"],

            "similarity": item["similarity"],

            "chunk": item["chunk"]

        }

        for item in retrieved_results
    ]

    # No model call if there are no results
    if not retrieved_results:

        return FALLBACK, sources

    # Reject results below the threshold
    best_similarity = retrieved_results[0]["similarity"]

    if best_similarity < threshold:

        return FALLBACK, sources

    # Format the three retrieved chunks
    context_parts = []

    for item in retrieved_results:

        context_parts.append(

            f"[{item['source']}]\n{item['text']}"

        )

    context = "\n\n".join(context_parts)

    # Construct the exact user-message format
    user_message = (

        "CONTEXT:\n"

        + context

        + "\nQUESTION:\n"

        + question

    )

    # Exactly two messages
    messages = [

        {
            "role": "system",
            "content": POLICY_SYSTEM_PROMPT
        },

        {
            "role": "user",
            "content": user_message
        }

    ]

    # Call the mock LLM
    response = call_llm(messages)

    return response, sources


def ungrounded_answer(question):

    messages = [

        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },

        {
            "role": "user",
            "content": question
        }

    ]

    response = call_llm(messages)
    return response


mock_llm.reset()

rag_results = []

for record in retrieval_records:

    question = record["question"]

    # Grounded response
    grounded_response, sources = answer(
        question,
        retrieved_results=record["retrieved"]
    )

    # Ungrounded response
    ungrounded_response = ungrounded_answer(
        question
    )

    rag_results.append({

        "question": question,

        "expected_file": record["expected_file"],

        "top1_source": record["top1_source"],

        "top1_similarity": record["top1_similarity"],

        "hit_at_3": record["hit_at_3"],

        "grounded_answer": grounded_response,

        "ungrounded_answer": ungrounded_response

    })

    print("\n================================")

    print("Question:", question)

    print(
        "Top-1 similarity:",
        round(record["top1_similarity"], 4)
    )

    print("Grounded answer:", grounded_response)

    print("Sources:", sources)

    print("Ungrounded answer:", ungrounded_response)


    rag_eval_df = pd.DataFrame(

    rag_results,

    columns=[

        "question",

        "expected_file",

        "top1_source",

        "top1_similarity",

        "hit_at_3",

        "grounded_answer",

        "ungrounded_answer"

    ]

)

rag_eval_df.to_csv(
    OUTPUT_DIR / "rag_eval.csv",
    index=False
)

print("\nRAG evaluation saved successfully.")

print("File:", OUTPUT_DIR / "rag_eval.csv")

print("Shape:", rag_eval_df.shape)

print("\nFirst five results:")

print(rag_eval_df.head())



print("\n========== GROUNDING EVALUATION ==========")

# Check unanswerable fallback
fallback_count = sum(
    record["grounded_answer"] == FALLBACK
    for record in rag_results
    if not is_answerable(record["expected_file"])
)

print(
    "Unanswerable questions receiving fallback:",
    fallback_count,
    "out of 4"
)


# Check the number of unique ungrounded answers
ungrounded_unique = rag_eval_df[
    "ungrounded_answer"
].nunique()

print(
    "Unique ungrounded answers:",
    ungrounded_unique
)

print(
    "Total ungrounded answers:",
    len(rag_eval_df)
)


EXPECTED_FACTS = {

    # Optional:
    # "Exact question from policy_eval.csv":
    #     "Distinctive expected fact copied from the policy file"

}


def normalise_fact_text(text):

    return re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip().lower()


def get_expected_fact(record, row_index):

    # Use an expected_fact column if your input CSV has one
    if "expected_fact" in eval_df.columns:

        value = eval_df.iloc[row_index]["expected_fact"]

        if pd.notna(value) and str(value).strip():

            return str(value).strip()

    # Otherwise use a manually supplied question-to-fact mapping
    return EXPECTED_FACTS.get(record["question"])


def fact_in_top_chunks(expected_fact, retrieved):

    if not expected_fact:
        return None

    phrase = normalise_fact_text(expected_fact)

    return any(

        phrase in normalise_fact_text(item["text"])

        for item in retrieved

    )


def fact_in_answer(expected_fact, generated_answer):

    if not expected_fact:
        return None

    phrase = normalise_fact_text(expected_fact)

    answer_text = normalise_fact_text(generated_answer)

    return phrase in answer_text


# 400/60 expected fact verification

top3_fact_hits_400 = []

grounded_fact_hits_400 = []

for index, record in enumerate(retrieval_records):

    if not record["answerable"]:
        continue

    expected_fact = get_expected_fact(record, index)

    if expected_fact is None:
        print("Missing expected fact:", record["question"])
        continue

    # Check expected fact in the retrieved top 3 chunks
    top3_fact_hits_400.append(
        fact_in_top_chunks(
            expected_fact,
            record["retrieved"]
        )
    )

    # Check expected fact in the grounded answer
    grounded_fact_hits_400.append(
        fact_in_answer(
            expected_fact,
            rag_results[index]["grounded_answer"]
        )
    )


print("\n========== 400/60 FACT VERIFICATION ==========")

print(
    "Expected facts in top 3:",
    sum(top3_fact_hits_400),
    "out of",
    len(top3_fact_hits_400)
)

print(
    "Grounded answers containing expected facts:",
    sum(grounded_fact_hits_400),
    "out of",
    len(grounded_fact_hits_400)
)


#==============================================
#Step-4: e - Compare smaller chunks (200/30)
#===============================================

policy_collection_small, chunks_200, counts_200 = build_collection(

    size=200,

    overlap=30,

    collection_name="policy_200_30"

)


print("\n========== SMALL CHUNK EXPERIMENT ==========")

print("\nChunk counts:")

for source, count in counts_200.items():

    print(source, ":", count)


print(
    "\nTotal chunks:",
    policy_collection_small.count()
)


small_chunk_results = []

small_top3_fact_hits = []

small_grounded_fact_hits = []

small_top3_file_hits = []

for index, record in enumerate(retrieval_records):

    if not record["answerable"]:
        continue

    question = record["question"]

    # Retrieve from the smaller-chunk collection
    retrieved_small = retrieve(

        question,

        k=3,

        collection_to_search=policy_collection_small

    )

    expected_file = record["expected_file"]

    expected_normalised = normalise_source(expected_file)

    # Check the expected file among the top 3
    retrieved_sources = [

        normalise_source(item["source"])

        for item in retrieved_small

    ]

    file_hit = expected_normalised in retrieved_sources

    small_top3_file_hits.append(file_hit)

    # Use the same calibrated threshold as the 400/60 experiment
    grounded_response, sources = answer(

        question,

        retrieved_results=retrieved_small

    )

    expected_fact = get_expected_fact(record, index)

    # Exact fact-level checks, when gold facts are available
    if expected_fact is not None:

        small_top3_fact_hits.append(

            fact_in_top_chunks(
                expected_fact,
                retrieved_small
            )

        )

        small_grounded_fact_hits.append(

            fact_in_answer(
                expected_fact,
                grounded_response
            )

        )

    small_chunk_results.append({

        "question": question,

        "expected_file": expected_file,

        "retrieved": retrieved_small,

        "grounded_answer": grounded_response,

        "sources": sources

    })


print("\n========== 200/30 EVALUATION ==========")

print(
    "Total chunks:",
    policy_collection_small.count()
)

print(
    "Correct file among top 3:",
    sum(small_top3_file_hits),
    "out of",
    len(small_top3_file_hits)
)


if small_top3_fact_hits:

    print(
        "Correct facts present in top 3 chunks:",
        sum(small_top3_fact_hits),
        "out of",
        len(small_top3_fact_hits)
    )

    print(
        "Grounded answers containing expected facts:",
        sum(small_grounded_fact_hits),
        "out of",
        len(small_grounded_fact_hits)
    )

else:

    print(
        "Exact fact-level results require the expected fact "
        "phrases in EXPECTED_FACTS or policy_eval.csv."
    )

