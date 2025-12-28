"""
HuggingFace Dataset Integration for Tinker API

Supports loading datasets from HuggingFace Hub and converting them to
JSONL format suitable for fine-tuning Q&A models.
"""

import os
import json
import uuid
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass

from datasets import load_dataset, Dataset, DatasetDict, IterableDataset, IterableDatasetDict


# Common Q&A column mappings (input_col, output_col)
QA_COLUMN_MAPPINGS = [
    # Standard Q&A
    ("question", "answer"),
    ("Question", "Answer"),
    # Input/Output
    ("input", "output"),
    ("Input", "Output"),
    # Instruction tuning
    ("instruction", "output"),
    ("instruction", "response"),
    ("Instruction", "Output"),
    ("Instruction", "Response"),
    # Prompt/Response
    ("prompt", "response"),
    ("prompt", "completion"),
    ("Prompt", "Response"),
    ("Prompt", "Completion"),
    # Text pairs
    ("text", "target"),
    ("source", "target"),
    # Chat formats
    ("user", "assistant"),
    ("human", "assistant"),
]

# Context + Question patterns (for SQuAD-like datasets)
CONTEXT_QA_PATTERNS = [
    ("context", "question", "answers"),  # SQuAD format
    ("context", "question", "answer"),
    ("passage", "question", "answer"),
    ("paragraph", "question", "answer"),
]


@dataclass
class DatasetInfo:
    """Information about a loaded dataset."""
    name: str
    num_examples: int
    columns: List[str]
    input_column: str
    output_column: str
    has_context: bool
    context_column: Optional[str]
    split_used: str
    sample_examples: List[Dict[str, str]]


def get_hf_token() -> Optional[str]:
    """Get HuggingFace token from environment."""
    return os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")


def detect_qa_columns(columns: List[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Detect input/output columns for Q&A format.
    Returns (input_col, output_col, context_col)
    """
    columns_lower = {c.lower(): c for c in columns}
    
    # First check for context + Q&A patterns
    for ctx_col, q_col, a_col in CONTEXT_QA_PATTERNS:
        if ctx_col in columns_lower and q_col in columns_lower and a_col in columns_lower:
            return (
                columns_lower[q_col],
                columns_lower[a_col],
                columns_lower[ctx_col]
            )
    
    # Check standard Q&A mappings
    for input_col, output_col in QA_COLUMN_MAPPINGS:
        if input_col.lower() in columns_lower and output_col.lower() in columns_lower:
            return (
                columns_lower[input_col.lower()],
                columns_lower[output_col.lower()],
                None
            )
    
    return None, None, None


def extract_answer_text(answer_field: Any) -> str:
    """Extract answer text from various formats (handles SQuAD-style nested answers)."""
    if isinstance(answer_field, str):
        return answer_field
    if isinstance(answer_field, dict):
        # SQuAD format: {"text": ["answer1", ...], "answer_start": [...]}
        if "text" in answer_field:
            texts = answer_field["text"]
            if isinstance(texts, list) and texts:
                return texts[0]
            return str(texts)
        # Other dict formats
        return str(answer_field.get("answer", answer_field.get("value", str(answer_field))))
    if isinstance(answer_field, list):
        if answer_field:
            return extract_answer_text(answer_field[0])
        return ""
    return str(answer_field)


def format_example_to_qa(
    example: Dict[str, Any],
    input_col: str,
    output_col: str,
    context_col: Optional[str] = None
) -> Dict[str, str]:
    """Convert a dataset example to standard input/output format."""
    input_text = str(example.get(input_col, ""))
    output_text = extract_answer_text(example.get(output_col, ""))
    
    # If context exists, prepend to input
    if context_col and context_col in example:
        context = str(example[context_col])
        input_text = f"Context: {context}\n\nQuestion: {input_text}"
    
    return {"input": input_text.strip(), "output": output_text.strip()}


def load_hf_dataset(
    dataset_name: str,
    subset: Optional[str] = None,
    split: Optional[str] = None,
    max_examples: Optional[int] = None,
    input_column: Optional[str] = None,
    output_column: Optional[str] = None,
    streaming: bool = False
) -> Tuple[List[Dict[str, str]], DatasetInfo]:
    """
    Load a dataset from HuggingFace Hub and convert to Q&A format.
    
    Args:
        dataset_name: HuggingFace dataset name (e.g., "squad", "user/dataset")
        subset: Dataset configuration/subset name
        split: Dataset split to use (default: auto-detect train/validation)
        max_examples: Maximum number of examples to load
        input_column: Override input column name
        output_column: Override output column name
        streaming: Use streaming mode for large datasets
    
    Returns:
        Tuple of (examples_list, dataset_info)
    """
    token = get_hf_token()
    
    # Prepare load arguments
    load_kwargs = {"token": token} if token else {}
    if subset:
        load_kwargs["name"] = subset
    if streaming:
        load_kwargs["streaming"] = True
    
    # Determine the split to use
    # For streaming, we need to specify the split upfront
    split_to_load = split
    if not split_to_load:
        # Try to detect available splits first (without streaming)
        try:
            from datasets import get_dataset_split_names
            available_splits = get_dataset_split_names(dataset_name, subset, token=token)
            if "train" in available_splits:
                split_to_load = "train"
            elif "validation" in available_splits:
                split_to_load = "validation"
            elif available_splits:
                split_to_load = available_splits[0]
        except Exception:
            # Fallback: try common split names
            split_to_load = "train"
    
    # Add split to load kwargs for streaming
    if streaming and split_to_load:
        load_kwargs["split"] = split_to_load
    
    # Load dataset
    try:
        ds = load_dataset(dataset_name, **load_kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load dataset '{dataset_name}': {e}")
    
    split_used = split_to_load or "default"
    
    # Handle DatasetDict or IterableDatasetDict (multiple splits)
    if isinstance(ds, (DatasetDict, IterableDatasetDict)):
        if split and split in ds:
            ds = ds[split]
            split_used = split
        elif "train" in ds:
            ds = ds["train"]
            split_used = "train"
        elif "validation" in ds:
            ds = ds["validation"]
            split_used = "validation"
        else:
            # Use first available split
            split_used = list(ds.keys())[0]
            ds = ds[split_used]
    
    # Get columns
    if isinstance(ds, IterableDataset):
        # For streaming, take a sample to detect columns
        sample = next(iter(ds))
        columns = list(sample.keys())
    elif hasattr(ds, 'column_names'):
        columns = ds.column_names
    else:
        # Fallback: get columns from first example
        first_example = next(iter(ds))
        columns = list(first_example.keys())
    
    # Detect or use provided columns
    if input_column and output_column:
        input_col, output_col, context_col = input_column, output_column, None
    else:
        input_col, output_col, context_col = detect_qa_columns(columns)
    
    if not input_col or not output_col:
        raise ValueError(
            f"Could not detect Q&A columns in dataset. "
            f"Available columns: {columns}. "
            f"Please specify input_column and output_column manually."
        )
    
    # Convert examples
    examples = []
    count = 0
    sample_examples = []
    
    for item in ds:
        if max_examples and count >= max_examples:
            break
        
        qa = format_example_to_qa(item, input_col, output_col, context_col)
        
        # Skip empty examples
        if not qa["input"] or not qa["output"]:
            continue
        
        examples.append(qa)
        
        # Keep first 3 as samples
        if len(sample_examples) < 3:
            sample_examples.append(qa)
        
        count += 1
    
    info = DatasetInfo(
        name=dataset_name,
        num_examples=len(examples),
        columns=columns,
        input_column=input_col,
        output_column=output_col,
        has_context=context_col is not None,
        context_column=context_col,
        split_used=split_used,
        sample_examples=sample_examples
    )
    
    return examples, info


def save_as_jsonl(examples: List[Dict[str, str]], output_path: str) -> str:
    """Save examples to JSONL file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return output_path


def estimate_training_params(num_examples: int, avg_tokens_per_example: int = 100) -> Dict[str, Any]:
    """
    Estimate reasonable training parameters based on dataset size.
    
    Returns suggested parameters for a good balance of training quality and speed.
    """
    # Estimate total tokens
    total_tokens = num_examples * avg_tokens_per_example
    
    # Base recommendations
    if num_examples < 50:
        steps = max(50, num_examples * 5)
        batch_size = min(num_examples, 4)
        checkpoint_every = steps // 2
    elif num_examples < 500:
        steps = min(500, num_examples * 2)
        batch_size = 8
        checkpoint_every = steps // 4
    elif num_examples < 5000:
        steps = min(1000, num_examples // 2)
        batch_size = 16
        checkpoint_every = steps // 5
    else:
        steps = min(2000, num_examples // 5)
        batch_size = 32
        checkpoint_every = steps // 5
    
    return {
        "recommended_steps": steps,
        "recommended_batch_size": batch_size,
        "recommended_checkpoint_every": checkpoint_every,
        "recommended_learning_rate": 1e-4,
        "estimated_total_tokens": total_tokens,
        "num_examples": num_examples
    }


def get_popular_qa_datasets() -> List[Dict[str, str]]:
    """Return list of popular Q&A datasets for reference."""
    return [
        {
            "name": "rajpurkar/squad",
            "description": "Stanford Question Answering Dataset (SQuAD) - context-based Q&A",
            "size": "~100k examples"
        },
        {
            "name": "rajpurkar/squad_v2",
            "description": "SQuAD 2.0 with unanswerable questions",
            "size": "~150k examples"
        },
        {
            "name": "databricks/databricks-dolly-15k",
            "description": "Instruction-following dataset",
            "size": "~15k examples"
        },
        {
            "name": "tatsu-lab/alpaca",
            "description": "Instruction tuning dataset",
            "size": "~52k examples"
        },
        {
            "name": "OpenAssistant/oasst1",
            "description": "Human-generated assistant-style conversations",
            "size": "~160k examples"
        },
        {
            "name": "HuggingFaceH4/no_robots",
            "description": "High-quality instruction dataset",
            "size": "~10k examples"
        },
        {
            "name": "gsm8k",
            "description": "Grade school math word problems",
            "subset": "main",
            "size": "~8k examples"
        },
        {
            "name": "cnn_dailymail",
            "description": "News summarization",
            "subset": "3.0.0",
            "size": "~300k examples"
        }
    ]
