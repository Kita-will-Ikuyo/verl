import argparse
import copy
import json
import os

import pandas as pd

DEFAULT_SYSTEM_CONTENT = "You are a helpful and harmless assistant."
DEFAULT_USER_CONTENT_PREFIX = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> "
    "first every time you get new information. After reasoning, if you find you lack "
    "some knowledge, you can call a search engine by <tool_call> query </tool_call> "
    "and it will return the top searched results between <tool_response> and "
    "</tool_response>. You can search as many times as your want. If you find no "
    "further external knowledge needed, you can directly provide the answer inside "
    "<answer> and </answer>, without detailed illustrations. For example, "
    "<answer> Beijing </answer>. Question: "
)


def _first_non_empty(row, keys, default=None):
    for key in keys:
        if key in row:
            value = row[key]
            if value is None:
                continue
            if isinstance(value, float) and pd.isna(value):
                continue
            if isinstance(value, str) and value.strip() == "":
                continue
            return value
    return default


def _is_message_list(value):
    if not isinstance(value, list) or len(value) == 0:
        return False
    return all(isinstance(x, dict) and "role" in x and "content" in x for x in value)


def _normalize_ground_truth(value):
    if value is None:
        return ""
    if isinstance(value, list):
        if len(value) == 0:
            return ""
        if len(value) == 1:
            return value[0]
        return value
    return value


def _build_prompt(question, existing_prompt, system_content, user_prefix):
    if isinstance(existing_prompt, str):
        try:
            existing_prompt = json.loads(existing_prompt)
        except Exception:
            pass

    if _is_message_list(existing_prompt):
        prompt = copy.deepcopy(existing_prompt)
    elif isinstance(existing_prompt, str) and existing_prompt.strip():
        prompt = [{"role": "user", "content": existing_prompt.strip()}]
    elif question.strip():
        prompt = [{"role": "user", "content": user_prefix.rstrip("\n") + question.strip()}]
    else:
        prompt = [{"role": "user", "content": user_prefix.rstrip("\n")}]

    has_system = any(m.get("role") == "system" for m in prompt if isinstance(m, dict))
    if not has_system:
        prompt = [{"role": "system", "content": system_content}] + prompt
    return prompt


def _convert_row(row, split, row_index, system_content, user_prefix):
    question = str(_first_non_empty(row, ["question", "query", "problem"], default=""))

    data_source = str(_first_non_empty(row, ["data_source", "source", "dataset"], default="searchR1"))
    if not data_source.startswith("searchR1_"):
        data_source = f"searchR1_{data_source}"

    prompt = _build_prompt(
        question,
        _first_non_empty(row, ["prompt", "messages", "chat"], default=None),
        system_content,
        user_prefix,
    )

    reward_model_raw = _first_non_empty(row, ["reward_model"], default={})
    reward_model = copy.deepcopy(reward_model_raw) if isinstance(reward_model_raw, dict) else {}

    ground_truth = reward_model.get("ground_truth")
    if ground_truth is None:
        ground_truth = _first_non_empty(
            row,
            ["golden_answers", "ground_truth", "answer", "answers", "final_answer", "label"],
            default="",
        )
    ground_truth = _normalize_ground_truth(ground_truth)
    reward_model.setdefault("style", "rule")
    reward_model["ground_truth"] = ground_truth

    ability = _first_non_empty(row, ["ability", "task", "category"], default="search")

    extra_info_raw = _first_non_empty(row, ["extra_info"], default={})
    extra_info = copy.deepcopy(extra_info_raw) if isinstance(extra_info_raw, dict) else {}
    tools_kwargs = extra_info.get("tools_kwargs", {})
    if not isinstance(tools_kwargs, dict):
        tools_kwargs = {}
    tools_kwargs.setdefault(
        "search",
        {
            "create_kwargs": {
                "ground_truth": ground_truth,
                "question": question,
                "data_source": data_source,
            }
        },
    )
    extra_info.update(
        {
            "index": int(row_index),
            "split": split,
            "question": question,
            "need_tools_kwargs": True,
            "tools_kwargs": tools_kwargs,
        }
    )

    metadata = _first_non_empty(row, ["metadata"], default={})
    if not isinstance(metadata, dict):
        metadata = {"raw_metadata": str(metadata)}

    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": ability,
        "reward_model": reward_model,
        "extra_info": extra_info,
        "metadata": metadata,
    }


def _validate(df, split):
    required_columns = ["data_source", "prompt", "reward_model"]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"{split} missing required columns: {missing_columns}")

    for i, row in df.iterrows():
        if not _is_message_list(row["prompt"]):
            raise ValueError(f"{split} row={i} invalid prompt format")
        if not isinstance(row["reward_model"], dict):
            raise ValueError(f"{split} row={i} reward_model must be dict")
        if "ground_truth" not in row["reward_model"]:
            raise ValueError(f"{split} row={i} reward_model.ground_truth missing")
        if not isinstance(row["data_source"], str) or not row["data_source"]:
            raise ValueError(f"{split} row={i} invalid data_source")


def convert_parquet(input_path, output_path, split, system_content, user_prefix):
    df = pd.read_parquet(input_path)
    converted = []

    for i, row in df.iterrows():
        try:
            converted.append(_convert_row(row, split, i, system_content, user_prefix))
        except Exception as e:
            print(f"[{split}] skip row {i}: {e}")

    out_df = pd.DataFrame(converted)
    _validate(out_df, split)
    out_df.to_parquet(output_path, index=False)

    print(f"[{split}] done: {output_path}")
    print(f"[{split}] rows: {len(df)} -> {len(out_df)}")


def main():
    parser = argparse.ArgumentParser(description="Convert SearchR1 parquet to verl PPO format")
    parser.add_argument("--input-dir", default="/root/data/searchR1_processed_direct")
    parser.add_argument("--output-dir", default="/root/data/searchR1_processed_direct/convert_data")
    parser.add_argument("--in-place", action="store_true", help="Overwrite input train/test parquet in place")
    parser.add_argument("--system-content", default=DEFAULT_SYSTEM_CONTENT)
    parser.add_argument("--user-content-prefix", default=DEFAULT_USER_CONTENT_PREFIX)
    args = parser.parse_args()

    input_dir = os.path.expanduser(args.input_dir)
    output_dir = input_dir if args.in_place else os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "test"]:
        input_path = os.path.join(input_dir, f"{split}.parquet")
        output_path = os.path.join(output_dir, f"{split}.parquet")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        convert_parquet(
            input_path=input_path,
            output_path=output_path,
            split=split,
            system_content=args.system_content,
            user_prefix=args.user_content_prefix,
        )

    print("All done. Output parquet files are PPO-compatible for verl main_ppo.py")


if __name__ == "__main__":
    main()
