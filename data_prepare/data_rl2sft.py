import os
import json
import argparse
from tqdm import tqdm

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def process_one_file(in_path: str, out_path: str):
    with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except Exception:
                print(f"skip: {line[:100]}")
                continue

            images = data.get("images", [])
            messages = data.get("messages", [])
            solution = data.get("solution", "").strip()

            if not messages or not isinstance(messages, list):
                print(f"skip message: {line[:80]}")
                continue

            user_msg = messages[0]
            if not isinstance(user_msg, dict) or "role" not in user_msg or "content" not in user_msg:
                print(f"skip unusual data: {line[:80]}")
                continue

            new_messages = [
                {"role": "user", "content": user_msg["content"]},
                {"role": "assistant", "content": solution},
            ]

            new_item = {"messages": new_messages, "images": images}

            f_out.write(json.dumps(new_item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Convert dataset with 'solution' to SFT format jsonl")
    parser.add_argument("--input_dir", type=str, help="original jsonl path")
    parser.add_argument("--output_dir", type=str, help="output path")
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    files = [f for f in os.listdir(args.input_dir) if f.endswith(".jsonl") and not f.startswith("._")]

    for fname in tqdm(files, desc="Converting"):
        in_path = os.path.join(args.input_dir, fname)
        out_name = fname.replace(".jsonl", "_sft.jsonl")
        out_path = os.path.join(args.output_dir, out_name)
        process_one_file(in_path, out_path)

    print("Done!", args.output_dir)


if __name__ == "__main__":
    main()