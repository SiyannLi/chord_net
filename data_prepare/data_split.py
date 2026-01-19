import os
import json
import random

def count_valid_lines(filepath):
    count = 0
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
                count += 1
            except:
                continue
    return count

def sample_jsonl(filepath):
    sampled = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except:
                continue

            if random.random() < 0.25:
                sampled.append(line)
    return sampled

def extract_jsonl(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if not filename.endswith(".jsonl"):
            continue

        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        total = count_valid_lines(input_path)

        sampled_items = sample_jsonl(input_path)

        print(f"extracted: {len(sampled_items)} ({len(sampled_items)/total*100:.1f}%)")

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in sampled_items:
                f.write(item + "\n")

        print(f"saved: {output_path}")

if __name__ == "__main__":
    INPUT_DIR = ""
    OUTPUT_DIR = ""
    extract_jsonl(INPUT_DIR, OUTPUT_DIR)