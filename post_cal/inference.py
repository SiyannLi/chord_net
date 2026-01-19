import json
import os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
from tqdm import tqdm

INPUT_JSONL = ""
OUTPUT_JSONL = ""

model_path = ''
print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(model_path)

def run_inference_one_sample(sample):

    user_msg = sample["messages"][0]["content"]
    prompt_text = user_msg

    reference = sample["messages"][1]["content"]

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": sample["images"][0]
                },
                {
                    "type": "text",
                    "text": prompt_text
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )
    inputs = inputs.to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=128)

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return {
        "prompt": prompt_text,
        "reference_answer": reference,
        "model_answer": output_text,
        "image": sample["images"][0],
    }


def main():
    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)

    print(f"Reading JSONL from {INPUT_JSONL}")
    print(f"Saving results to {OUTPUT_JSONL}")

    with open(INPUT_JSONL, "r", encoding="utf-8") as f_in, \
         open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:

        for line in tqdm(f_in, desc="Processing"):
            line = line.strip()
            if not line:
                continue

            try:
                sample = json.loads(line)
            except:
                continue

            result = run_inference_one_sample(sample)

            f_out.write(json.dumps(result, ensure_ascii=False) + "\n")

    print("All done!")


if __name__ == "__main__":
    main()