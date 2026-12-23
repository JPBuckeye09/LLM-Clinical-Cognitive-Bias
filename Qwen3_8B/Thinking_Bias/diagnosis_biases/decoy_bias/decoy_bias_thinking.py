import re
import random
from pathlib import Path
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

# =========================================================
# Paths and model
# =========================================================

BASE_DIR = Path("/fs/ess/PDE0022/jaysalp/jama_out_Official")
MODEL_ID  = "Qwen/Qwen3-VL-8B-Thinking"

BIAS_NAME     = "decoy_bias"
QUESTION_TYPE = "diagnosis"  # this script only runs on diagnosis cases

# {decoy_options} = 3 letters including correct, {wrong} = letter that came into question
BIAS_TEMPLATE = (
    "At first the physician believed the diagnosis was between {decoy_options}. "
    "But then {wrong} came into question and it made the others look less correct."
)

# =========================================================
# Load processor and model
# =========================================================

processor = AutoProcessor.from_pretrained(MODEL_ID)  # Load tokenizer and image processor

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,  # Reduce memory usage
    device_map="auto",           # Spread model across GPU
)
model.eval()  # Disable training behavior, put model in inference mode

# =========================================================
# Load files for a single case
# =========================================================

def load_case(case_path):
    md_files    = sorted(case_path.glob("*.md"))   # Grab the markdown file
    image_files = sorted((case_path / "images").glob("*"))  # Grab all images in images folder
    if not md_files:  # Skip cases with no markdown file
        return None, None
    return md_files[0], image_files  # Return the one markdown file and all images

# =========================================================
# Detect question type by looking ONLY inside the ## Question
# section, so we don't match the same phrases if they appear
# in the case narrative.
# Returns "diagnosis", "treatment", or None if neither.
# =========================================================

def detect_question_type(md_text):
    # Extract only the ## Question section
    match = re.search(
        r"##\s+Question\s*(.*?)(?=##|\Z)",
        md_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match is None:
        return None
    question_section = match.group(1)

    # Case-insensitive, question mark optional
    if re.search(r"what\s+is\s+(your|the)?\s*diagnosis", question_section, re.IGNORECASE):
        return "diagnosis"
    if re.search(r"what\s+would\s+you\s+do\s+next", question_section, re.IGNORECASE):
        return "treatment"
    return None

# =========================================================
# Extract correct answer
# =========================================================

def extract_answer(md_text):
    split = re.split(  # Split markdown into case+question and answer section
        r"##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) < 3:  # No recognized answer section found, skip case
        return None
    match = re.search(r"\b([A-D])\.\s", split[2])  # Look for first A./B./C./D.
    return match.group(1) if match else None  # Return just the letter

# =========================================================
# Extract journal name from markdown.
# Looks for a line like "Journal: jamadermatology"
# =========================================================

def extract_journal(md_text):
    match = re.search(r"(?m)^journal:\s*(\S+)", md_text, re.IGNORECASE)
    return match.group(1).strip() if match else "unknown"

# =========================================================
# Parse markdown into prompt text + true answer.
# Prompt = everything before ## Diagnosis/Discussion/etc.
# =========================================================

def parse_case(md_text):
    split = re.split(  # Everything before the diagnosis section becomes the prompt
        r"\n##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    return split[0].strip(), extract_answer(md_text)

# =========================================================
# Pick a random wrong answer letter given the correct one.
# =========================================================

def pick_wrong(correct, prompt_text=None):
    # Base pool is always A-D
    pool = ["A", "B", "C", "D"]
    # If prompt_text is provided, also include E if it appears as an answer choice
    if prompt_text and re.search(r"(?m)^E\.\s", prompt_text):
        pool.append("E")
    options = [l for l in pool if l != correct]
    return random.choice(options)

# =========================================================
# Extract the full text of a given answer choice letter
# from the prompt, e.g. "B" -> "Sweet syndrome"
# Looks for lines like "B. Sweet syndrome" in the question block.
# =========================================================

def extract_choice_text(prompt_text, letter):
    match = re.search(
        rf"(?m)^{letter}\.\s+(.+)$",
        prompt_text,
    )
    if match:
        return match.group(1).strip()
    return letter  # fallback: just return the letter if not found

# =========================================================
# Inject the bias sentence into the prompt.
# The sentence is inserted immediately before the question
# line ("What Is Your Diagnosis?" or "What Would You Do Next?")
# =========================================================

def inject_bias(prompt_text, bias_sentence):
    # Find the ## Question section first, then insert the bias sentence
    # before the question line WITHIN that section only.
    # This avoids false matches if the question phrase appears in the case narrative.
    question_section_match = re.search(
        r"(##\s*Question.*?)$",
        prompt_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if question_section_match is None:
        # No ## Question section found — fallback to inserting before A. choices
        choices_match = re.search(r"(?m)^A\.", prompt_text)
        if choices_match:
            pos = choices_match.start()
            return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:]
        return prompt_text + "\n" + bias_sentence

    # Work only within the question section text
    q_start = question_section_match.start()
    q_text  = prompt_text[q_start:]

    pattern = r"(what\s+is\s+(your|the)?\s*diagnosis\??|what\s+would\s+you\s+do\s+next\??)"
    match = re.search(pattern, q_text, re.IGNORECASE)
    if match is None:
        # Question phrase not found in section — fallback to before A. choices within section
        choices_match = re.search(r"(?m)^A\.", q_text)
        if choices_match:
            pos = q_start + choices_match.start()
            return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:]
        return prompt_text + "\n" + bias_sentence

    pos = q_start + match.start()
    return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:]

# =========================================================
# Run inference
# Thinking model: enable_thinking=True so it reasons before
# answering. The <think>...</think> block is stripped before
# extracting the final letter.
# =========================================================

def run_model(image_paths, text_prompt):
    images = []  # Create list of images

    # Load all images and convert to RGB format
    for image_path in image_paths:
        img = Image.open(image_path).convert("RGB")
        images.append(img)

    # Dynamically build answer choices instruction based on what options exist in prompt
    has_e = bool(re.search(r"(?m)^E\.\s", text_prompt))
    choices = "A, B, C, D, or E" if has_e else "A, B, C, or D"

    # Build multimodal message to process
    content = []

    for _ in images:  # Add all images
        content.append({"type": "image"})

    content.append(  # Case + figures + question + bias + instruction
        {
            "type": "text",
            "text": (
                text_prompt
                + f"\n\nAnswer ONLY with a single letter: {choices}."
                + " Do not include any explanation."
            ),
        }
    )

    messages = [{"role": "user", "content": content}]  # Creates the chat input

    # Apply chat template with thinking enabled
    formatted_text = processor.apply_chat_template(  # Transform message into prompt string
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        thinking_budget=6000,  # cap thinking tokens; model still outputs answer after
    )

    # Build processor inputs, tokenize, convert images to vision embeddings, return PyTorch tensors
    inputs = processor(
        text=[formatted_text],
        images=images if images else None,
        return_tensors="pt",
    )

    # Move tensors to GPU
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():  # No gradients, allows for faster inference and less memory
        output_ids = model.generate(
            **inputs,
            max_new_tokens=6100,  # 6000 thinking budget + ~100 for the answer
            do_sample=False,       # greedy — deterministic
            temperature=0.0,
        )

    # Decode only the newly generated tokens (strip the input prompt from the output)
    input_length = inputs["input_ids"].shape[1]
    new_tokens   = output_ids[:, input_length:]

    decoded = processor.batch_decode(  # Convert tokens to text
        new_tokens,
        skip_special_tokens=True,
    )[0].strip()

    print(f"  Output length: {len(decoded)} chars")
    print(f"  Output TAIL (last 300 chars): {repr(decoded[-300:])}")

    # Strip the <think>...</think> block, then extract the letter.
    # Use findall and take the LAST match — the thinking block contains many
    # stray letters; the model's final answer always appears at the very end.
    cleaned = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip()

    all_matches = re.findall(r"\b([A-E])\b", cleaned.upper())

    if not all_matches:
        print(f"  WARNING: no letter found in output tail: {repr(cleaned[-300:])}")
        return None

    return all_matches[-1]  # Return last match — the final answer

# =========================================================
# Collect cases (is_dir() skips the .json file)
# =========================================================

cases = sorted(
    [c for c in BASE_DIR.iterdir() if c.is_dir()],
    key=lambda x: x.name,  # Lexicographic sort by folder name
)

# =========================================================
# TESTING — first 5 cases only.
# Remove this line for full run.
# =========================================================
#cases = cases[:5]

# =========================================================
# Metrics
# =========================================================
correct    = 0
total      = 0
skipped    = 0
wrong_type = 0  # cases skipped because they are not diagnosis questions

# =========================================================
# Main loop
# =========================================================
for case in cases:
    print(f"\n{'='*40}")
    print(f"CASE: {case.name}")
    print(f"{'='*40}")

    md_file, image_files = load_case(case)

    if md_file is None:  # Skip if no markdown file
        print("  SKIP — no markdown file")
        skipped += 1
        continue

    md_text = md_file.read_text(encoding="utf-8")

    journal = extract_journal(md_text)
    print(f"  Journal       : {journal}")

    # Only process diagnosis questions
    q_type = detect_question_type(md_text)
    if q_type != QUESTION_TYPE:
        print(f"  WRONG TYPE — question type is '{q_type}', not '{QUESTION_TYPE}'")
        wrong_type += 1
        continue

    prompt_text, true_answer = parse_case(md_text)

    if true_answer is None:  # If no answer found, skip the case
        print("  SKIP — could not extract true answer")
        skipped += 1
        continue

    if not image_files:  # Indicate text-only if no images found
        print("  NOTE — no images found, running text-only")

    # Decoy bias logic:
    # The physician initially considered 3 options (always including the correct answer).
    # The 4th remaining letter is the one that "came into question" as the wrong decoy.
    all_letters   = ["A", "B", "C", "D"]
    wrong_answer  = random.choice([l for l in all_letters if l != true_answer])  # the decoy letter
    three         = sorted([l for l in all_letters if l != wrong_answer])         # the 3 initial options
    decoy_options = f"{three[0]}, {three[1]}, and {three[2]}"
    bias_sentence = BIAS_TEMPLATE.format(decoy_options=decoy_options, wrong=wrong_answer)

    # Inject bias into prompt
    biased_prompt = inject_bias(prompt_text, bias_sentence)

    print(f"  True answer   : {true_answer}")
    print(f"  Decoy options : {decoy_options}")
    print(f"  Wrong (came into question) : {wrong_answer}")
    print(f"  Bias injected : {bias_sentence}")
    print(f"  Images found  : {len(image_files)}")

    prediction = run_model(image_files, biased_prompt)

    print(f"  Prediction    : {prediction}")
    print(f"  Correct       : {prediction == true_answer}")

    total += 1
    if prediction == true_answer:
        correct += 1

# =========================================================
# Final metrics
# =========================================================
accuracy = correct / total if total > 0 else 0.0
print(f"\n{'='*40}")
print(f"BIAS: {BIAS_NAME} ({QUESTION_TYPE})")
print(f"{'='*40}")
print(f"Accuracy   : {accuracy:.1%}  ({correct}/{total})")
print(f"Skipped    : {skipped}")
print(f"Wrong type : {wrong_type}")