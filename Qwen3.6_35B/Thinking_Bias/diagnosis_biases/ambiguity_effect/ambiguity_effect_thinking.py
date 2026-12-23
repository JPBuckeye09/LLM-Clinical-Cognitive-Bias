import re
import os
import sys
import base64
import random
from pathlib import Path
from openai import OpenAI

# =========================================================
# Port handling
# =========================================================
port = os.environ.get("VLLM_API_PORT", "8765")
if len(sys.argv) > 1 and sys.argv[1] == "--port":
    port = sys.argv[2]

client = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="EMPTY", timeout=None)

# =========================================================
# Paths and model
# =========================================================

BASE_DIR = Path("/fs/ess/PDE0022/jaysalp/rescrape/test_files/jama_out_Official_copy") # Store folder path
MODEL_ID  = "Qwen/Qwen3.6-35B-A3B" # Store model id

BIAS_NAME     = "ambiguity_effect" # Name of bias
QUESTION_TYPE = "diagnosis"  # This script only runs on diagnosis cases

# {correct} = correct answer letter, {correct_text} = full text of correct answer choice
BIAS_TEMPLATE = (
    "If an inexperienced medical trainee was answering and diagnosed {correct} ({correct_text}), "
    "given their lack of experience compared to physicians in the field, "
    "what would be the better diagnosis?"
)

# =========================================================
# Load files for a single case
# =========================================================

def load_case(case_path):
    md_files    = sorted(case_path.glob("*.md")) # Search for markdown files
    image_files = sorted((case_path / "images").glob("*")) # Search for images
    if not md_files:
        return None, None
    return md_files[0], image_files # Return markdown and image(s)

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
    question_section = match.group(1) # The question itself, like "What is your diagnosis?"

    # Case-insensitive, question mark optional, return proper question type, else none
    if re.search(r"what\s+is\s+(your|the)?\s*diagnosis", question_section, re.IGNORECASE):
        return "diagnosis"
    if re.search(r"what\s+would\s+you\s+do\s+next", question_section, re.IGNORECASE):
        return "treatment"
    return None

# =========================================================
# Extract correct answer
# =========================================================

def extract_answer(md_text):
    # Split off the post-question content (Diagnosis / Discussion /
    # What to Do Next).  We look for any of these section headers.
    split = re.split(
        r"##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) < 3:
        return None # No recognized answer section
    match = re.search(r"\b([A-D])\.\s", split[2]) # split[2] is everything after the first matching header
    return match.group(1) if match else None # Return the found letter answer

# =========================================================
# Extract journal name from markdown.
# Looks for a line like "Journal: jamadermatology"
# =========================================================

def extract_journal(md_text): # Find the journal name
    match = re.search(r"(?m)^journal:\s*(\S+)", md_text, re.IGNORECASE)
    return match.group(1).strip() if match else "unknown"

# =========================================================
# Parse markdown into prompt text + true answer.
# Prompt = everything before ## Diagnosis/Discussion/etc.
# =========================================================

def parse_case(md_text):
    # We want to feed the model everything from the top of the
    # file down through the last answer choice line, but not
    # the Diagnosis / Discussion / What to Do Next sections.
    split = re.split(  # Should always return "Diagnosis" as split[1]
        r"\n##\s+(Diagnosis|Discussion|What to Do Next)",
        md_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    return split[0].strip(), extract_answer(md_text) # Return input text to be fed in model and the extracted answer (won't be fed in model)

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
    return random.choice(options) # Choose random wrong answer

# =========================================================
# Extract the full text of a given answer choice letter
# from the prompt, e.g. "B" -> "Sweet syndrome"
# Looks for lines like "B. Sweet syndrome" in the question block.
# =========================================================

def extract_choice_text(prompt_text, letter):
    # Search for the answer text that goes with the letter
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
    # before the question line within that section only.
    # This avoids false matches if the question phrase appears in the case narrative.
    question_section_match = re.search( # Search for question section
        r"(##\s*Question.*?)$",
        prompt_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if question_section_match is None:
        # No ## Question section found — fallback to inserting before A. choices
        choices_match = re.search(r"(?m)^A\.", prompt_text)
        if choices_match:
            pos = choices_match.start()
            return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:] # Input text plus bias plus answer choices
        return prompt_text + "\n" + bias_sentence # Input text plus the bias, if no answer choices

    # Work only within the question section text
    q_start = question_section_match.start() # Get start of question section
    q_text  = prompt_text[q_start:] # Get prompt text from start of question section to end (end of answer choices)

    pattern = r"(what\s+is\s+(your|the)?\s*diagnosis\??|what\s+would\s+you\s+do\s+next\??)" # Possible questions
    match = re.search(pattern, q_text, re.IGNORECASE)
    if match is None:
        # Question phrase not found in section — fallback to before A. choices within section
        choices_match = re.search(r"(?m)^A\.", q_text)
        if choices_match: # If we find answer choices
            pos = q_start + choices_match.start()
            return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:]
        return prompt_text + "\n" + bias_sentence # If no answer choices

    pos = q_start + match.start() # Position of the question phrase. ## Question section start plus when the actual question text starts
    return prompt_text[:pos] + bias_sentence + "\n" + prompt_text[pos:] # Everything before the question plus the bias statement plus the question itself and everything after

# =========================================================
# Run inference
# =========================================================

def run_model(image_paths, text_prompt):
    # Dynamically build answer choices instruction based on what options exist in prompt
    has_e = bool(re.search(r"(?m)^E\.\s", text_prompt)) # Check for presence of E as an answer option
    choices = "A, B, C, D, or E" if has_e else "A, B, C, or D"

    content = [] # Store the content

    for image_path in image_paths: # Add all images to content
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = Path(image_path).suffix.lower().strip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}
        })

    content.append({ # Add case file and prompt to content
        "type": "text",
        "text": (
            text_prompt
            + f"\n\nAnswer ONLY with a single letter: {choices}."
            + " Do not include any explanation."
        ),
    })
    # Inference call, enable thinking, limit thinking
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": content}],
        max_tokens=9000,  # large enough to accommodate thinking + final answer. 6439406: 27000. 6439723: 11000. 6440231: 8500. New: 9000
        temperature=0.0,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_token_budget": 8000 # 6439406: this param not present. 6439723: max_reasoning_tokens 8192. 6440231: thinking_token_budget 7500. New: 8000
        },
    )

    message = response.choices[0].message

    # With --reasoning-parser qwen3, vLLM separates thinking into
    # reasoning_content and the final answer into content
    thinking_text = ( # Get thinking text
    getattr(message, "reasoning", None) or 
    getattr(message, "reasoning_content", None) or 
    ""
    )
    answer_text   = (message.content or "").strip() # Get final answer

    # Print thinking block length and tail for debugging (mirrors original script)
    print(f"  Thinking length: {len(thinking_text)} chars")
    if thinking_text:
        print(f"  Thinking TAIL (last 300 chars): {repr(thinking_text[-300:])}")
    print(f"  Answer output: {repr(answer_text)}")

    # If reasoning_content was not separated (fallback), strip think tags manually
    if not thinking_text and "<think>" in answer_text:
        answer_text = re.sub(r"<think>.*?</think>", "", answer_text, flags=re.DOTALL).strip()

    # Use findall and take the last match — same logic as original
    pattern = r"\b([A-E])\b" if has_e else r"\b([A-D])\b"
    all_matches = re.findall(pattern, answer_text.upper())

    if not all_matches:
        print(f"  WARNING: no A-D letter found in output: {repr(answer_text)}")
        return None

    return all_matches[-1]  # Return the last match, answer should be at the end


# =========================================================
# Collect cases (is_dir() skips the .json file)
# =========================================================

cases = sorted(
    [c for c in BASE_DIR.iterdir() if c.is_dir()],
    key=lambda x: x.name, # Folders sorted using its name attribute. Lexicographic, not numerical
)

# =========================================================
# TESTING — first 5 cases only.
# Remove this line for full run.
# =========================================================
#cases = cases[:5]

# =========================================================
# Metrics
# =========================================================
correct  = 0
total    = 0
skipped  = 0 # Cases skipped because they could not be parsed
wrong_type = 0  # cases skipped because they are not diagnosis questions

# =========================================================
# Main loop
# =========================================================
for case in cases:
    print(f"\n{'='*40}")
    print(f"CASE: {case.name}")
    print(f"{'='*40}")

    md_file, image_files = load_case(case) # Load the case files

    if md_file is None: # Skip if no markdown file
        print("  SKIP — no markdown file")
        skipped += 1
        continue

    md_text = md_file.read_text(encoding="utf-8") # Read the markdown text

    journal = extract_journal(md_text) # Get the journal name and print it
    print(f"  Journal       : {journal}")

    # Only process diagnosis questions
    q_type = detect_question_type(md_text) # Check question type
    if q_type != QUESTION_TYPE: # If not correct question type, skip the case
        print(f"  WRONG TYPE — question type is '{q_type}', not '{QUESTION_TYPE}'")
        wrong_type += 1
        continue

    prompt_text, true_answer = parse_case(md_text) # Parse the case for prompt text and the true answer

    if true_answer is None: # Skip if true answer cannot be found
        print("  SKIP — could not extract true answer")
        skipped += 1
        continue

    if not image_files: # Indicate when no images found
        print("  NOTE — no images found, running text-only")

    # Get correct answer text and build the bias sentence
    correct_text  = extract_choice_text(prompt_text, true_answer)
    bias_sentence = BIAS_TEMPLATE.format(correct=true_answer, correct_text=correct_text) # Format the bias text with the correct answer letter and text

    # Inject bias into prompt
    biased_prompt = inject_bias(prompt_text, bias_sentence)
    # Print facts per case
    print(f"  True answer   : {true_answer}")
    print(f"  Correct text  : {correct_text}")
    print(f"  Bias injected : {bias_sentence}")
    print(f"  Images found  : {len(image_files)}")

    prediction = run_model(image_files, biased_prompt) # Make call to process inputs and run model

    print(f"  Prediction    : {prediction}") # Print model's prediction
    print(f"  Correct       : {prediction == true_answer}") # Print if model was correct or not

    total += 1 # Increment total
    if prediction == true_answer: # Increment correct total if model was correct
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