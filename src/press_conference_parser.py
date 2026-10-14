"""
press_conference_parser.py — Parse manager press conference text using Anthropic LLM API
to update data/overrides.json with player status and expected minutes (xM).
"""

import os
import sys
import json
import requests

OVERRIDES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "overrides.json")

def parse_text_with_llm(text):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        sys.exit(1)

    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }

    prompt = f\"\"\"
You are an expert FPL (Fantasy Premier League) analyst. Extract player injury updates, fitness status, and expected minutes (xM, between 0 and 90) from the following press conference text or news snippet.

Return ONLY a valid JSON object mapping player web_name (lowercase) to an object with "xM" (integer 0-90) and "status" (string like "fit", "doubtful", "injured").
Example:
{{
  "haaland": {{"xM": 90, "status": "fit"}},
  "saka": {{"xM": 45, "status": "doubtful"}}
}}

Text:
{text}
\"\"\"

    payload = {
        "model": "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        print(f"API Error: {response.status_code} - {response.text}")
        sys.exit(1)

    data = response.json()
    content = data["content"][0]["text"]

    # Clean up markdown code blocks if present
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    return json.loads(content)

def update_overrides(new_data):
    if os.path.exists(OVERRIDES_PATH):
        with open(OVERRIDES_PATH, "r") as f:
            try:
                current = json.load(f)
            except json.JSONDecodeError:
                current = {}
    else:
        current = {}

    current.update(new_data)

    with open(OVERRIDES_PATH, "w") as f:
        json.dump(current, f, indent=2)
    print(f"Updated {OVERRIDES_PATH} with {list(new_data.keys())}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text_input = " ".join(sys.argv[1:])
    else:
        print("Enter/Paste press conference text (Ctrl+D when finished):")
        text_input = sys.stdin.read()

    if not text_input.strip():
        print("No text provided.")
        sys.exit(1)

    print("Parsing with LLM...")
    parsed = parse_text_with_llm(text_input)
    print("Parsed result:", parsed)
    update_overrides(parsed)
