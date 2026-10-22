"""
press_conference_parser.py — Parse manager press conference text using Anthropic LLM API
to update data/overrides.json with player status and expected minutes (xM).
"""

import os
import sys
import json
import requests
import json

# Define FPL API endpoint
FPL_API_BASE = "https://fantasy.premierleague.com/api"

OVERRIDES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "overrides.json")

def fetch_fpl_news():
    """Fetch players with news from FPL API."""
    print("Fetching player data from FPL API...")
    url = f"{FPL_API_BASE}/bootstrap-static/"
    response = requests.get(url)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to fetch FPL data: {response.status_code}")

    data = response.json()
    elements = data.get("elements", [])

    news_text = ""
    for p in elements:
        news = p.get("news", "").strip()
        if news:
            # The element id is carried through so the override file can be
            # keyed unambiguously: `web_name` is NOT unique (18 duplicates live
            # on 2026-10-22, three of them two real players each), and a
            # name-keyed entry applies to every namesake.
            news_text += (f"id={p['id']} {p['web_name']} "
                          f"(status: {p.get('status')}, "
                          f"chance: {p.get('chance_of_playing_next_round')}): "
                          f"{news}\n")

    return news_text

def parse_text_with_llm(text):
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN environment variable not set.")

    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    if base_url.endswith("/v1"):
        url = f"{base_url}/messages"
    else:
        url = f"{base_url}/v1/messages"

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }

    prompt = f"""
You are an expert FPL (Fantasy Premier League) analyst. Extract player injury updates, fitness status, expected minutes (xM, between 0 and 90), and rotation risk ("low", "medium", "high") from the following list of player news snippets.

Return ONLY a valid JSON object mapping each player's numeric element id (the `id=` field, as a STRING key) to an object with "id" (that same id as an integer), "xM" (integer 0-90), "status" (string like "fit", "doubtful", "injured"), and "rotation_risk" (string "low", "medium", "high").
Keying by id is required: player web_name is not unique and several players share a name.
Example:
{{
  "355": {{"id": 355, "xM": 90, "status": "fit", "rotation_risk": "low"}},
  "19": {{"id": 19, "xM": 45, "status": "doubtful", "rotation_risk": "medium"}}
}}

Player News:
{text}
"""

    payload = {
        "model": "claude-3-5-sonnet",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        raise RuntimeError(f"API Error: {response.status_code} - {response.text}")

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
        # Automatic mode: fetch from FPL API
        try:
            text_input = fetch_fpl_news()
            if not text_input.strip():
                print("No news found from FPL API.")
                sys.exit(0)
        except Exception as e:
            print(f"Error fetching news: {e}")
            sys.exit(1)

    print("Parsing with LLM...")
    try:
        parsed = parse_text_with_llm(text_input)
        print("Parsed result:", parsed)
        update_overrides(parsed)
    except Exception as e:
        print(f"Error parsing/updating: {e}")
        sys.exit(1)
