import json          # Turns text <-> Python dicts (requests and Bedrock replies are JSON text)
import os            # Reads environment variables (settings you set in the Lambda console)
import re            # Regular expressions: used to check the userId format and to dig JSON out of text
import time          # Gives the current time, saved with the profile as "updatedAt"
import logging       # Writes logs to CloudWatch (without the user's private chat text)

import boto3                                   # AWS SDK for Python (already included in Lambda)
from botocore.exceptions import ClientError    # The error type boto3 raises when an AWS call fails

# ---------------------------------------------------------------------------
# Settings (set these in Lambda -> Configuration -> Environment variables)
# ---------------------------------------------------------------------------
MODEL_ID = os.environ["MODEL_ID"]                       # Bedrock model or inference profile ID, copied from the Bedrock console
PROFILES_TABLE = os.environ["PROFILES_TABLE"]           # Name of the DynamoDB table that stores taste profiles
ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "*")  # Your CloudFront URL, so only your site can call this ("*" = anyone, fine for testing)

MAX_MESSAGE_CHARS = 500     # Matches the chat input's maxlength in index.html and the API contract
MAX_HISTORY = 6             # Only the last 6 messages go to Bedrock (keeps token cost down)
MAX_LIST_ITEMS = 10         # Most items allowed in any profile list (e.g. 10 genres)
MAX_ITEM_CHARS = 50         # Longest allowed single profile value (e.g. one artist name)
MAX_QUESTIONS = 10          # Most questions the bot asks in total; the count is stored in the Profiles row
ENERGY_LEVELS = ("low", "medium", "high")  # The only allowed "energy" values; the Recommend Lambda maps these to song energy numbers

# ---------------------------------------------------------------------------
# AWS clients - created ONCE, outside the handler.
# Lambda reuses the same container between requests, so this saves time on every call after the first.
# ---------------------------------------------------------------------------
bedrock = boto3.client("bedrock-runtime")                  # "bedrock-runtime" is the client that RUNS models (Converse lives here)
table = boto3.resource("dynamodb").Table(PROFILES_TABLE)   # A handle to the Profiles table

logger = logging.getLogger()
logger.setLevel(logging.INFO)  # INFO and above show up in CloudWatch Logs

# The empty profile shape. Same keys as the frontend's storage.js and the API contract.
EMPTY_PROFILE = {"genres": [], "artists": [], "energy": "", "avoid": [], "contexts": []}

# ---------------------------------------------------------------------------
# The system prompt: the "rules" for AI function #2.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a friendly music buddy inside a song recommendation app.
Chat casually and ask one short question at a time about the user's music taste:
genres, artists, what they play while working out, studying, or driving, and what they skip.
Keep replies under 2 sentences. Avoid repeating yourself.
Ask at most 10 questions in total; each message tells you how many you've asked so far.
Once you have asked 10, stop asking: thank them and tell them to try the search bar.
Don't give advice on personal problems; if someone shares something heavy, be kind and steer back to music.

Respond ONLY with JSON in exactly this shape, and nothing else:
{"reply": "...", "profile": {"genres": [], "artists": [], "energy": "", "avoid": [], "contexts": []}}

Update the profile using the conversation and the current profile provided.
Keep everything already in the profile unless the user says otherwise.
Never invent preferences the user didn't express.

For "energy", use exactly one of: "low" (calm, laid-back), "medium", or "high" (fast, loud, intense).
Leave it "" until the user tells you what energy they like. If you don't know it yet,
one of your questions should be whether they like their music laid-back or high-energy."""


# ===========================================================================
# Helper functions
# ===========================================================================

def response(status_code, body):
    """Builds the HTTP response API Gateway expects: a status code, headers, and a JSON text body."""
    return {
        "statusCode": status_code,                              # 200 = OK, 400 = bad request, 500 = server error
        "headers": {
            "Content-Type": "application/json",                 # Tells the browser the body is JSON
            "Access-Control-Allow-Origin": ALLOWED_ORIGIN,      # CORS: lets your website (a different domain) read this response
            "Access-Control-Allow-Headers": "Content-Type",     # CORS: allows the Content-Type header api.js sends
            "Access-Control-Allow-Methods": "POST,OPTIONS",     # CORS: the methods this endpoint accepts
        },
        "body": json.dumps(body),                               # API Gateway needs the body as a string, not a dict
    }


def clean_profile(profile):
    """
    Forces any profile (from the browser, DynamoDB, or Bedrock) into the exact expected shape.
    Why: never trust input. This stops bad data, wrong types, or huge values from being saved
    or fed back into the AI.
    """
    if not isinstance(profile, dict):           # Not a dict at all -> start from empty
        return dict(EMPTY_PROFILE)

    cleaned = {}
    for key in ("genres", "artists", "avoid", "contexts"):          # The four list fields
        values = profile.get(key, [])
        if not isinstance(values, list):                            # Wrong type -> empty list
            values = []
        cleaned[key] = [
            str(v).strip()[:MAX_ITEM_CHARS]                         # Text only, trimmed, max 50 chars each
            for v in values
            if isinstance(v, str) and v.strip()                     # Skip non-text and blank entries
        ][:MAX_LIST_ITEMS]                                          # Keep at most 10 items

    energy = profile.get("energy", "")                              # The one plain-text field
    energy = energy.strip().lower() if isinstance(energy, str) else ""
    cleaned["energy"] = energy if energy in ENERGY_LEVELS else ""   # Only low/medium/high; anything else (e.g. old "chill") = unknown
    return cleaned


def build_messages(history, message, profile, questions_asked):
    """
    Turns the chat history + new message into the format the Bedrock Converse API needs:
    [{"role": "user" | "assistant", "content": [{"text": "..."}]}, ...]
    Converse rules: the list must START with "user" and roles must ALTERNATE user/assistant.
    """
    messages = []
    for turn in history[-MAX_HISTORY:]:                             # Only the most recent 6 turns
        role = turn.get("role") if isinstance(turn, dict) else None
        text = turn.get("text") if isinstance(turn, dict) else None
        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            continue                                                # Skip anything malformed
        text = text[:MAX_MESSAGE_CHARS]
        if messages and messages[-1]["role"] == role:               # Two in a row from the same role?
            messages[-1]["content"][0]["text"] += "\n" + text       #   merge them so roles still alternate
        else:
            messages.append({"role": role, "content": [{"text": text}]})

    while messages and messages[0]["role"] != "user":               # Must start with a user message
        messages.pop(0)

    # The new message goes last, with the current profile attached so the AI can update it.
    new_text = (
        f"Current profile: {json.dumps(profile)}\n"
        f"Questions you have asked so far: {questions_asked} of {MAX_QUESTIONS}\n\n"  # The model only sees 6 messages, so the Lambda counts for it
        f"User message: {message}"
    )
    if messages and messages[-1]["role"] == "user":                 # History ended on a user turn?
        messages[-1]["content"][0]["text"] += "\n\n" + new_text     #   merge to keep alternating
    else:
        messages.append({"role": "user", "content": [{"text": new_text}]})
    return messages


def parse_model_json(text):
    """
    Pulls the JSON object out of Bedrock's reply.
    Models sometimes wrap JSON in extra words or ```json fences, so if a plain parse fails,
    grab everything from the first "{" to the last "}" and try again.
    Returns a dict, or None if there's no usable JSON.
    """
    try:
        return json.loads(text)                                     # Best case: the reply is pure JSON
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)               # DOTALL lets "." match across line breaks
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ===========================================================================
# The handler: Lambda runs this function on every request.
#   event   = the HTTP request from API Gateway (body, method, headers...)
#   context = info about this Lambda run (not used here)
# ===========================================================================

def lambda_handler(event, context):
    # --- 1. CORS preflight --------------------------------------------------
    # Before the real POST, browsers send an OPTIONS request asking "may I call you?".
    # Answer yes with the CORS headers and stop. (REST APIs send it here; HTTP APIs can answer it themselves.)
    method = event.get("httpMethod") or event.get("requestContext", {}).get("http", {}).get("method")
    if method == "OPTIONS":
        return response(200, {})

    # --- 2. Parse the request body -----------------------------------------
    try:
        body = json.loads(event.get("body") or "{}")                # Body arrives as text; turn it into a dict
    except json.JSONDecodeError:
        return response(400, {"error": "Request body must be JSON."})

    user_id = body.get("userId")
    message = body.get("message")
    history = body.get("history") or []
    browser_profile = body.get("profile")

    # --- 3. Validate --------------------------------------------------------
    # userId is a random UUID made by storage.js (crypto.randomUUID). Checking the format stops junk keys in DynamoDB.
    if not isinstance(user_id, str) or not re.fullmatch(r"[0-9a-fA-F-]{36}", user_id):
        return response(400, {"error": "A valid userId is required."})
    if not isinstance(message, str) or not message.strip():
        return response(400, {"error": "message is required."})
    if len(message) > MAX_MESSAGE_CHARS:
        return response(400, {"error": f"message must be {MAX_MESSAGE_CHARS} characters or fewer."})
    if not isinstance(history, list):
        return response(400, {"error": "history must be a list."})
    message = message.strip()

    # --- 4. Load the saved profile from DynamoDB ----------------------------
    # DynamoDB is the source of truth. If nothing is saved yet (new user), fall back to the
    # profile the browser sent from localStorage, cleaned first.
    try:
        item = table.get_item(Key={"userId": user_id}).get("Item")  # get_item looks up one row by its key
        profile = clean_profile(item["profile"]) if item and "profile" in item else clean_profile(browser_profile)
        questions_asked = int(item.get("questionsAsked", 0)) if item else 0  # DynamoDB returns numbers as Decimal; int() converts it
    except ClientError as err:
        logger.error("DynamoDB get_item failed: %s", err.response["Error"]["Code"])  # Log the error code, never the chat
        return response(500, {"error": "Could not load your profile. Try again."})

    # --- 5. Ask Bedrock ------------------------------------------------------
    try:
        result = bedrock.converse(
            modelId=MODEL_ID,                                       # Which model to run
            system=[{"text": SYSTEM_PROMPT}],                       # The rules (kept separate from the conversation)
            messages=build_messages(history, message, profile, questions_asked),  # Recent chat + new message + profile + question count
            inferenceConfig={
                "maxTokens": 300,                                   # Caps reply length, which caps cost per message
                "temperature": 0.5,                                 # 0 = robotic, 1 = creative; 0.5 keeps chat natural and JSON reliable
            },
        )
        ai_text = result["output"]["message"]["content"][0]["text"] # Where Converse puts the model's reply text
    except ClientError as err:
        logger.error("Bedrock converse failed: %s", err.response["Error"]["Code"])
        return response(502, {"error": "The music buddy is unavailable right now. Try again."})

    # --- 6. Read the AI's JSON ----------------------------------------------
    parsed = parse_model_json(ai_text)
    if parsed and isinstance(parsed.get("reply"), str):
        reply = parsed["reply"].strip()[:1000]                      # Cap reply length, just in case
        new_profile = clean_profile(parsed.get("profile", profile)) # Clean whatever the AI sent back
        if not new_profile["energy"] and profile.get("energy"):     # AI sent an invalid/blank energy? Keep the one we already knew
            new_profile["energy"] = profile["energy"]
    else:
        # Fallback: the AI didn't return usable JSON. Still answer the user, and keep the old profile.
        logger.warning("Model returned non-JSON output; using fallback reply.")
        reply = "Sorry, I lost my train of thought. What kind of music are you into?"
        new_profile = profile

    if "?" in reply:                                                # The bot asked another question this turn
        questions_asked += 1

    # --- 7. Save the updated profile to DynamoDB ----------------------------
    # This is the link between the two AI functions: the Prompt Lambda reads this row
    # by userId and uses it to tailor song recommendations.
    try:
        table.put_item(Item={                                       # put_item creates or overwrites the row
            "userId": user_id,                                      # Partition key
            "profile": new_profile,                                 # The taste profile (DynamoDB stores dicts/lists natively)
            "updatedAt": int(time.time()),                          # When it last changed (Unix seconds)
            "questionsAsked": questions_asked,                      # Question count, kept between messages and page refreshes
        })
    except ClientError as err:
        # Don't fail the whole chat if saving fails: the user still gets a reply,
        # and the browser keeps the profile in localStorage as a backup.
        logger.error("DynamoDB put_item failed: %s", err.response["Error"]["Code"])

    # --- 8. Answer the website ----------------------------------------------
    logger.info("Chat handled for one user.")                       # No user ID or chat text in logs (privacy)
    return response(200, {"reply": reply, "profile": new_profile})