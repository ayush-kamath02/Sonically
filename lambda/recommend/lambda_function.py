"""Recommend Lambda: mood text -> Bedrock knowledge base -> song list.

Called by the search bar through the API Gateway route POST /recommend (HTTP API,
payload format 2.0). A Lambda function URL works too. CORS is set on the API (or the
function URL), so this code does not add CORS headers
(a second Access-Control-Allow-Origin header would make browsers reject the reply).

Flow:
  1. Targets: ask the model to turn the request and taste profile into target
     valence and energy values (0.0-1.0, the same scales as the knowledge base)
     plus a few words describing the sound. The target mood is computed as
     valence x energy, the same way the knowledge base's mood column is. If this
     step fails, the search goes on without targets.
  2. Retrieve: search the knowledge base for passages that match the mood.
  3. Numbers score: each passage is a block of tab-separated CSV rows, and every row
     is its own song. Each song's valence, energy, and mood are scored by how close
     they are to the targets (1 = exact, 0 = DISTANCE_SCALE or further away). The
     closest CANDIDATE_SONGS songs become the candidates.
  4. Model score: the configured model chooses up to 15 songs (MODEL_PICKS) from the
     candidates and gives each a 0-1 "fit" score for
     what the numbers miss (the feeling and situation in the request, style and
     genre, the taste profile, and how welcome a discovery it would be), with a
     title, artist, and reason. Converse is Bedrock's model-independent chat API,
     so MODEL_ID can be any Bedrock text model or inference profile.
  5. Blend: final = NUMBERS_WEIGHT x numbers + (1 - NUMBERS_WEIGHT) x fit
     (60/40 by default).
  6. Pick: 8 songs (MAX_SONGS) are drawn at random from the best SAMPLE_POOL,
     weighted by final score, so a repeated prompt gives a different mix while
     the best matches stay the most likely. They are returned best first, in the
     shape in docs/api-contract.md:
     { "moodTag": "chill", "targets": {...}, "songs": [{ "title", "artist", "reason" }] }
     Without targets, or when no candidate has readable values, the model's fit
     score decides alone.

Environment variables:
  KNOWLEDGE_BASE_ID  required  The knowledge base ID (10 characters, from the Bedrock console)
  MODEL_ID           required  Model ID, inference profile ID, or ARN used to pick songs
  NUM_RESULTS        optional  Passages to retrieve (default 20, 1-25). Works for managed and vector knowledge bases
  CANDIDATE_SONGS    optional  Closest songs shown to the model (default 30, 1-60)
  NUMBERS_WEIGHT     optional  Share of the final score from the numbers, 0-1 (default 0.6; the model gets the rest)
  MAX_TOKENS         optional  Output token limit for the model (default 2500; the model returns up to 15 scored songs)
  TEMPERATURE        optional  0-1 (default 0.7, for some creativity in the model's scores)
  PROFILE_TABLE      optional  DynamoDB table of saved taste profiles. Unset = use only the request's profile
  PROFILE_KEY        optional  Partition key name of that table (default "userId")

Taste profile: the profile sent in the request (from the browser) is merged with the
user's saved profile in DynamoDB, looked up by the request's userId. Request values come
first; DynamoDB adds what the request does not have. If the lookup fails, the request's
profile is used alone. The Lambda role needs dynamodb:GetItem on the table.
The item may hold the fields at the top level or inside a "profile" map:
  { "userId": "...", "genres": [...], "artists": [...], "energy": "...", "avoid": [...], "contexts": [...] }

Runtime: Python 3.12 or later. Uses only the standard library and the boto3 that
the Lambda runtime provides, so the deployment package is this one file.
"""

import base64
import json
import logging
import os
import random
import re

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ParamValidationError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

MOOD_TAGS = {"happy", "chill", "focused", "hyped", "sad", "stressed", "heartbroken", "angry"}
MAX_MOOD_CHARS = 200            # Same limit as the search box (index.html) and docs/api-contract.md
MAX_PASSAGE_CHARS = 1500        # Per retrieved passage, to keep the prompt small
PROFILE_LIST_LIMIT = 10         # Items kept from each taste-profile list
PROFILE_LIST_FIELDS = ("genres", "artists", "avoid", "contexts")
THROTTLE_CODES = {"ThrottlingException", "ServiceQuotaExceededException", "TooManyRequestsException"}

# Audio features stored for each song in the knowledge base, all from 0.0 to 1.0.
# The descriptions are given to the model when it estimates targets and picks songs.
FEATURES = ("valence", "energy", "mood")
FEATURE_DESCRIPTIONS = """- valence: the musical positiveness of a track. High valence sounds positive (happy, cheerful, euphoric); low valence sounds negative (sad, depressed, angry).
- energy: perceived intensity and activity. Energetic tracks feel fast, loud, and noisy (death metal is high); calm, quiet tracks are low (a Bach prelude).
- mood: valence multiplied by energy."""
ESTIMATED_FEATURES = ("valence", "energy")  # The model estimates these; mood is computed from them
# Columns of the song CSV in the knowledge base. A passage is a block of its tab-separated rows,
# and only the file's first chunk starts with the header row, so later chunks are read with these.
CSV_COLUMNS = ("track_id", "artists", "album_name", "track_name", "popularity", "duration_ms", "explicit",
               "danceability", "valence", "energy", "mood", "loudness", "mode", "speechiness",
               "acousticness", "instrumentalness", "tempo", "track_genre")
# Columns shown to the model for each candidate song, after its title and artist.
SHOWN_COLUMNS = ("track_genre", "valence", "energy", "mood", "danceability", "acousticness", "tempo")
TARGET_MAX_TOKENS = 200         # The targets reply is one small JSON object
# A feature name, then within a few characters (quotes, ":", "=", ",", "(") a number from 0 to 1.
_FEATURE_PATTERNS = {
    name: re.compile(r"\b" + name + r"\b[\"'\s:=,(|]{0,6}(1(?:\.0+)?|0?\.\d+|0)(?![\d.])", re.IGNORECASE)
    for name in FEATURES
}


def _env_int(name, default, low, high):
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        value = default
    return max(low, min(high, value))


def _env_float(name, default, low, high):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        value = default
    return max(low, min(high, value))


KNOWLEDGE_BASE_ID = os.environ.get("KNOWLEDGE_BASE_ID", "").strip()
MODEL_ID = os.environ.get("MODEL_ID", "").strip()
NUM_RESULTS = _env_int("NUM_RESULTS", 20, 1, 25)
CANDIDATE_SONGS = _env_int("CANDIDATE_SONGS", 30, 1, 60)
NUMBERS_WEIGHT = _env_float("NUMBERS_WEIGHT", 0.6, 0.0, 1.0)
MAX_SONGS = 8                   # Songs returned to the listener: always 8 (fewer only if fewer candidates qualify)
MAX_TOKENS = _env_int("MAX_TOKENS", 2500, 100, 4000)
MODEL_PICKS = 15                # Songs the model scores and returns; its reply stays well under MAX_TOKENS
TEMPERATURE = _env_float("TEMPERATURE", 0.7, 0.0, 1.0)
DISTANCE_SCALE = 0.5            # A song this far (root-mean-square) from the targets gets a numbers score of 0
DEFAULT_FIT = 0.5               # Fit score for a candidate the model returns without a readable one
# Variety: the 8 songs are drawn at random from the best SAMPLE_POOL, weighted by score, so the
# same prompt does not always return the same list. A higher PICK_SHARPNESS favors the top scores
# more strongly (3 makes a 0.8 song about 3.5 times as likely to be picked as a 0.5 song).
SAMPLE_POOL = 16
PICK_SHARPNESS = 3
PROFILE_TABLE = os.environ.get("PROFILE_TABLE", "").strip()
PROFILE_KEY = os.environ.get("PROFILE_KEY", "").strip() or "userId"
MAX_USER_ID_CHARS = 100

# Clients are created once per container and reused across invocations.
# Timeouts stay under the browser's 29 s limit (RECOMMEND_TIMEOUT_MS in js/config.js).
_boto_config = Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2, "mode": "standard"})
_agent_runtime = boto3.client("bedrock-agent-runtime", config=_boto_config)
_runtime = boto3.client("bedrock-runtime", config=_boto_config)
# The profile lookup is a supplement, so it gets short timeouts and one retry: a slow
# table should not hold up the search.
_dynamo_config = Config(connect_timeout=2, read_timeout=3, retries={"max_attempts": 1, "mode": "standard"})
_profile_table = boto3.resource("dynamodb", config=_dynamo_config).Table(PROFILE_TABLE) if PROFILE_TABLE else None


class RequestError(Exception):
    """An error whose message is safe to show in the browser."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def _response(status, payload):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


# ----- Request parsing -----

def _read_body(event):
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8", errors="replace")
    try:
        data = json.loads(body) if body else {}
    except json.JSONDecodeError:
        raise RequestError(400, "Request body must be JSON.")
    if not isinstance(data, dict):
        raise RequestError(400, "Request body must be a JSON object.")
    return data


def _clean_text(value, limit):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _clean_profile(profile):
    """Keeps only the known taste-profile fields, as short plain strings."""
    if not isinstance(profile, dict):
        return {}
    cleaned = {}
    for key in PROFILE_LIST_FIELDS:
        items = profile.get(key)
        if isinstance(items, (set, frozenset)):       # DynamoDB string sets come back as Python sets
            items = sorted(items)
        if isinstance(items, list):
            values = [_clean_text(item, 60) for item in items[:PROFILE_LIST_LIMIT]]
            values = [v for v in values if v]
            if values:
                cleaned[key] = values
    energy = _clean_text(profile.get("energy"), 30)
    if energy:
        cleaned["energy"] = energy
    return cleaned


def _merge_profiles(primary, extra):
    """Combines two cleaned profiles. primary's values come first; extra fills in the rest."""
    merged = {}
    for key in PROFILE_LIST_FIELDS:
        values, seen = [], set()
        for value in primary.get(key, []) + extra.get(key, []):
            if value.lower() not in seen:
                seen.add(value.lower())
                values.append(value)
        if values:
            merged[key] = values[:PROFILE_LIST_LIMIT]
    energy = primary.get("energy") or extra.get("energy")
    if energy:
        merged["energy"] = energy
    return merged


def _load_saved_profile(user_id):
    """Reads the user's saved profile from DynamoDB. Returns {} if there is none or the read fails."""
    if _profile_table is None or not user_id:
        return {}
    try:
        item = _profile_table.get_item(Key={PROFILE_KEY: user_id}).get("Item") or {}
    except (BotoCoreError, ClientError) as err:
        code = err.response.get("Error", {}).get("Code") if isinstance(err, ClientError) else type(err).__name__
        logger.warning("taste profile lookup failed, using the request's profile only: %s", code)
        return {}
    nested = item.get("profile")
    return _clean_profile(nested if isinstance(nested, dict) else item)


def _profile_text(profile):
    """The taste profile as plain lines for the model's prompts."""
    profile_lines = []
    if profile.get("genres"):
        profile_lines.append("Genres they like: " + ", ".join(profile["genres"]))
    if profile.get("artists"):
        profile_lines.append("Artists they like: " + ", ".join(profile["artists"]))
    if profile.get("energy"):
        profile_lines.append("Preferred energy: " + profile["energy"])
    if profile.get("contexts"):
        profile_lines.append("They listen while: " + ", ".join(profile["contexts"]))
    if profile.get("avoid"):
        profile_lines.append("Avoid: " + ", ".join(profile["avoid"]))
    return "\n".join(profile_lines) or "No saved preferences."


# ----- Bedrock calls -----

# Managed knowledge bases take managedSearchConfiguration and reject vectorSearchConfiguration;
# vector knowledge bases take vectorSearchConfiguration. "default" sends no retrievalConfiguration
# at all (Bedrock picks the result count), for a boto3 in the Lambda runtime too old to know the
# managed field. The first form that works is remembered for the life of the container.
_SEARCH_MODES = ("managed", "vector", "default")
_search_mode = None


def _retrieve_once(mode, query):
    kwargs = {"knowledgeBaseId": KNOWLEDGE_BASE_ID, "retrievalQuery": {"text": query}}
    if mode == "managed":
        kwargs["retrievalConfiguration"] = {"managedSearchConfiguration": {"numberOfResults": NUM_RESULTS}}
    elif mode == "vector":
        kwargs["retrievalConfiguration"] = {"vectorSearchConfiguration": {"numberOfResults": NUM_RESULTS}}
    return _agent_runtime.retrieve(**kwargs)


def _passage_text(content):
    """Text of one retrieval result. A CSV row can come back as columns instead of text."""
    text = (content.get("text") or "").strip()
    if text:
        return text
    cells = []
    for cell in content.get("row") or []:
        if isinstance(cell, dict) and cell.get("columnName") is not None:
            cells.append(f"{cell.get('columnName')}: {cell.get('columnValue', '')}")
    return "; ".join(cells)


def _retrieve(mood, profile, search_text=""):
    """Searches the knowledge base. Returns a list of passage strings."""
    global _search_mode
    query = mood
    if search_text:
        query += ". Sound: " + search_text
    if profile.get("genres"):
        query += ". Genres they like: " + ", ".join(profile["genres"])
    query = query[:1000]

    response, last_error = None, None
    for mode in ([_search_mode] if _search_mode else _SEARCH_MODES):
        try:
            response = _retrieve_once(mode, query)
        except ParamValidationError as err:          # This boto3 does not know the field: try the next form
            last_error = err
            continue
        except ClientError as err:
            error = err.response.get("Error", {})
            if error.get("Code") == "ValidationException" and "SearchConfiguration" in error.get("Message", ""):
                last_error = err                     # Wrong configuration type for this knowledge base
                continue
            raise
        if _search_mode != mode:
            logger.info("knowledge base search uses the %s configuration", mode)
            _search_mode = mode
        break
    if response is None:
        raise last_error

    passages = []
    for result in response.get("retrievalResults", []):
        text = _passage_text(result.get("content") or {})
        if text:
            passages.append(text[:MAX_PASSAGE_CHARS])
    return passages


# ----- Target values -----

def _clamp_unit(value):
    """A number from 0 to 1, or None."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:                             # NaN
        return None
    return round(max(0.0, min(1.0, number)), 3)


def _target_prompt(mood, profile):
    return f"""You translate a listener's music request into target audio-feature values for a song search.
Each song in the catalog has these values, all from 0.0 to 1.0:
{FEATURE_DESCRIPTIONS}

<listener_request>
{mood}
</listener_request>

<taste_profile>
{_profile_text(profile)}
</taste_profile>

Estimate the values a song should have to fit this request. The request matters most. Use the taste profile
(for example a preferred energy) to adjust the values where the request does not say.
Also write a few words describing the sound to search for, such as "mellow acoustic, slow, melancholic".

Answer with only a JSON object, no other text, in exactly this form:
{{"valence": <0.0-1.0>, "energy": <0.0-1.0>, "searchText": "<a few words>"}}"""


def _estimate_targets(mood, profile):
    """Asks the model for target values. Returns ({feature: value}, search_text); ({}, "") on failure."""
    try:
        reply = _converse(_target_prompt(mood, profile), max_tokens=TARGET_MAX_TOKENS, temperature=0.0)
    except ClientError as err:
        code = err.response.get("Error", {}).get("Code", "ClientError")
        if code in THROTTLE_CODES:
            raise                                    # The song-picking call would be throttled too
        logger.warning("target estimate failed, searching without targets: %s", code)
        return {}, ""
    except BotoCoreError as err:
        logger.warning("target estimate failed, searching without targets: %s", type(err).__name__)
        return {}, ""
    data = _parse_json(reply)
    if not isinstance(data, dict):
        logger.warning("target estimate was not the expected JSON (%d characters)", len(reply))
        return {}, ""
    targets = {}
    for name in ESTIMATED_FEATURES:
        value = _clamp_unit(data.get(name))
        if value is not None:
            targets[name] = value
    return _with_mood(targets), _clean_text(data.get("searchText"), 120)


def _with_mood(values):
    """Adds mood = valence x energy when both are known and mood is not already given."""
    if "mood" not in values and "valence" in values and "energy" in values:
        values["mood"] = round(values["valence"] * values["energy"], 3)
    return values


def _passage_features(text):
    """The valence, energy, and mood values written in a passage, as far as they can be read."""
    features = {}
    for name, pattern in _FEATURE_PATTERNS.items():
        match = pattern.search(text)
        if match:
            features[name] = float(match.group(1))
    return _with_mood(features)


def _numbers_score(values, targets):
    """1.0 when the values equal the targets, falling to 0.0 at DISTANCE_SCALE away. None if nothing compares."""
    shared = [name for name in targets if name in values]
    if not shared:
        return None
    distance = (sum((values[n] - targets[n]) ** 2 for n in shared) / len(shared)) ** 0.5
    return max(0.0, 1.0 - distance / DISTANCE_SCALE)


def _rows_from_passage(text, header):
    """Reads the tab-separated song rows in a passage. Returns (rows as dicts, header in use).

    A passage can start with the CSV's header row; one that does not (a later chunk of the
    file) is read with the header seen last, which starts as CSV_COLUMNS. A row cut off at
    a chunk boundary has the wrong number of cells and is skipped.
    """
    rows = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("\t")]
        if len(cells) < 3:
            continue
        lowered = [cell.lower() for cell in cells]
        if "track_name" in lowered and "valence" in lowered:
            header = lowered
            continue
        if len(cells) == len(header):
            rows.append(dict(zip(header, cells)))
    return rows, header


def _song_from_row(row):
    """One candidate song from a CSV row, or None without a title and artist."""
    title = _clean_text(row.get("track_name"), 150)
    artist = _clean_text(", ".join(a.strip() for a in (row.get("artists") or "").split(";") if a.strip()), 150)
    if not title or not artist:
        return None
    values = {}
    for name in FEATURES:
        value = _clamp_unit(row.get(name))
        if value is not None:
            values[name] = value
    details = "; ".join(f"{column}: {row[column]}" for column in SHOWN_COLUMNS if row.get(column))
    return {"title": title, "artist": artist, "values": _with_mood(values), "text": f"{title} by {artist} | {details}"}


def _candidates(passages, targets):
    """The songs the model will see, closest to the targets first, each with its numbers score.

    Each CSV row in the passages is its own song (duplicates removed). A passage with no
    readable rows is kept whole as one candidate, scored by any values written in it, and
    the model reads the title and artist from it. Songs without readable values (numbers
    None) keep their search order, after the others (the sort is stable).
    """
    songs, seen, header = [], set(), list(CSV_COLUMNS)
    for text in passages:
        rows, header = _rows_from_passage(text, header)
        parsed = [song for song in (_song_from_row(row) for row in rows) if song]
        if not parsed:
            songs.append({"title": None, "artist": None, "values": _passage_features(text), "text": text})
            continue
        for song in parsed:
            key = (song["title"].lower(), song["artist"].lower())
            if key not in seen:
                seen.add(key)
                songs.append(song)
    for song in songs:
        song["numbers"] = _numbers_score(song["values"], targets) if targets else None
    readable = sum(1 for song in songs if song["numbers"] is not None)
    logger.info("%d candidate songs from %d passages, %d with readable values", len(songs), len(passages), readable)
    songs.sort(key=lambda song: (song["numbers"] is None, -(song["numbers"] or 0.0)))
    return songs[:CANDIDATE_SONGS]


# ----- Song-picking prompt -----

def _build_prompt(mood, profile, candidates, targets):
    numbered = "\n".join(f"[{i}] {item['text']}" for i, item in enumerate(candidates, start=1))
    if targets:
        target_lines = "\n".join(f"{name}: {targets[name]:.2f}" for name in FEATURES if name in targets)
        target_block = f"""
<target_values>
{target_lines}
</target_values>

These are the estimated valence, energy, and mood values (0.0-1.0) for this listener:
{FEATURE_DESCRIPTIONS}
How close each song's values are to these targets is already scored separately, so do not score that again.
"""
    else:
        target_block = ""

    return f"""You help recommend songs for a listener's mood. The candidate songs are listed below, one per
number, with their genre and audio values.

<candidates>
{numbered}
</candidates>

<listener_mood>
{mood}
</listener_mood>

<taste_profile>
{_profile_text(profile)}
</taste_profile>
{target_block}
Choose the {MODEL_PICKS} candidates that suit this listener best (fewer if there are fewer; if a numbered item
lists several songs, pick songs from it), and give each a "fit" score from 0.0 to 1.0: your own judgment of how
well the song suits this listener right now, beyond any numbers. Consider the feeling and situation in their
request, the song's style, genre, and theme, the artists and genres in their taste profile, and whether it
would be a welcome, fresh discovery for them. Be a little creative, and use the whole range of scores. Leave
out songs by an artist or in a genre the profile says to avoid. Use the title and artist exactly as they
appear in the list. Keep each reason under 15 words.

Answer with only a JSON object, no other text, in exactly this form, with at most {MODEL_PICKS} songs:
{{"moodTag": "<one of: {', '.join(sorted(MOOD_TAGS))}>", "songs": [{{"id": <candidate number>, "title": "<song title>", "artist": "<artist name>", "fit": <0.0-1.0>, "reason": "<under 15 words on why it fits>"}}]}}"""


def _converse(prompt, max_tokens=None, temperature=None):
    """Calls the configured model through the Converse API. Returns its text."""
    # The instructions go in the user turn rather than a system prompt, because some
    # Bedrock models do not accept system prompts through Converse.
    response = _runtime.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={
            "maxTokens": MAX_TOKENS if max_tokens is None else max_tokens,
            "temperature": TEMPERATURE if temperature is None else temperature,
        },
    )
    if response.get("stopReason") == "max_tokens":
        logger.warning("model reply hit the %d-token output limit and was cut off",
                       MAX_TOKENS if max_tokens is None else max_tokens)
    content = (((response.get("output") or {}).get("message") or {}).get("content")) or []
    return "".join(block.get("text", "") for block in content if isinstance(block, dict)).strip()


# ----- Model output parsing -----

def _parse_json(text):
    """Finds the JSON object in the model's reply, with or without ``` fences or extra prose."""
    cleaned = re.sub(r"```[a-zA-Z]*", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            pass
    return None


def _salvage_songs(text):
    """For a reply cut off partway: keeps every song entry that arrived complete. None if there are none."""
    start = text.find('"songs"')
    if start == -1:
        return None
    songs = []
    for match in re.finditer(r"\{[^{}]*\}", text[start:]):      # Song entries hold no nested objects
        try:
            item = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("title"):
            songs.append(item)
    if not songs:
        return None
    tag = re.search(r'"moodTag"\s*:\s*"([^"]*)"', text)
    return {"moodTag": tag.group(1) if tag else "", "songs": songs}


def _passage_id(value, count):
    """The model's 1-based passage number as a 0-based index, or None."""
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number - 1 if 1 <= number <= count else None


def _pick_songs(ranked):
    """Draws MAX_SONGS from the best SAMPLE_POOL of (score, song), weighted by score. Returns songs, best first."""
    pool = ranked[:SAMPLE_POOL]
    if len(pool) <= MAX_SONGS:
        return [song for _, song in pool]
    picked = []
    for _ in range(MAX_SONGS):
        weights = [(score + 0.05) ** PICK_SHARPNESS for score, _ in pool]   # +0.05: a 0 score can still be drawn
        index = random.choices(range(len(pool)), weights=weights)[0]
        picked.append(pool.pop(index))
    picked.sort(key=lambda entry: -entry[0])
    return [song for _, song in picked]


def _blend_songs(data, candidates, profile):
    """Combines the numbers score and the model's fit score and picks the songs. None if the reply has no song list."""
    songs_in = data.get("songs") if isinstance(data, dict) else data
    if not isinstance(songs_in, list):
        return None
    # The numbers count only when some candidate has readable values; otherwise the fit decides alone.
    weight = NUMBERS_WEIGHT if any(c["numbers"] is not None for c in candidates) else 0.0
    avoid = {value.lower() for value in profile.get("avoid", [])}

    ranked, seen = [], set()
    for item in songs_in:
        if not isinstance(item, dict):
            continue
        index = _passage_id(item.get("id"), len(candidates))
        candidate = candidates[index] if index is not None else {}
        # A candidate read from a CSV row has its exact title and artist; otherwise use the model's.
        title = candidate.get("title") or _clean_text(item.get("title"), 150)
        artist = candidate.get("artist") or _clean_text(item.get("artist"), 150)
        if not title or not artist:
            continue
        if avoid & {name.strip().lower() for name in artist.split(",")} or artist.lower() in avoid:
            continue
        key = (title.lower(), artist.lower())
        if key in seen:
            continue
        seen.add(key)
        numbers = candidate.get("numbers")
        fit = _clamp_unit(item.get("fit"))
        fit = DEFAULT_FIT if fit is None else fit
        score = weight * (numbers or 0.0) + (1.0 - weight) * fit
        song = {"title": title, "artist": artist}
        reason = _clean_text(item.get("reason"), 200)
        if reason:
            song["reason"] = reason
        ranked.append((score, song))
    ranked.sort(key=lambda entry: -entry[0])         # Stable: equal scores keep the model's order
    return _pick_songs(ranked)


# ----- Handler -----

def lambda_handler(event, context):
    method = (((event.get("requestContext") or {}).get("http") or {}).get("method") or "POST").upper()
    if method == "OPTIONS":
        return {"statusCode": 204, "body": ""}       # API Gateway CORS normally answers preflights itself
    if method != "POST":
        return _response(405, {"error": "Use POST."})

    if not KNOWLEDGE_BASE_ID or not MODEL_ID:
        logger.error("KNOWLEDGE_BASE_ID and MODEL_ID environment variables must both be set")
        return _response(500, {"error": "The recommender is not configured yet."})

    try:
        body = _read_body(event)
        mood = _clean_text(body.get("mood"), MAX_MOOD_CHARS + 1)
        if not mood:
            raise RequestError(400, "Describe a mood to search for.")
        if len(mood) > MAX_MOOD_CHARS:
            raise RequestError(400, f"Keep the mood under {MAX_MOOD_CHARS} characters.")
        user_id = _clean_text(body.get("userId"), MAX_USER_ID_CHARS)
        profile = _merge_profiles(_clean_profile(body.get("profile")), _load_saved_profile(user_id))

        targets, search_text = _estimate_targets(mood, profile)
        passages = _retrieve(mood, profile, search_text)
        # Logs sizes only: the mood and profile are the user's words and are not written to CloudWatch.
        logger.info("retrieved %d passages for a %d-character mood", len(passages), len(mood))
        if not passages:
            return _response(200, {"songs": []})
        candidates = _candidates(passages, targets)

        reply = _converse(_build_prompt(mood, profile, candidates, targets))
        parsed = _parse_json(reply)
        if parsed is None:
            parsed = _salvage_songs(reply)
            if parsed is not None:
                logger.warning("model reply was cut off; kept the %d complete song entries", len(parsed["songs"]))
        songs = _blend_songs(parsed, candidates, profile)
        if songs is None:
            logger.warning("model reply was not the expected JSON (%d characters)", len(reply))
            return _response(502, {"error": "Couldn't read the recommendations. Try again."})

        payload = {"songs": songs}
        mood_tag = _clean_text(parsed.get("moodTag"), 20).lower() if isinstance(parsed, dict) else ""
        if mood_tag in MOOD_TAGS:
            payload["moodTag"] = mood_tag
        if targets:
            payload["targets"] = targets
        return _response(200, payload)

    except RequestError as err:
        return _response(err.status, {"error": err.message})
    except ClientError as err:
        code = err.response.get("Error", {}).get("Code", "ClientError")
        logger.error("Bedrock call failed: %s: %s", code, err.response.get("Error", {}).get("Message", ""))
        if code in THROTTLE_CODES:
            return _response(429, {"error": "Too many searches right now. Try again in a moment."})
        return _response(502, {"error": "The recommender had a problem. Try again."})
    except BotoCoreError as err:
        logger.error("Bedrock connection failed: %s", type(err).__name__)
        return _response(504, {"error": "The recommender took too long. Try again."})
