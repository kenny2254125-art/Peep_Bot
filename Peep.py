#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Peep 7.0: an experimental chatbot with persistent memory and learning.

The core program uses only the Python standard library and is suitable for
Pydroid 3. Memory is stored beside this file in peep_memory.json. Wikipedia
search/research use requests when installed and otherwise fall back to urllib.
AyDictionary is optional; Peep continues normally if it is unavailable.
"""

import html
import json
import os
import random
import re
import shutil
import string
import time
from collections import deque
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

try:
    import requests
    REQUESTS_AVAILABLE = True
except Exception:
    requests = None
    REQUESTS_AVAILABLE = False

try:
    from AyDictionary import AyDictionary
    _DICTIONARY_CLIENT = AyDictionary()
    DICTIONARY_AVAILABLE = True
except Exception:
    _DICTIONARY_CLIENT = None
    DICTIONARY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration and starter language
# ---------------------------------------------------------------------------

PEEP_VERSION = "7.0"
MEMORY_FILE_NAME = "peep_memory.json"
UNDERSTANDING_CHANCE = 20
CONTEXT_SIZE = 3
LEARN_AFTER_ENCOUNTERS = 3
NOISE_CHARS = string.ascii_lowercase + "   ?!."
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
WORD_TOKEN_RE = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)?$")

STARTER_WORDS = [
    "hello", "goodbye", "human", "animal",
    "dog", "cat", "bird", "fish",
    "water", "fire", "earth", "air",
    "sun", "moon", "star", "planet",
    "ocean", "river", "mountain", "tree",
    "flower", "rock", "metal", "wood",
    "glass", "ice", "cloud", "rain",
    "snow", "wind", "light", "sound",
    "energy", "matter", "atom", "molecule",
    "electron", "proton", "neutron", "gravity",
    "magnet", "electricity", "computer", "robot",
    "intelligence", "language", "word", "sentence",
    "book", "music", "time", "history",
    "science", "biology", "physics", "chemistry",
    "volcano", "desert", "forest", "galaxy",
    "universe", "asteroid", "comet", "nebula",
    "happy", "sad", "angry", "curious",
    "strange", "beautiful", "large", "small",
    "fast", "slow", "hot", "cold",
    "alive", "dead", "exist", "think",
    "learn", "remember", "forget", "question",
    "answer", "friend", "family", "house",
    "city", "vehicle", "helicopter", "airplane",
    "ship", "submarine", "rocket", "antimatter",
    "particle", "quantum", "dimension", "blackhole",
]

SENTENCE_TEMPLATES = (
    "I know the word {word}.",
    "I understand the word {word}.",
    "I am curious about {word}.",
    "I am learning about {word}.",
    "The word {word} is in my vocabulary.",
    "I can recognize the word {word}.",
)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "can", "could", "would", "will",
    "should", "has", "have", "had", "to", "of", "in", "on", "at",
    "for", "from", "with", "and", "or", "about", "me", "tell", "what",
    "who", "where", "why", "how", "it", "this", "that", "there",
}
LOCATION_WORDS = re.compile(
    r"\b(in|at|near|located|lives|resides|born|capital|situated|within|on)\b",
    re.IGNORECASE,
)
WHY_WORDS = re.compile(r"\b(because|since|due|reason|causes?|caused)\b", re.I)
HOW_WORDS = re.compile(r"\b(by|through|using|when|process|method|steps?)\b", re.I)


def normalize_phrase(text):
    """Return a case-insensitive, whitespace-normalized phrase for matching."""
    value = str(text or "").casefold()
    value = re.sub(r"\s+", " ", value).strip()
    return value.strip(" \t\r\n.,;:!?\"'“”")


def render_fact(fact):
    """Render either a Peep fact dictionary or a legacy three-item tuple."""
    if isinstance(fact, dict):
        subject = str(fact.get("subject", "")).strip()
        relation = str(fact.get("relation", "")).strip()
        object_word = str(fact.get("object", "")).strip()
    elif isinstance(fact, (tuple, list)) and len(fact) >= 3:
        subject, relation, object_word = (str(part).strip() for part in fact[:3])
    else:
        return str(fact)

    sentence = " ".join(part for part in (subject, relation, object_word) if part)
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence[:1].upper() + sentence[1:] if sentence else sentence


def _timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _unique_words(words):
    result = []
    seen = set()
    for word in words:
        value = str(word).strip().casefold()
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result


# ---------------------------------------------------------------------------
# Peep bot
# ---------------------------------------------------------------------------

class PeepBot:
    """A small experimental chatbot with a durable, JSON-backed memory."""

    def __init__(
        self,
        starter_words=None,
        understanding_chance=UNDERSTANDING_CHANCE,
        context_size=CONTEXT_SIZE,
        memory_file=None,
        learning_threshold=LEARN_AFTER_ENCOUNTERS,
        rng=None,
        dictionary_client=None,
    ):
        self.rng = rng if rng is not None else random.Random()
        self.starter_words = _unique_words(
            STARTER_WORDS if starter_words is None else starter_words
        )
        try:
            self.understanding_chance = max(0, min(100, int(understanding_chance)))
        except (TypeError, ValueError):
            self.understanding_chance = UNDERSTANDING_CHANCE
        try:
            self.context_size = max(2, int(context_size))
        except (TypeError, ValueError):
            self.context_size = CONTEXT_SIZE
        try:
            self.learning_threshold = max(1, int(learning_threshold))
        except (TypeError, ValueError):
            self.learning_threshold = LEARN_AFTER_ENCOUNTERS

        if memory_file is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            memory_file = os.path.join(script_dir, MEMORY_FILE_NAME)
        self.memory_path = os.path.abspath(os.path.expanduser(os.fspath(memory_file)))
        self.backup_path = self.memory_path + ".bak"

        self.word_status = {}
        self.word_encounters = {}
        self.available_vocabulary = list(self.starter_words)
        self.definitions = {}
        self.fact_memory = []
        self._seen_facts = set()
        self.web_notes = {}
        self.search_history = []
        self.interactions = 0
        # Markov-style character model: context -> next-character frequencies.
        self.memory = {}
        self.last_network_error = ""
        self.last_save_error = ""
        self.load_warning = ""
        self._main_file_valid = False
        self._corrupt_file_preserved = False
        self._last_learned_words = []

        self.dictionary_client = (
            dictionary_client if dictionary_client is not None else _DICTIONARY_CLIENT
        )
        self.dictionary_available = self.dictionary_client is not None

        loaded = self.load_memory()
        if not loaded:
            # Discard any partially parsed values if both memory files were bad.
            self.word_status = {}
            self.word_encounters = {}
            self.available_vocabulary = list(self.starter_words)
            self.definitions = {}
            self.fact_memory = []
            self._seen_facts = set()
            self.web_notes = {}
            self.search_history = []
            self.interactions = 0
            self.memory = {}
            self._initialize_vocabulary()
            self._train_starter_words()
            self._auto_save(announce=False)
        else:
            self._merge_starter_vocabulary()
            if not self.memory:
                self._train_starter_words()
            # Persist any newly added starter words or upgraded schema fields.
            self._auto_save(announce=False)

    # ----- permanent JSON memory -------------------------------------------

    def _quarantine_corrupt_file(self):
        """Keep an unreadable memory file instead of silently overwriting it."""
        if not os.path.exists(self.memory_path):
            return True
        folder = os.path.dirname(self.memory_path) or "."
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        base = os.path.join(folder, "peep_memory.corrupt-" + stamp + ".json")
        destination = base
        suffix = 1
        while os.path.exists(destination):
            destination = base[:-5] + "-" + str(suffix) + ".json"
            suffix += 1
        try:
            shutil.copy2(self.memory_path, destination)
            self._corrupt_file_preserved = True
            return True
        except OSError:
            self._corrupt_file_preserved = False
            return False

    def load_memory(self):
        """Load the main JSON file, then its last-known-good backup if needed."""
        candidates = (self.memory_path, self.backup_path)
        errors = []
        for candidate in candidates:
            if not os.path.isfile(candidate):
                continue
            try:
                with open(candidate, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    raise ValueError("the memory file must contain a JSON object")
                self._apply_memory_data(data)
                self._main_file_valid = candidate == self.memory_path
                if candidate != self.memory_path:
                    self.load_warning = (
                        "The main memory file could not be read; Peep restored its "
                        "last-known-good backup."
                    )
                return True
            except Exception as error:
                errors.append(os.path.basename(candidate) + ": " + str(error))
                if candidate == self.memory_path:
                    self._main_file_valid = False
                    if not self._quarantine_corrupt_file():
                        errors.append("The unreadable main file could not be copied for recovery.")

        if errors:
            self.load_warning = "Memory recovery: " + " | ".join(errors)
        return False

    def _apply_memory_data(self, data):
        """Read current and a few legacy Peep field names defensively."""
        if data.get("version", 1) > 1:
            raise ValueError("this memory file was written by a newer Peep version")
        try:
            self.understanding_chance = max(
                0, min(100, int(data.get("understanding_chance", self.understanding_chance)))
            )
            self.learning_threshold = max(
                1, int(data.get("learning_threshold", self.learning_threshold))
            )
            self.context_size = max(2, int(data.get("context_size", self.context_size)))
        except (TypeError, ValueError):
            pass

        saved_vocabulary = data.get("vocabulary")
        if not isinstance(saved_vocabulary, dict):
            saved_vocabulary = data.get("word_status", {})
        if not isinstance(saved_vocabulary, dict):
            saved_vocabulary = {}

        saved_encounters = data.get("word_encounters", {})
        if not isinstance(saved_encounters, dict):
            saved_encounters = {}
        self.word_status = {}
        self.word_encounters = {}
        for raw_word, record in saved_vocabulary.items():
            word = str(raw_word).strip().casefold()
            if not word:
                continue
            if isinstance(record, dict):
                status = record.get("status", "unknown")
                encounters = record.get("encounters", saved_encounters.get(raw_word, 0))
            else:
                status = record
                encounters = saved_encounters.get(raw_word, 0)
            status = str(status).casefold()
            if status not in ("understood", "unknown"):
                status = "unknown"
            try:
                encounters = max(0, int(encounters))
            except (TypeError, ValueError):
                encounters = 0
            self.word_status[word] = status
            self.word_encounters[word] = encounters

        available = data.get("available_vocabulary", self.starter_words)
        if isinstance(available, list):
            self.available_vocabulary = _unique_words(available)
        else:
            self.available_vocabulary = list(self.starter_words)

        raw_definitions = data.get("definitions", {})
        self.definitions = {}
        if isinstance(raw_definitions, dict):
            for raw_word, raw_meanings in raw_definitions.items():
                word = str(raw_word).strip().casefold()
                if isinstance(raw_meanings, str):
                    meanings = [raw_meanings.strip()] if raw_meanings.strip() else []
                elif isinstance(raw_meanings, (list, tuple)):
                    meanings = [str(item).strip() for item in raw_meanings if str(item).strip()]
                else:
                    meanings = []
                if word and meanings:
                    self.definitions[word] = meanings

        raw_facts = data.get("facts", data.get("fact_memory", []))
        self.fact_memory = []
        self._seen_facts = set()
        if isinstance(raw_facts, list):
            for raw_fact in raw_facts:
                parts = self._fact_parts(raw_fact)
                if not all(parts):
                    continue
                key = self._fact_key(parts)
                if key not in self._seen_facts:
                    self.fact_memory.append({
                        "subject": parts[0], "relation": parts[1], "object": parts[2]
                    })
                    self._seen_facts.add(key)

        raw_notes = data.get("research_notes", data.get("web_notes", {}))
        self.web_notes = {}
        if isinstance(raw_notes, dict):
            for title, note in raw_notes.items():
                if isinstance(note, dict):
                    summary = str(note.get("summary", "")).strip()
                    if summary:
                        self.web_notes[str(title)] = {
                            "topic": str(note.get("topic", title)),
                            "summary": summary,
                            "source": str(note.get("source", "")),
                            "updated_at": str(note.get("updated_at", "")),
                        }

        raw_history = data.get("search_history", [])
        self.search_history = raw_history if isinstance(raw_history, list) else []
        try:
            self.interactions = max(0, int(data.get("interactions", 0)))
        except (TypeError, ValueError):
            self.interactions = 0

        raw_model = data.get("language_model", data.get("memory", {}))
        self.memory = {}
        if isinstance(raw_model, dict):
            for chunk, raw_counts in raw_model.items():
                chunk = str(chunk)
                if len(chunk) != self.context_size:
                    continue
                counts = {}
                if isinstance(raw_counts, list):
                    # Compatibility with Peep 6's context -> list-of-characters.
                    for character in raw_counts:
                        character = str(character)
                        if len(character) == 1:
                            counts[character] = counts.get(character, 0) + 1
                elif isinstance(raw_counts, dict):
                    for character, count in raw_counts.items():
                        character = str(character)
                        try:
                            count = max(0, int(count))
                        except (TypeError, ValueError):
                            continue
                        if len(character) == 1 and count:
                            counts[character] = count
                if counts:
                    self.memory[chunk] = counts

    def _memory_payload(self):
        vocabulary = {}
        for word in sorted(self.word_status):
            vocabulary[word] = {
                "status": self.word_status[word],
                "encounters": int(self.word_encounters.get(word, 0)),
            }
        return {
            "version": 1,
            "peep_version": PEEP_VERSION,
            "saved_at": _timestamp(),
            "understanding_chance": self.understanding_chance,
            "learning_threshold": self.learning_threshold,
            "context_size": self.context_size,
            "available_vocabulary": self.available_vocabulary,
            "vocabulary": vocabulary,
            "definitions": self.definitions,
            "facts": self.fact_memory,
            "research_notes": self.web_notes,
            "search_history": self.search_history,
            "interactions": self.interactions,
            "language_model": self.memory,
        }

    def save_memory(self):
        """Atomically write memory; a previous valid file remains as .bak."""
        folder = os.path.dirname(self.memory_path) or "."
        temp_path = self.memory_path + ".tmp"
        backup_temp = self.backup_path + ".tmp"
        try:
            os.makedirs(folder, exist_ok=True)
            if os.path.exists(self.memory_path) and not self._main_file_valid:
                if not self._corrupt_file_preserved:
                    raise OSError(
                        "the existing memory file is unreadable and could not be preserved"
                    )
            payload = self._memory_payload()
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass

            if os.path.isfile(self.memory_path) and self._main_file_valid:
                shutil.copy2(self.memory_path, backup_temp)
                with open(backup_temp, "rb") as handle:
                    try:
                        os.fsync(handle.fileno())
                    except OSError:
                        pass
                os.replace(backup_temp, self.backup_path)

            os.replace(temp_path, self.memory_path)
            try:
                directory_fd = os.open(folder, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except (AttributeError, OSError):
                pass
            self._main_file_valid = True
            self._corrupt_file_preserved = False
            self.last_save_error = ""
            return True
        except Exception as error:
            self.last_save_error = str(error)
            for path in (temp_path, backup_temp):
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass
            return False

    def _auto_save(self, announce=True):
        saved = self.save_memory()
        if not saved and announce:
            print("[Warning: Peep could not save its memory: " + self.last_save_error + "]")
        return saved

    def record_interaction(self):
        """Count one non-empty user turn and persist it immediately."""
        self.interactions += 1
        self._auto_save()

    # ----- vocabulary learning ---------------------------------------------

    def _initialize_vocabulary(self):
        self.available_vocabulary = list(self.starter_words)
        self.word_status = {}
        self.word_encounters = {}
        if self.starter_words and self.understanding_chance > 0:
      
            count = max(1, int(len(self.starter_words) * self.understanding_chance / 100))
            count = min(count, len(self.starter_words))
            initially_known = set(self.rng.sample(self.starter_words, count))
        else:
            initially_known = set()
        for word in self.starter_words:
            self.word_status[word] = "understood" if word in initially_known else "unknown"
            self.word_encounters[word] = 0

    def _merge_starter_vocabulary(self):
        known_available = set(self.available_vocabulary)
        for word in self.starter_words:
            if word not in known_available:
                self.available_vocabulary.append(word)
                known_available.add(word)
            if word not in self.word_status:
                # Added vocabulary in a newer Peep release starts unknown.
                self.word_status[word] = "unknown"
                self.word_encounters[word] = 0
        for word in list(self.word_status):
            self.word_encounters.setdefault(word, 0)

    def encounter_word(self, word, persist=True):
        """Count one exposure; an unknown word is learned after repeated use."""
        word = str(word or "").strip().casefold()
        if not WORD_TOKEN_RE.fullmatch(word):
            return False
        if word not in self.word_status:
            self.word_status[word] = "unknown"
            self.word_encounters[word] = 0
        self.word_encounters[word] = self.word_encounters.get(word, 0) + 1
        learned = False
        if (
            self.word_status.get(word) == "unknown"
            and self.word_encounters[word] >= self.learning_threshold
        ):
            self.word_status[word] = "understood"
            learned = True
        if persist:
            self._auto_save()
        return learned

    def encounter_text(self, text, persist=True):
        """Track every word occurrence and return words learned this time."""
        learned = []
        tokens = WORD_RE.findall(str(text or "").casefold())
        for word in tokens:
            if self.encounter_word(word, persist=False):
                learned.append(word)
        if tokens and persist:
            self._auto_save()
        return learned

    def understands(self, word):
        word = str(word or "").strip().casefold()
        if word not in self.word_status:
            self.encounter_word(word)
        return self.word_status.get(word) == "understood"

    def _count_statuses(self):
        understood = sum(1 for status in self.word_status.values() if status == "understood")
        unknown = sum(1 for status in self.word_status.values() if status == "unknown")
        return understood, unknown

    def _understood_words(self):
        return [word for word, status in self.word_status.items() if status == "understood"]

    def _unknown_words(self):
        return [word for word, status in self.word_status.items() if status == "unknown"]

    # ----- experimental text generation ------------------------------------

    def _train_starter_words(self):
        for word in self.starter_words:
            self.learn_language(word)

    def learn_language(self, text):
        """Learn character transitions for Peep's intentionally experimental voice."""
        value = str(text or "").lower()
        context = self.context_size
        padded = (" " * context) + value + " "
        for index in range(len(padded) - context):
            chunk = padded[index:index + context]
            next_character = padded[index + context]
            counts = self.memory.setdefault(chunk, {})
            counts[next_character] = counts.get(next_character, 0) + 1

    @staticmethod
    def generate_noise(length=15, rng=None):
        generator = rng if rng is not None else random
        return "".join(generator.choices(NOISE_CHARS, k=max(1, int(length))))

    def generate_reply(self, max_length=45):
        if len(self.memory) < 15:
            return self.generate_noise(self.rng.randint(8, 20), self.rng)

        prefix = " " * (self.context_size - 1)
        starters = [chunk for chunk in self.memory if chunk.startswith(prefix)]
        if starters:
            current_chunk = self.rng.choice(starters)
        else:
            current_chunk = self.rng.choice(list(self.memory))

        output = [current_chunk.lstrip()]
        for _ in range(max(1, int(max_length))):
            options = self.memory.get(current_chunk)
            if not options:
                break
            characters = list(options.keys())
            weights = [max(1, int(options[character])) for character in characters]
            next_character = self.rng.choices(characters, weights=weights, k=1)[0]
            output.append(next_character)
            current_chunk = current_chunk[1:] + next_character
        return "".join(output).strip()

    # ----- definitions and teaching ----------------------------------------

    def _coerce_definitions(self, result):
        found = []
        if isinstance(result, dict):
            for word_type, meanings in result.items():
                if isinstance(meanings, (list, tuple)):
                    for meaning in meanings[:3]:
                        if isinstance(meaning, dict):
                            meaning = meaning.get("definition", meaning.get("meaning", meaning))
                        if str(meaning).strip():
                            found.append(str(word_type) + ": " + str(meaning).strip())
                elif meanings and str(meanings).strip():
                    found.append(str(word_type) + ": " + str(meanings).strip())
        elif isinstance(result, (list, tuple)):
            found.extend(str(item).strip() for item in result if str(item).strip())
        elif isinstance(result, str) and result.strip():
            found.append(result.strip())
        return found

    def get_definition(self, word):
        word = str(word or "").strip().casefold()
        if word in self.definitions:
            return self.definitions[word]
        if self.dictionary_client is None:
            return None
        try:
            result = self.dictionary_client.meaning(word)
            meanings = self._coerce_definitions(result)
        except Exception:
            return None
        if meanings:
            self.definitions[word] = meanings
            self.learn_language(word + " " + " ".join(meanings))
            self._auto_save()
            return meanings
        return None

    def teach_word(self, word, definition):
        word = str(word or "").strip().casefold()
        definition = str(definition or "").strip()
        if not WORD_TOKEN_RE.fullmatch(word) or not definition:
            return {"ok": False, "message": "Use one word and a non-empty definition."}

        self.word_status[word] = "understood"
        self.word_encounters[word] = self.word_encounters.get(word, 0) + 1
        self.definitions[word] = [definition]
        self.learn_language(word + " " + definition)
        learned_words = self.encounter_text(definition, persist=False)
        self._last_learned_words = learned_words
        self._auto_save()
        return {"ok": True, "message": "Peep learned '" + word + "'."}

    # ----- connected facts --------------------------------------------------

    @staticmethod
    def _fact_parts(fact):
        if isinstance(fact, dict):
            return (
                str(fact.get("subject", "")).strip(),
                str(fact.get("relation", "")).strip(),
                str(fact.get("object", "")).strip(),
            )
        if isinstance(fact, (tuple, list)) and len(fact) >= 3:
            return tuple(str(part).strip() for part in fact[:3])
        return ("", "", "")

    @staticmethod
    def _fact_key(parts):
        return tuple(normalize_phrase(part) for part in parts)

    def add_fact(self, subject, relation, object_word):
        subject = str(subject or "").strip()
        relation = str(relation or "").strip()
        object_word = str(object_word or "").strip()
        if not subject or not relation or not object_word:
            return {"ok": False, "message": "A fact needs a subject, relationship, and object."}
        if "|" in subject or "|" in relation or "|" in object_word:
            return {"ok": False, "message": "Do not use the | character inside a fact field."}
        parts = (subject, relation, object_word)
        key = self._fact_key(parts)
        if key in self._seen_facts:
            return {"ok": True, "added": False, "message": "Peep already knows this fact."}

        fact = {"subject": subject, "relation": relation, "object": object_word}
        self.fact_memory.append(fact)
        self._seen_facts.add(key)
        self.learn_language(" ".join(parts))
        self._last_learned_words = self.encounter_text(" ".join(parts), persist=False)
        self._auto_save()
        return {"ok": True, "added": True, "message": "Peep stored a new fact."}

    def find_relevant_facts(self, topic, question_type=""):
        target = normalize_phrase(topic)
        if not target:
            return []
        target_tokens = set(WORD_RE.findall(target)) - STOP_WORDS
        scored = []
        for fact in self.fact_memory:
            parts = self._fact_parts(fact)
            subject, relation, object_word = parts
            subject_key = normalize_phrase(subject)
            object_key = normalize_phrase(object_word)
            relation_key = normalize_phrase(relation)
            subject_tokens = set(WORD_RE.findall(subject_key)) - STOP_WORDS
            object_tokens = set(WORD_RE.findall(object_key)) - STOP_WORDS
            relation_tokens = set(WORD_RE.findall(relation_key)) - STOP_WORDS

            score = 0
            if target == subject_key:
                score = 100
            elif target == object_key:
                score = 90
            elif target and (target in subject_key or subject_key in target):
                score = 70
            elif target and (target in object_key or object_key in target):
                score = 60
            score += 8 * len(target_tokens & subject_tokens)
            score += 5 * len(target_tokens & object_tokens)
            score += 3 * len(target_tokens & relation_tokens)
            if question_type == "where" and LOCATION_WORDS.search(relation):
                score += 4
            elif question_type == "why" and WHY_WORDS.search(relation):
                score += 4
            elif question_type == "how" and HOW_WORDS.search(relation):
                score += 4
            if score:
                scored.append((score, fact))

        scored.sort(key=lambda item: item[0], reverse=True)
        result = []
        seen = set()
        for _score, fact in scored:
            key = self._fact_key(self._fact_parts(fact))
            if key not in seen:
                result.append(fact)
                seen.add(key)
            if len(result) >= 5:
                break
        return result

    def find_connections(self, topic=None, max_depth=3, max_results=12):
        """Return direct facts and short graph paths connected to a topic."""
        if not self.fact_memory:
            return []
        if not str(topic or "").strip():
            return [render_fact(fact) for fact in self.fact_memory[:max_results]]

        target = normalize_phrase(topic)
        entities = {}
        facts = []
        adjacency = {}
        for fact in self.fact_memory:
            subject, relation, object_word = self._fact_parts(fact)
            subject_key = normalize_phrase(subject)
            object_key = normalize_phrase(object_word)
            if not subject_key or not object_key:
                continue
            entities.setdefault(subject_key, subject)
            entities.setdefault(object_key, object_word)
            facts.append((fact, subject_key, relation, object_key))
            adjacency.setdefault(subject_key, []).append((object_key, relation, fact, True))
            adjacency.setdefault(object_key, []).append((subject_key, relation, fact, False))

        starts = []
        if target in entities:
            starts = [target]
        else:
            target_tokens = set(WORD_RE.findall(target)) - STOP_WORDS
            candidates = []
            for entity_key in entities:
                if target in entity_key or entity_key in target:
                    candidates.append((100, entity_key))
                    continue
                overlap = len(target_tokens & (set(WORD_RE.findall(entity_key)) - STOP_WORDS))
                if overlap:
                    candidates.append((overlap, entity_key))
            candidates.sort(reverse=True)
            starts = [key for _score, key in candidates[:3]]

        results = []
        seen_results = set()
        depth_limit = max(1, min(5, int(max_depth)))
        for start in starts:
            queue = deque([(start, [], frozenset([start]))])
            while queue and len(results) < max_results:
                current, path, visited = queue.popleft()
                if len(path) >= depth_limit:
                    continue
                for neighbor, relation, fact, forward in adjacency.get(current, []):
                    if neighbor in visited:
                        continue
                    step = (current, neighbor, relation, fact, forward)
                    new_path = path + [step]
                    if len(new_path) == 1:
                        line = render_fact(fact)
                    else:
                        segments = []
                        for from_key, to_key, rel, _edge, is_forward in new_path:
                            from_name = entities.get(from_key, from_key)
                            to_name = entities.get(to_key, to_key)
                            if is_forward:
                                segments.append(from_name + " --" + rel + "--> " + to_name)
                            else:
                                segments.append(from_name + " <--" + rel + "-- " + to_name)
                        line = "Connection: " + " ; ".join(segments)
                    if line not in seen_results:
                        results.append(line)
                        seen_results.add(line)
                    queue.append((neighbor, new_path, visited | {neighbor}))
                    if len(results) >= max_results:
                        break
        return results

    # ----- sentence and thought generation ---------------------------------

    def generate_sentence(self):
        if self.fact_memory and self.rng.random() < 0.65:
            return render_fact(self.rng.choice(self.fact_memory))
        understood_words = self._understood_words()
        if not understood_words:
            return "I don't understand enough words yet."
        word = self.rng.choice(understood_words)
        return self.rng.choice(SENTENCE_TEMPLATES).format(word=word)

    def generate_thoughts(self, amount=3):
        return [self.generate_sentence() for _ in range(max(0, int(amount)))]

    def learn_from_generated_text(self, text):
        self.learn_language(text)
        self._last_learned_words = self.encounter_text(text, persist=False)
        self._auto_save()

    def respond_to_message(self, text):
        """Learn from a normal message and answer from stored knowledge if possible."""
        self.learn_language(text)
        self._last_learned_words = self.encounter_text(text, persist=False)
        response = self.answer_question(text)
        if response is None:
            response = self.generate_reply()
        self.learn_language(response)
        newly_learned = self.encounter_text(response, persist=False)
        self._last_learned_words.extend(newly_learned)
        self._auto_save()
        return response

    # ----- question recognition and stored-knowledge answers ---------------

    @staticmethod
    def parse_question(text):
        cleaned = re.sub(r"\s+", " ", str(text or "").strip()).casefold()
        cleaned = cleaned.rstrip(" ?!.\t")
        patterns = (
            ("meaning", r"^what does (.+?) mean$"),
            ("about", r"^tell me about (.+)$"),
            ("who", r"^who (?:is|are|was|were) (.+)$"),
            ("what", r"^what (?:is|are|was|were) (.+)$"),
            ("where", r"^where (?:is|are|was|were) (.+)$"),
            ("why", r"^why (?:(?:is|are|was|were|does|do|did|can|could|would|will|has|have|had|should) )?(.+)$"),
            ("how", r"^how (?:(?:is|are|was|were|does|do|did|can|could|would|will|has|have|had|should) )?(.+)$"),
        )
        for question_type, pattern in patterns:
            match = re.fullmatch(pattern, cleaned)
            if match:
                target = match.group(1).strip()
                target = re.sub(r"^(?:a|an|the)\s+", "", target)
                return question_type, target
        return None

    def _matching_research(self, target):
        target_key = normalize_phrase(target)
        target_tokens = set(WORD_RE.findall(target_key)) - STOP_WORDS
        matches = []
        for title, note in self.web_notes.items():
            topic = str(note.get("topic", title))
            title_key = normalize_phrase(title)
            topic_key = normalize_phrase(topic)
            score = 0
            if target_key in (title_key, topic_key):
                score = 100
            elif target_key and (target_key in title_key or title_key in target_key):
                score = 70
            elif target_key and (target_key in topic_key or topic_key in target_key):
                score = 60
            else:
                note_tokens = set(WORD_RE.findall(title_key + " " + topic_key)) - STOP_WORDS
                score = 8 * len(target_tokens & note_tokens)
            if score:
                matches.append((score, title, note))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [(title, note) for _score, title, note in matches[:2]]

    def answer_question(self, text):
        parsed = self.parse_question(text)
        if not parsed:
            return None
        question_type, target = parsed
        target = target.strip(" \t\r\n.,;:!?\"'“”")
        target = re.sub(r"^(?:a|an|the)\s+", "", target, flags=re.I)
        if not target:
            return "What would you like to know about?"

        facts = self.find_relevant_facts(target, question_type)
        notes = self._matching_research(target)
        target_key = normalize_phrase(target)
        meanings = self.definitions.get(target_key)
        target_words = WORD_RE.findall(target_key)

        # AyDictionary remains a supplement for a word Peep already understands.
        if (
            not meanings
            and len(target_words) == 1
            and question_type in ("what", "meaning")
            and self.word_status.get(target_key) == "understood"
        ):
            meanings = self.get_definition(target_key)

        sections = []
        if meanings:
            sections.append("Definition of " + target + ":\n- " + "\n- ".join(meanings))
        if facts:
            sections.append("Facts I know:\n- " + "\n- ".join(render_fact(fact) for fact in facts))
        if notes:
            title, note = notes[0]
            source = note.get("source", "")
            section = "Research note (" + title + "): " + note.get("summary", "")
            if source:
                section += "\nSource: " + source
            sections.append(section)
        if sections:
            return "\n\n".join(sections)

        if len(target_words) == 1 and self.word_status.get(target_key) == "unknown":
            count = self.word_encounters.get(target_key, 0)
            return (
                "I have encountered '" + target_key + "' " + str(count) +
                " time(s), but I don't understand it yet. Repeated exposure or "
                "'teach: " + target_key + " = definition' can help me learn."
            )
         return (
            "I don't have enough stored knowledge about '" + target +
            "' to answer yet. You can teach me with a fact or use research: " + target + "."
        )

    # ----- Wikipedia search and research -----------------------------------

    def _http_get_json(self, url, params=None, timeout=15):
        headers = {"User-Agent": "PeepExperiment/7.0 (educational chatbot)"}
        if requests is not None:
            response = requests.get(url, params=params, timeout=timeout, headers=headers)
            response.raise_for_status()
            return response.json()

        if params:
            separator = "&" if "?" in url else "?"
            url = url + separator + urlencode(params)
        request = Request(url, headers=headers)
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status < 200 or status >= 300:
                raise RuntimeError("HTTP status " + str(status))
            return json.loads(response.read().decode("utf-8"))

    def check_internet(self):
        self.last_network_error = ""
        try:
            if requests is not None:
                response = requests.get(
                    "https://en.wikipedia.org", timeout=10,
                    headers={"User-Agent": "PeepExperiment/7.0"},
                )
                response.raise_for_status()
            else:
                request = Request(
                    "https://en.wikipedia.org",
                    headers={"User-Agent": "PeepExperiment/7.0"},
                )
                with urlopen(request, timeout=10) as response:
                    if getattr(response, "status", 200) >= 400:
                        raise RuntimeError("HTTP status " + str(response.status))
            return True
        except Exception as error:
            self.last_network_error = str(error)
            return False

    def internet_search(self, topic):
        topic = str(topic or "").strip()
        if not topic:
            return {"ok": False, "error": "What should Peep search for?", "results": []}

        self.learn_language(topic)
        self._last_learned_words = self.encounter_text(topic, persist=False)
        self._auto_save()
        try:
            data = self._http_get_json(
                "https://en.wikipedia.org/w/api.php",
                {
                    "action": "query", "list": "search", "srsearch": topic,
                    "format": "json", "srlimit": 5,
                },
            )
            raw_results = data.get("query", {}).get("search", [])
            results = []
            for item in raw_results:
                title = str(item.get("title", "Unknown"))
                snippet = re.sub(r"<[^>]*>", "", str(item.get("snippet", "")))
                snippet = html.unescape(snippet)
                results.append({
                    "title": title,
                    "snippet": snippet,
                    "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                })
            if results:
                self.search_history.append({
                    "topic": topic,
                    "results": [item["title"] for item in results],
                    "searched_at": _timestamp(),
                })
                self._auto_save()
            return {"ok": True, "results": results}
        except Exception as error:
            self.last_network_error = str(error)
            return {"ok": False, "error": str(error), "results": []}

    def research(self, topic):
        topic = str(topic or "").strip()
        if not topic:
            return {"ok": False, "error": "What should Peep research?"}

        self.learn_language(topic)
        self._last_learned_words = self.encounter_text(topic, persist=False)
        self._auto_save()
        try:
            search_data = self._http_get_json(
                "https://en.wikipedia.org/w/api.php",
                {
                    "action": "query", "list": "search", "srsearch": topic,
                    "format": "json", "srlimit": 1,
                },
            )
            results = search_data.get("query", {}).get("search", [])
            if not results:
                return {"ok": False, "error": "Peep could not find a matching Wikipedia article."}

            title = str(results[0].get("title", "")).strip()
            if not title:
                return {"ok": False, "error": "Wikipedia returned an empty article title."}
            summary_url = (
                "https://en.wikipedia.org/api/rest_v1/page/summary/" +
                quote(title.replace(" ", "_"), safe="")
            )
            article = self._http_get_json(summary_url, timeout=15)
            summary = str(article.get("extract", "")).strip()
            if not summary:
                return {"ok": False, "error": "Peep could not retrieve an article summary."}
            source = (
                article.get("content_urls", {}).get("desktop", {}).get("page", "")
            )
            note = {
                "topic": topic,
                "summary": summary,
                "source": str(source),
                "updated_at": _timestamp(),
            }
            self.web_notes[title] = note
            self.learn_language(title + " " + summary)
            newly_learned = self.encounter_text(title + " " + summary, persist=False)
            self._last_learned_words.extend(newly_learned)
            self._auto_save()
            return {"ok": True, "title": title, "note": note}
        except Exception as error:
            self.last_network_error = str(error)
            return {"ok": False, "error": str(error)}

    def get_statistics(self):
        known, unknown = self._count_statuses()
        definition_count = sum(
            len(meanings) if isinstance(meanings, (list, tuple)) else 1
            for meanings in self.definitions.values()
        )
        return {
            "known_words": known,
            "unknown_words": unknown,
            "stored_facts": len(self.fact_memory),
            "definitions": definition_count,
            "definition_words": len(self.definitions),
            "research_notes": len(self.web_notes),
            "interactions": self.interactions,
            "language_patterns": len(self.memory),
            "searches": len(self.search_history),
        }

    def show_research(self):
        return self.web_notes


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def print_banner(bot):
    known, unknown = bot._count_statuses()
    print("=" * 52)
    print("                    PEEP " + PEEP_VERSION)
    print("=" * 52)
    print("Randomized starter vocabulary initialized.")
    print("Memory file:", bot.memory_path)
    print("Known words:", known, " | Unknown words:", unknown)
    print("Learns an unknown word after", bot.learning_threshold, "encounters.")
    print("AyDictionary:", "available" if bot.dictionary_available else "not installed (optional)")
    print("Wikipedia access: built-in urllib" + (" + requests" if REQUESTS_AVAILABLE else ""))
    if bot.load_warning:
        print("[Memory notice:", bot.load_warning + "]")
    if bot.last_save_error:
        print("[Memory save warning:", bot.last_save_error + "]")

    print("\nCOMMANDS:")
    print("knowledge       - Show words Peep understands")
    print("unknown         - Show unknown words and encounter counts")
    print("teach:          - Teach a definition (teach: word = definition)")
    print("fact:           - Teach a relationship (fact: subject | relation | object)")
    print("facts           - Show stored facts")
    print("connections:    - Show fact connections (connections: topic)")
    print("speak           - Generate one sentence")
    print("thoughts        - Generate three random thoughts")
    print("search:         - Search Wikipedia")
    print("research:       - Retrieve and save a Wikipedia note")
    print("researches      - Show saved research notes")
    print("stats           - Show learning and interaction statistics")
    print("save            - Save memory now")
    print("quit            - Save and exit")
    print("\nExample: fact: Earth | is a | planet")
    print("         fact: planet | orbits | Sun")
    print("         connections: Earth\n")


def _print_stats(bot):
    stats = bot.get_statistics()
    print("\n--- PEEP 7.0 STATISTICS ---")
    print("Known words:", stats["known_words"])
    print("Unknown words:", stats["unknown_words"])
    print("Stored facts:", stats["stored_facts"])
    print(
        "Definitions:", stats["definitions"],
        "(for", stats["definition_words"], "words)"
    )
    print("Research notes:", stats["research_notes"])
    print("Total conversations/interactions:", stats["interactions"])
    print("Language patterns:", stats["language_patterns"])
    print("Wikipedia searches saved:", stats["searches"], "\n")


def handle_user_input(bot, user_input):
    """Handle one non-empty input. Return False when the CLI should exit."""
    bot.record_interaction()
    command = user_input.casefold().strip()

    if command in ("quit", "exit"):
        bot.save_memory()
        print("Peep: Goodbye!")
        return False

    if command == "help":
        print_banner(bot)
        return True

    if command == "save":
        if bot.save_memory():
            print("[Peep's memory was saved to " + bot.memory_path + "]")
        else:
            print("[Save failed: " + bot.last_save_error + "]")
        return True

    if command == "knowledge":
        print("\n--- PEEP UNDERSTANDS ---")
        words = sorted(bot._understood_words())
        if words:
            print("\n".join(words))
        else:
            print("Peep doesn't understand any words yet.")
        print()
        return True

    if command == "unknown":
        print("\n--- PEEP DOES NOT UNDERSTAND YET ---")
        words = sorted(bot._unknown_words())
        if not words:
            print("Peep has no unknown words.")
        else:
            for word in words:
                count = bot.word_encounters.get(word, 0)
                print(word + " (" + str(count) + "/" + str(bot.learning_threshold) + " encounters)")
        print()
        return True

    if command == "stats":
        _print_stats(bot)
        return True

    if command.startswith("teach:"):
        instruction = user_input.split(":", 1)[1].strip()
        if "=" not in instruction:
            print("Use: teach: word = definition")
            return True
        word, definition = instruction.split("=", 1)
        result = bot.teach_word(word, definition)
        print("\n[" + result["message"] + "]")
        return True

    if command.startswith("fact:"):
        instruction = user_input.split(":", 1)[1].strip()
        parts = instruction.split("|")
        if len(parts) != 3:
            print("Use: fact: subject | relationship | object")
            return True
        result = bot.add_fact(parts[0], parts[1], parts[2])
        print("\n[" + result["message"] + "]")
        if result.get("added"):
            print(render_fact(bot.fact_memory[-1]))
        return True

    if command == "facts":
        print("\n--- PEEP'S FACT MEMORY ---")
        if not bot.fact_memory:
            print("Peep hasn't learned any facts yet.")
        else:
            for fact in bot.fact_memory:
                print(render_fact(fact))
        print()
        return True

    if command == "connections" or command.startswith("connections:"):
        topic = user_input.split(":", 1)[1].strip() if ":" in user_input else ""
        connections = bot.find_connections(topic)
        print("\n--- PEEP'S CONNECTIONS" + (" ABOUT " + topic.upper() if topic else "") + " ---")
        if not connections:
            print("Peep couldn't find any related facts.")
        else:
            for connection in connections:
                print(connection)
        print()
        return True

    if command == "speak":
        response = bot.generate_sentence()
        print("\nPeep:", response)
        bot.learn_from_generated_text(response)
        print("[Peep generated a sentence]\n")
        return True

    if command == "thoughts":
        print("\n--- PEEP'S THOUGHTS ---")
        thoughts = bot.generate_thoughts(3)
        for response in thoughts:
            print("Peep:", response)
            bot.learn_language(response)
            bot._last_learned_words.extend(bot.encounter_text(response, persist=False))
        bot._auto_save()
        print("\n[Peep generated three sentences]\n")
        return True

    if command == "internet":
        if bot.check_internet():
            print("\n[Peep is connected to the internet.]\n")
        else:
            print("\n[Peep could not connect: " + bot.last_network_error + "]\n")
        return True

    if command.startswith("search:"):
        topic = user_input.split(":", 1)[1].strip()
        result = bot.internet_search(topic)
        if not result.get("ok"):
            print("\n[Search failed: " + result.get("error", "unknown error") + "]\n")
        elif not result.get("results"):
            print("\n[Peep couldn't find any results.]\n")
        else:
            print("\n--- PEEP'S SEARCH RESULTS ---")
            for index, item in enumerate(result["results"], 1):
                print("\n" + str(index) + ". " + item["title"])
                if item["snippet"]:
                    print(item["snippet"])
                print(item["url"])
            print("\n[Search completed. Use research: topic to save an article.]\n")
        return True

    if command.startswith("research:"):
        topic = user_input.split(":", 1)[1].strip()
        result = bot.research(topic)
        if not result.get("ok"):
            print("\n[Research failed: " + result.get("error", "unknown error") + "]\n")
        else:
            note = result["note"]
            print("\n--- PEEP'S RESEARCH ---")
            print("Article:", result["title"])
            print(note["summary"])
            if note.get("source"):
                print("Source:", note["source"])
            print("[Peep saved this research.]\n")
        return True

    if command == "researches":
        print("\n--- PEEP'S RESEARCH LIBRARY ---")
        if not bot.web_notes:
            print("Peep hasn't researched anything yet.")
        for title, note in bot.web_notes.items():
            print("\nTopic:", title)
            print(note.get("summary", ""))
            if note.get("source"):
                print("Source:", note["source"])
        print()
        return True

    # Normal conversation. Peep learns from both sides of the exchange.
    response = bot.respond_to_message(user_input)
    print("\nPeep:", response)
    if bot._last_learned_words:
        learned = ", ".join(sorted(set(bot._last_learned_words)))
        print("\n[Peep learned from repeated exposure:", learned + "]")
    else:
        print("\n[Peep learned from the conversation]")
    known, unknown = bot._count_statuses()
    print("Known words:", known, "| Unknown words:", unknown, "\n")
    return True


def run_cli(bot):
    print_banner(bot)
    while True:
        try:
            user_input = input("Ken: ").strip()
        except (EOFError, KeyboardInterrupt):
            if not bot.save_memory():
                print("\n[Save warning: " + bot.last_save_error + "]")
            print("\nPeep: Goodbye!")
            break
        if not user_input:
            continue
        try:
            if not handle_user_input(bot, user_input):
                break
        except Exception as error:
            print("\n[Peep handled an error: " + str(error) + "]")
            if not bot.save_memory():
                print("[Memory save warning: " + bot.last_save_error + "]")


def main():
    bot = PeepBot(STARTER_WORDS)
    run_cli(bot)


if __name__ == "__main__":
    main()
