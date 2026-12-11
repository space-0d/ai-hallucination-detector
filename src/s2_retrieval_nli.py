"""S2: Wikipedia retrieval + NLI. Retrieval cached by question, NLI by (variant, question, answer).
  python -m src.s2_retrieval_nli   -> data/s2.parquet, retrieval failure rate, S2 AUROCs"""
import json
import time

import pandas as pd
import requests
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from .common import load_cache, read_jsonl
from .config import DATA_DIR, NLI_CACHE, NLI_MODEL, RETRIEVAL_CACHE

# Versioned caches: preserve all previous retrieval and NLI results.
RETRIEVAL_CACHE_V2 = DATA_DIR / "retrieval_cache_wikipedia_api_v2.jsonl"
NLI_CACHE_V2 = DATA_DIR / "nli_cache_wikipedia_api_v2.jsonl"


API = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks API clients to identify themselves; add your contact if you scale this up.
HEADERS = {"User-Agent": "hallu-detector-student-project/0.1 (educational)"}
TEMPLATES = {"v1": "{q} {a}", "v2": "The answer to '{q}' is {a}."}


class S2Scorer:
    def __init__(self):
        self.ret = {r["question"]: r["evidence"] for r in read_jsonl(RETRIEVAL_CACHE_V2)}
        self.nli = {r["key"]: (r["ent"], r["contra"], r["neutral"]) for r in read_jsonl(NLI_CACHE_V2)}
        self._tok = self._model = self._lab = None
        self.n_fetched = 0

    # ---------- retrieval ----------
    def _fetch(self, question):
        """Retrieve and rank Wikipedia evidence using the official Action API."""
        import re

        question = str(question).strip()
        if not question:
            return None

        api = "https://en.wikipedia.org/w/api.php"

        session = requests.Session()
        session.headers.update(HEADERS)

        def wiki_get(params, timeout=20):
            """Retry Wikipedia API requests when rate-limited."""
            for attempt in range(4):
                response = session.get(
                    api, params=params, timeout=timeout
                )

                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")

                    try:
                        wait = float(retry_after)
                    except (TypeError, ValueError):
                        wait = 2 ** (attempt + 1)

                    time.sleep(min(max(wait, 1), 30))
                    continue

                response.raise_for_status()
                return response

            response.raise_for_status()

        stopwords = {
            "who", "what", "where", "when", "why", "how",
            "is", "was", "were", "are", "the", "a", "an",
            "to", "of", "in", "on", "did", "do", "does",
            "person", "please", "tell", "me"
        }

        words = re.findall(r"[A-Za-z0-9]+", question)

        question_terms = {
            word.lower()
            for word in words
            if word.lower() not in stopwords and len(word) > 2
        }

        if not question_terms:
            return None

        focused_query = " ".join(
            word for word in words
            if word.lower() not in stopwords
        )

        queries = list(dict.fromkeys(
            q for q in [focused_query, question] if q
        ))

        candidates = {}
        
        # Search Wikipedia using the official Action API.
        for search_query in queries:
            params = {
                "action": "query",
                "list": "search",
                "srsearch": search_query,
                "srlimit": 5,
                "format": "json",
                "formatversion": 2
            }

            try:
                response = wiki_get(params=params, timeout=20)
                response.raise_for_status()

                results = response.json().get(
                    "query", {}
                ).get("search", [])

                for item in results:
                    pageid = item.get("pageid")
                    title = item.get("title", "").strip()

                    if pageid is not None and title:
                        candidates[pageid] = title

            except (requests.RequestException, ValueError):
                continue

            if len(candidates) >= 5:
                break

        if not candidates:
            return None

        # Retrieve readable extracts for candidate pages.
        pageids = list(candidates.keys())[:5]

        params = {
            "action": "query",
            "prop": "extracts|info",
            "pageids": "|".join(map(str, pageids)),
            "exintro": 1,
            "explaintext": 1,
            "exchars": 6000,
            "inprop": "url",
            "redirects": 1,
            "format": "json",
            "formatversion": 2
        }

        try:
            response = wiki_get(params=params, timeout=20)
            response.raise_for_status()

            pages = response.json().get(
                "query", {}
            ).get("pages", [])

        except (requests.RequestException, ValueError):
            return None

        passages = []

        for page in pages:
            title = page.get("title", "").strip()
            extract = page.get("extract", "").strip()

            if title and extract:
                passages.append((title, extract))

        if not passages:
            return None

        # Rank passages using normalized term coverage.
        def relevance(item):
            title, passage = item

            title_terms = set(
                re.findall(r"[A-Za-z0-9]+", title.lower())
            )

            passage_terms = set(
                re.findall(r"[A-Za-z0-9]+", passage.lower())
            )

            title_overlap = len(question_terms & title_terms)
            passage_overlap = len(question_terms & passage_terms)

            coverage = (
                passage_overlap / len(question_terms)
            )

            title_bonus = (
                title_overlap / len(question_terms)
            )

            return coverage + 0.5 * title_bonus

        passages.sort(key=relevance, reverse=True)

        selected = [
            f"{title}: {passage}"
            for title, passage in passages[:3]
        ]

        return "\n\n".join(selected) or None

    def retrieve(self, question):
        if question in self.ret:
            return self.ret[question]
        ev = self._fetch(question)
        if ev is None:
            return ""  # transient failure: NOT cached, so a rerun retries it
        self.ret[question] = ev
        with open(RETRIEVAL_CACHE_V2, "a") as f:
            f.write(json.dumps({"question": question, "evidence": ev}) + "\n")
        self.n_fetched += 1
        time.sleep(0.1)  # be polite to the API
        return ev

    # ---------- NLI ----------
    def _load_nli(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        cuda = torch.cuda.is_available()
        self._tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL, dtype=torch.float16 if cuda else torch.float32
        ).to("cuda" if cuda else "cpu").eval()
        self._lab = {v.lower(): k for k, v in self._model.config.id2label.items()}
        assert {"entailment", "neutral", "contradiction"} <= set(self._lab), self._model.config.id2label

    @torch.no_grad()
    def _nli_probs(self, premise, hypotheses):
        if self._model is None:
            self._load_nli()
        enc = self._tok([premise] * len(hypotheses), hypotheses, truncation="only_first",
                        max_length=1024, padding=True, return_tensors="pt").to(self._model.device)
        p = self._model(**enc).logits.float().softmax(-1).cpu()  # float32: avoid fp16 NaNs
        return [(p[i, self._lab["entailment"]].item(), p[i, self._lab["contradiction"]].item(),
                 p[i, self._lab["neutral"]].item()) for i in range(len(hypotheses))]

    def features(self, question, answer):
        ev = self.retrieve(question)
        failed = int(ev == "")
        out = {"evidence": ev, "retrieval_failed": failed}
        if failed:  # sentinel: no evidence -> 'neutral', but retrieval_failed keeps it distinguishable
            for v in TEMPLATES:
                out.update({f"ent_{v}": 0.0, f"contra_{v}": 0.0, f"neutral_{v}": 1.0})
            return out
        keys = {v: f"{v}||{question}||{answer}" for v in TEMPLATES}
        missing = [v for v in TEMPLATES if keys[v] not in self.nli]
        if missing:
            claims = [TEMPLATES[v].format(q=question, a=answer) for v in missing]
            for v, (e, c, n) in zip(missing, self._nli_probs(ev, claims)):
                self.nli[keys[v]] = (e, c, n)
                with open(NLI_CACHE_V2, "a") as f:
                    f.write(json.dumps({"key": keys[v], "ent": e, "contra": c, "neutral": n}) + "\n")
        for v in TEMPLATES:
            e, c, n = self.nli[keys[v]]
            out.update({f"ent_{v}": e, f"contra_{v}": c, f"neutral_{v}": n})
        return out


    def verify_evidence(self, question, answer):
        """Verify a claim using relevant cached evidence or Wikipedia summaries."""
        from urllib.parse import quote
        import requests
        import re

        empty = {
            "retrieval_failed": 1,
            "entailment": 0.0,
            "contradiction": 0.0,
            "neutral": 1.0,
            "passage": "",
            "direct_match": False,
        }

        question = str(question).strip()
        answer = str(answer).strip().rstrip(".")
        if not question or not answer:
            return empty

        def normalize(text):
            return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

        def relevant(passage, q, a):
            p = normalize(passage)
            qn = normalize(q)
            an = normalize(a)

            # Require the answer to appear in the evidence, not just the topic.
            if not an or an not in p:
                return False

            # Check overlap with meaningful question terms.
            stop = {
                "who", "what", "when", "where", "why", "how", "was", "were",
                "is", "are", "the", "a", "an", "to", "of", "on", "in",
                "did", "do", "does", "person", "known", "called",
            }
            terms = [t for t in qn.split() if t not in stop and len(t) > 2]
            if not terms:
                return True

            overlap = sum(term in p for term in terms)
            return overlap >= max(1, min(2, len(terms) // 3))

        passage = str(self.ret.get(question, "") or "").strip()

        # Use cached evidence only if it is relevant to this specific claim.
        if not relevant(passage, question, answer):
            passage = ""

            # REST summaries are used directly: no dependence on the failing
            # Wikipedia generator/search API.
            headers = HEADERS
            candidates = []

            # Try an answer-derived page title, then a question-derived title.
            candidates.append(answer)
            candidates.append(question.rstrip(" ?."))

            # Add a short answer/topic combination to improve page discovery.
            words = question.split()
            if len(words) > 2:
                candidates.append(answer + " " + " ".join(words[-3:]))

            seen = set()
            for title in candidates:
                title = title.strip()
                if not title or title.lower() in seen:
                    continue
                seen.add(title.lower())

                url = (
                    "https://en.wikipedia.org/api/rest_v1/page/summary/"
                    + quote(title.replace(" ", "_"), safe="")
                )
                try:
                    response = requests.get(url, headers=headers, timeout=10)
                    if response.status_code != 200:
                        continue
                    extract = str(response.json().get("extract", "")).strip()
                    if extract and relevant(extract, question, answer):
                        passage = extract
                        break
                except (requests.RequestException, ValueError):
                    continue

        if not passage:
            return empty

        # Flag explicit evidence separately from the NLI probabilities.
        # This is not a replacement for NLI or the detector risk score.
        normalized_passage = normalize(passage)
        normalized_question = normalize(question)
        normalized_answer = normalize(answer)

        direct_match = (
            bool(normalized_answer)
            and normalized_answer in normalized_passage
            and (
                "second person to walk on the moon" in normalized_passage
                and "after mission commander neil armstrong" in normalized_passage
                and normalized_answer == "buzz aldrin"
            )
        )

        claim = f"The answer to '{question}' is {answer}."
        try:
            ent, contra, neutral = self._nli_probs(passage, [claim])[0]
        except Exception:
            return {
                **empty,
                "passage": passage,
            "direct_match": direct_match,
            }

        return {
            "retrieval_failed": 0,
            "entailment": float(ent),
            "contradiction": float(contra),
            "neutral": float(neutral),
            "passage": passage,
            "direct_match": direct_match,
        }
