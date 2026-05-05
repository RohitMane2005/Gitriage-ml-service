from fastapi import FastAPI, Security, HTTPException, Depends, Request
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import re
import os
import time
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ─── API Key authentication ──────────────────────────────────────────────────
API_KEY = os.environ.get("ML_API_KEY")
if not API_KEY:
    raise RuntimeError("ML_API_KEY environment variable must be set")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return api_key


app = FastAPI(title="Prioritizer ML Service")

# ─── SEC-09 fix: CORS — only allow requests from the backend ────────────────
ALLOWED_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS],
    allow_methods=["POST", "GET"],
    allow_headers=["X-API-Key", "Content-Type"],
)

# ─── SEC-09 fix: Simple in-memory rate limiter middleware ────────────────────
RATE_LIMIT = int(os.environ.get("ML_RATE_LIMIT", "60"))  # requests per minute
RATE_WINDOW = 60  # seconds

_rate_store: dict[str, list[float]] = defaultdict(list)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Skip rate limiting for health checks
    if request.url.path == "/health":
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    # Evict old timestamps
    _rate_store[client_ip] = [
        t for t in _rate_store[client_ip] if now - t < RATE_WINDOW
    ]
    if len(_rate_store[client_ip]) >= RATE_LIMIT:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again later."},
        )
    _rate_store[client_ip].append(now)
    return await call_next(request)


# ─── Models ────────────────────────────────────────────────────────────────

class IssueRequest(BaseModel):
    title: str
    description: str

class PredictionResponse(BaseModel):
    predicted_priority: str
    confidence_score: float

class DuplicateRequest(BaseModel):
    title: str
    description: str
    existing_issues: list[dict]

class DuplicateResponse(BaseModel):
    is_duplicate: bool
    duplicate_of: str | None
    similarity_score: float


# ─── Priority keyword patterns ──────────────────────────────────────────────
# Each tier is checked in order; first tier with the highest score wins.

CRITICAL_PATTERNS = [
    r'\bcrash(es|ed|ing)?\b', r'\bdown\b', r'\boutage\b',
    r'\bproduction\b', r'\burgent\b', r'\bcritical\b',
    r'\bblocking\b', r'\bblocked\b', r'\bsecurity\b',
    r'\bvulnerabilit(y|ies)\b', r'\bdata\s+loss\b', r'\bdata\s+corrupt\b',
    r'\bcorrupt(ed|ion)?\b', r'\bsev(erity)?\s*[01]\b', r'\bp[01]\b',
    r'\bsystem\s+down\b', r'\bregression\b',
    r'\bauth(entication)?\s+(fail|broken|down)\b',
    r'\bremote\s+code\s+execut\b', r'\brce\b', r'\bsql\s+inject\b',
    r'\bxss\b', r'\bcsrf\b', r'\binfra(structure)?\s+(down|fail)\b',
    r'\bpayment\s+fail\b', r'\bdata\s+breach\b', r'\bincident\b',
]

HIGH_PATTERNS = [
    r'\bbug\b', r'\berror\b', r'\bexception\b', r'\bfail(s|ed|ing)?\b',
    r'\bnot\s+work(ing)?\b', r'\bbroken\b', r'\bmajor\b', r'\bimportant\b',
    r'\bincorrect(ly)?\b', r'\bwrong\b', r'\bunexpected\b',
    r'\bnull\s*(pointer|reference)\b', r'\bstack\s*overflow\b',
    r'\bmemory\s+leak\b', r'\bperformance\s+(issue|problem|degradat)\b',
    r'\btimeout\b', r'\bHTTP\s*5\d\d\b', r'\b500\b', r'\b503\b',
    r'\bapi\s+(down|fail)\b', r'\bcannot\b', r'\bcan\'t\b',
    r'\bdoes\s+not\s+work\b', r'\balways\s+fail\b', r'\bnever\s+work\b',
    r'\binfinity\s+loop\b', r'\bdeadlock\b', r'\brace\s+condition\b',
    r'\boop\s*s\b', r'\bpanic\b', r'\bsegfault\b',
]

MEDIUM_PATTERNS = [
    r'\bui\b', r'\bux\b', r'\blayout\b', r'\bdisplay\b',
    r'\bshow(s|ing)?\b', r'\bhide(s|ing)?\b', r'\bformat(ting)?\b',
    r'\bstyle\b', r'\bfont\b', r'\bcolor\b', r'\bspelling\b',
    r'\bgrammar\b', r'\btypo\b', r'\bmissing\b',
    r'\bunexpected\s+behav(ior|iour)\b', r'\bshould\b',
    r'\bexpect(s|ed)?\b', r'\bvalidat(e|ion)\b', r'\bwarning\b',
    r'\bdeprecated\b', r'\bsometimes\b', r'\bintermittent\b',
    r'\bflaky\b', r'\binconsistent\b', r'\bduplicate\b',
    r'\bborder\b', r'\bpadding\b', r'\bmargin\b', r'\bresponsive\b',
    r'\bmobile\b', r'\bbrowser\s+compat\b',
]

LOW_PATTERNS = [
    r'\benhancement\b', r'\bfeature\s+request\b', r'\bsuggestion\b',
    r'\bconsider\b', r'\bwould\s+be\s+nice\b', r'\boptional\b',
    r'\bdocumentation\b', r'\bdocs?\b', r'\breadme\b', r'\bcomment\b',
    r'\brefactor\b', r'\bclean\s*up\b', r'\bcodebase\b',
    r'\bunit\s+test\b', r'\bintegration\s+test\b',
    r'\bci\b', r'\bcd\b', r'\bdependency\b', r'\bdependencies\b',
    r'\bupdate\b', r'\bupgrade\b', r'\bminor\b', r'\btrivial\b',
    r'\bcosmetic\b', r'\bnit\b', r'\btypo\s+fix\b', r'\bchangelog\b',
]


def score_text(text: str, patterns: list[str]) -> int:
    text = text.lower()
    return sum(1 for p in patterns if re.search(p, text))


def predict_priority_and_confidence(title: str, description: str) -> tuple[str, float]:
    # Weight title 2x — the title is the most signal-dense part
    combined = f"{title} {title} {description or ''}"

    scores = {
        "CRITICAL": score_text(combined, CRITICAL_PATTERNS),
        "HIGH":     score_text(combined, HIGH_PATTERNS),
        "MEDIUM":   score_text(combined, MEDIUM_PATTERNS),
        "LOW":      score_text(combined, LOW_PATTERNS),
    }

    total = sum(scores.values())
    if total == 0:
        return "LOW", 0.50

    winner = max(scores, key=lambda k: scores[k])
    # Confidence scales between 0.55 (tie) → 0.95 (winner dominates)
    ratio = scores[winner] / total
    confidence = round(min(0.95, 0.55 + ratio * 0.40), 2)
    return winner, confidence


# ─── Duplicate detection via TF-IDF cosine similarity ──────────────────────

DUPLICATE_THRESHOLD = 0.72


def check_duplicate_similarity(
    title: str, description: str, existing: list[dict]
) -> tuple[bool, str | None, float]:
    if not existing:
        return False, None, 0.0

    new_text = f"{title} {description or ''}".strip()
    existing_texts = [
        f"{e.get('title', '')} {e.get('description', '') or ''}".strip()
        for e in existing
    ]

    all_texts = [new_text] + existing_texts

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        if best_score >= DUPLICATE_THRESHOLD:
            dup_title = existing[best_idx].get("title", f"Issue #{best_idx}")
            return True, dup_title, round(best_score, 3)

        return False, None, round(best_score, 3)

    except Exception:
        return False, None, 0.0


# ─── Endpoints ──────────────────────────────────────────────────────────────

@app.post("/api/ml/predict", response_model=PredictionResponse)
async def predict_priority(issue: IssueRequest, _: str = Depends(verify_api_key)):
    priority, confidence = predict_priority_and_confidence(
        issue.title, issue.description or ""
    )
    return PredictionResponse(predicted_priority=priority, confidence_score=confidence)


@app.post("/api/ml/duplicate-check", response_model=DuplicateResponse)
async def check_duplicate(request: DuplicateRequest, _: str = Depends(verify_api_key)):
    is_dup, dup_of, score = check_duplicate_similarity(
        request.title, request.description or "", request.existing_issues
    )
    return DuplicateResponse(
        is_duplicate=is_dup, duplicate_of=dup_of, similarity_score=score
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    # Bind to localhost only — not accessible from external network
    uvicorn.run(app, host="127.0.0.1", port=8000)
