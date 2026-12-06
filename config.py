"""Every setting the project reads, in one place.

Nothing else reads os.environ. Paths, the pinned clock, model ids and the tool
server's address all come from here, so a reader can see the whole configuration
surface in one file.
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# The NovaOps dataset is course material and is NOT committed to this repository
# (it contains the restricted manager playbook). It is read from the course's
# project folder by default; point NOVAOPS_DATA_DIR elsewhere to override.
DATA_DIR = Path(
    os.environ.get(
        "NOVAOPS_DATA_DIR",
        ROOT.parent / "project" / "novaops-enterprise-agent-dataset",
    )
)
SPEC_DIR = DATA_DIR.parent                     # PROJECT-DESCRIPTION.md, GOLDEN-DATASETS.json, ...
GOLDEN_PATH = SPEC_DIR / "GOLDEN-DATASETS.json"
EVAL_INPUTS_PATH = SPEC_DIR / "EVALUATION-INPUTS.yaml"
DOCS_DIR = DATA_DIR / "documents"
DB_SOURCE_DIR = DATA_DIR / "database"          # schema.sql + seed.sql
VENDOR_DIR = DATA_DIR / "workflows" / "vendor"  # Workflow 3: schema + three sources
RENEWAL_DIR = DATA_DIR / "workflows" / "renewal"  # Workflow 4: events, replies, schema

# Local, generated, gitignored state.
VAR_DIR = ROOT / "var"
DB_PATH = Path(os.environ.get("NOVAOPS_DB_PATH", VAR_DIR / "novaops.db"))
INDEX_DIR = VAR_DIR / "index"
# Renewal (Workflow 4): the LangGraph checkpointer that holds a paused renewal run.
RENEWAL_CHECKPOINT_DB = Path(os.environ.get("NOVAOPS_RENEWAL_CHECKPOINTS", VAR_DIR / "renewal_checkpoints.db"))

# The pinned clock. Every case in the evaluation set runs "as of" this date;
# nothing in the system reads the real date (see PROJECT-DESCRIPTION §13).
AS_OF = date.fromisoformat(os.environ.get("NOVAOPS_AS_OF", "2026-07-01"))

# Bedrock.
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
EMBED_MODEL_ID = os.environ.get("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")

# Which way model calls go (llm.py; Milestone 9). "bedrock": boto3 with this process's AWS
# credentials. "gateway": the LiteLLM gateway with a gateway key; the containers run this
# way and hold no AWS credentials (§16). The aliases are the gateway's approved model names.
MODEL_BACKEND = os.environ.get("MODEL_BACKEND", "bedrock").lower()
LITELLM_BASE_URL = os.environ.get("LITELLM_BASE_URL", "http://127.0.0.1:4000")
LITELLM_API_KEY = os.environ.get("LITELLM_API_KEY", "")
GATEWAY_CHAT_ALIAS = os.environ.get("GATEWAY_CHAT_ALIAS", "novaops-approved")
GATEWAY_EMBED_ALIAS = os.environ.get("GATEWAY_EMBED_ALIAS", "novaops-embed")

# Langfuse. The SDK reads these itself; evals.judges needs them for the public REST API.
LANGFUSE_BASE_URL = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
EMBED_DIM = 1024

# Search tuning, PROMOTED by a person from the improvement loop (evals/loop.py --promote;
# Milestone 8). The file is committed; without it the search is the original top-5.
# k: passages returned; pool: candidates fetched before re-ranking; per_doc_cap: at most this
# many passages per document; mmr_lambda: relevance vs diversity (1.0 = relevance only);
# lead: the first `lead` passages are chosen by relevance alone, per_doc_cap applies after them;
# preamble_penalty: subtracted from the score of a document's opening passage (no section);
# drop_redundant_preamble: drop an opening passage whose whole text is already the header
# that every passage of that document carries (retrieval.HEADER_CHARS);
# hybrid: also rank by exact words (BM25) and combine: "rrf" (reciprocal rank fusion) or a
# weight w for score = vector + w * (bm25 / best bm25). None = vector search only.
RETRIEVAL_TUNING_PATH = ROOT / "retrieval_tuning.json"
RETRIEVAL_TUNING_DEFAULT = {"k": 5, "pool": 5, "per_doc_cap": None, "mmr_lambda": None, "lead": 0,
                            "preamble_penalty": None, "drop_redundant_preamble": False,
                            "hybrid": None}


def retrieval_tuning() -> dict:
    import json
    if RETRIEVAL_TUNING_PATH.exists():
        promoted = json.loads(RETRIEVAL_TUNING_PATH.read_text(encoding="utf-8"))
        return {**RETRIEVAL_TUNING_DEFAULT, **promoted.get("tuning", {})}
    return dict(RETRIEVAL_TUNING_DEFAULT)

# The tool server. Port 9890 so it can run alongside the lesson servers (9877/9878).
MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "9890"))
MCP_URL = os.environ.get("MCP_URL", f"http://{MCP_HOST}:{MCP_PORT}/mcp")

# The agent API (api/app.py; Milestone 9). 0.0.0.0 inside a container, set by compose.
API_HOST = os.environ.get("NOVAOPS_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("NOVAOPS_API_PORT", "8000"))

# The renewal worker (renewal/worker.py): how often it drains the inbox, and the heartbeat
# file its container health check reads.
WORKER_POLL_SECONDS = float(os.environ.get("NOVAOPS_WORKER_POLL_SECONDS", "3"))
WORKER_HEARTBEAT = VAR_DIR / "renewal_worker.heartbeat"

# The optional browser UI (ui/app.py). Local only.
UI_HOST = os.environ.get("NOVAOPS_UI_HOST", "127.0.0.1")
UI_PORT = int(os.environ.get("NOVAOPS_UI_PORT", "8090"))

# Caller identity travels to the tool server in this HTTP header, set by
# application code from the authenticated caller. It is never a tool argument,
# so the model can neither see nor choose who it is acting for.
CALLER_HEADER = "x-novaops-caller"

# The turn's request id rides along in this header on every MCP call, and the server
# writes it into audit_log for every write, so one id joins the Langfuse trace, the
# tool calls and the database rows. A resumed turn keeps the paused turn's id (§3.3).
REQUEST_HEADER = "x-novaops-request-id"
