import os
import re
import json
import time
import threading
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Tuple, List, Optional

from dotenv import load_dotenv
from flask import Flask, render_template, redirect, url_for, abort, send_from_directory, request
from openai import OpenAI
import markdown as md

# -----------------------
# Env / app setup
# -----------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")  # explicit path helps on Windows

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not found. Put it in a .env file next to app.py as OPENAI_API_KEY=...")

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=api_key)

GENERATED_DIR = BASE_DIR / "generated_projects"
GENERATED_DIR.mkdir(exist_ok=True)

app = Flask(__name__)

# -----------------------
# Job system (in-memory)
# -----------------------
JOBS = {}  # job_id -> {"status": "queued|running|done|error", "project": str|None, "error": str|None}
JOBS_LOCK = threading.Lock()

# -----------------------
# Quality modes
# -----------------------
QUALITY_PRESETS = {
    "small": {
        "max_files": 8,
        "max_total_chars": 60_000,
        "max_file_chars": 20_000,
        "repair_passes": 1,
        "temperature": 1.15,
    },
    "standard": {
        "max_files": 18,
        "max_total_chars": 160_000,
        "max_file_chars": 40_000,
        "repair_passes": 2,
        "temperature": 1.10,
    },
    "high": {
        "max_files": 35,
        "max_total_chars": 350_000,
        "max_file_chars": 80_000,
        "repair_passes": 3,
        "temperature": 1.05,
    },
}
DEFAULT_QUALITY = "standard"

# -----------------------
# Safety / constraints
# -----------------------
# Schema needs a fixed max; we'll set it to the highest preset and enforce per-quality in code.
SCHEMA_MAX_FILES = max(p["max_files"] for p in QUALITY_PRESETS.values())

ALLOWED_TEXT_EXT = {
    ".md", ".txt", ".py", ".js", ".ts", ".html", ".css", ".json", ".yml", ".yaml",
    ".gitignore", ".env.example", ".toml", ".ini", ".sh"
}

KEEP_SENTINEL = "._keep"


def _project_dir(project_name: str) -> Path:
    return GENERATED_DIR / project_name


def _is_kept(project_dir: Path) -> bool:
    return (project_dir / KEEP_SENTINEL).exists()


def _set_kept(project_dir: Path, kept: bool) -> None:
    sentinel = project_dir / KEEP_SENTINEL
    if kept:
        sentinel.write_text("keep", encoding="utf-8")
    else:
        if sentinel.exists():
            sentinel.unlink(missing_ok=True)


def _delete_project_dir(project_dir: Path) -> None:
    # Safety: ensure it's inside GENERATED_DIR
    project_dir = project_dir.resolve()
    gen_dir = GENERATED_DIR.resolve()
    if gen_dir not in project_dir.parents:
        raise ValueError("Refusing to delete outside generated_projects.")
    if project_dir.exists() and project_dir.is_dir():
        shutil.rmtree(project_dir)



def _safe_slug(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9\- _]", "", name)
    name = re.sub(r"\s+", "-", name)
    name = re.sub(r"-{2,}", "-", name)
    return name[:48] or "project"


def _is_safe_relpath(p: str) -> bool:
    # no absolute paths, no traversal, no drive letters
    if not p or p.startswith(("/", "\\")) or ":" in p:
        return False
    parts = Path(p).parts
    if any(part in ("..",) for part in parts):
        return False
    return True


def _ext_allowed(p: str) -> bool:
    ext = Path(p).suffix.lower()
    # allow dotfiles with no suffix (e.g. .gitignore) explicitly
    if Path(p).name in {".gitignore"}:
        return True
    return ext in ALLOWED_TEXT_EXT


def _enforce_limits(spec: dict, preset: dict) -> None:
    files = spec.get("files", [])
    if not isinstance(files, list) or not files:
        raise ValueError("No files returned.")

    if len(files) > preset["max_files"]:
        raise ValueError(f"Too many files ({len(files)}). Limit is {preset['max_files']} for this quality mode.")

    total = 0
    for f in files:
        path = f.get("path", "")
        content = f.get("content", "")
        if not isinstance(path, str) or not isinstance(content, str):
            raise ValueError("File entries must have string path/content.")
        if not _is_safe_relpath(path):
            raise ValueError(f"Unsafe path: {path}")
        if not _ext_allowed(path):
            raise ValueError(f"Disallowed extension: {path}")
        if len(content) > preset["max_file_chars"]:
            raise ValueError(f"File too large: {path}")
        total += len(content)
        if total > preset["max_total_chars"]:
            raise ValueError("Project too large (total char limit exceeded).")


def _write_project(spec: dict) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    project_slug = _safe_slug(spec["project_name"])
    folder_name = f"{project_slug}-{stamp}"
    project_dir = GENERATED_DIR / folder_name
    project_dir.mkdir(parents=True, exist_ok=False)

    for f in spec["files"]:
        rel = Path(f["path"])
        full = project_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(f["content"], encoding="utf-8")

    return folder_name


# -----------------------
# OpenAI project schema
# -----------------------
PROJECT_SCHEMA = {
    "name": "project_spec",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["project_name", "description", "language", "run_instructions", "files"],
        "properties": {
            "project_name": {"type": "string"},
            "description": {"type": "string"},
            "language": {"type": "string"},
            "run_instructions": {"type": "string"},
            "files": {
                "type": "array",
                "minItems": 1,
                "maxItems": SCHEMA_MAX_FILES,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "content"],
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
        },
    },
}

# -----------------------
# Prompts
# -----------------------
REPAIR_SYSTEM_PROMPT = """You are a senior software engineer fixing a generated project.

Goal: make the project runnable and cohesive while preserving its original idea.

Rules:
- Return JSON only, matching the provided schema (no markdown).
- Fix broken references, missing files, missing CSS/JS includes, obvious runtime/syntax issues.
- Ensure README.md contains correct run instructions.
- Keep everything self-contained (no paid APIs, no hidden network dependencies).
- Do NOT add malware, hacking instructions, or anything unsafe.
"""

BASE_SYSTEM_PROMPT = """You are a software project generator.

Create ONE complete project that is fun, creative, and genuinely buildable.

Hard constraints:
- Return JSON only (no markdown, no extra text).
- Include README.md with overview + how to run.
- Keep everything self-contained.
- No paid APIs, no copyrighted text dumps, no malware or hacking instructions.

Quality rules:
- If it's a web project:
  - MUST include index.html
  - MUST include at least one stylesheet referenced from index.html
  - MUST include at least one JS file referenced from index.html
  - Provide modern-ish styling (layout, spacing, typography) so it looks decent.
- If it's Python:
  - Must be syntactically valid
  - Must have an entrypoint (main.py or app.py)
"""

THREEJS_HINT = """Preferred stack: Three.js (3D web).

Requirements (strict):
- Use ES modules.
- index.html must include:
  - <script type="importmap"> that maps "three" and "three/addons/" to a CDN (jsDelivr preferred)
  - <script type="module" src="main.js"></script>
  - link to style.css
- Include these files at minimum: index.html, style.css, main.js, README.md
- README.md MUST instruct running via a local server (example: python -m http.server 8000)
  and then open http://localhost:8000
- Avoid build tooling (no npm/vite) unless absolutely necessary.
- Make it a small playable 3D experience (movement/interaction/scoring).
"""


def _stack_rules(stack: str) -> str:
    stack = (stack or "random").strip().lower()
    if stack == "threejs":
        return THREEJS_HINT
    if stack == "web":
        return "Preferred stack: Web (HTML/CSS/JS). Make a nice-looking interactive page/app."
    if stack == "python":
        return "Preferred stack: Python. Make a useful CLI/tool or small game."
    if stack == "api":
        return "Preferred stack: Small local API (Flask or minimal Node). Keep it runnable and documented."
    return "Stack: random (you choose the best fit)."


# -----------------------
# Web/Python smoke tests
# -----------------------
def _extract_web_refs(index_html: str) -> Tuple[List[str], List[str]]:
    """
    Returns (css_refs, js_refs) extracted from <link rel="stylesheet" href="...">
    and <script src="..."></script>.
    Only extracts relative refs (no http/https).
    """
    css = re.findall(
        r'<link[^>]*rel=["\']stylesheet["\'][^>]*href=["\']([^"\']+)["\']',
        index_html,
        flags=re.I,
    )
    js = re.findall(r'<script[^>]*src=["\']([^"\']+)["\']', index_html, flags=re.I)

    def keep_local(paths):
        out = []
        for p in paths:
            p = p.strip()
            if p.startswith(("http://", "https://", "//")):
                continue
            p = p.split("#")[0].split("?")[0]
            out.append(p)
        return out

    return keep_local(css), keep_local(js)


def _is_threejs_project(spec: dict, explicit_stack: str) -> bool:
    if (explicit_stack or "").lower() == "threejs":
        return True
    # fallback detection: any file content importing "three"
    for f in spec.get("files", []):
        if not isinstance(f.get("content"), str):
            continue
        c = f["content"]
        if 'from "three"' in c or "from 'three'" in c or 'import "three"' in c:
            return True
    return False


def smoke_test_project_spec(spec: dict, explicit_stack: str = "random") -> List[str]:
    """
    Returns a list of issues found. Empty list => passes.
    Structural correctness + basic web/python sanity.
    """
    issues = []
    files = spec.get("files", [])
    path_set = {f.get("path") for f in files if isinstance(f.get("path"), str)}

    # Basic required file sanity
    if "README.md" not in path_set:
        issues.append("Missing README.md (required).")

    # --- Web project checks ---
    if "index.html" in path_set:
        index = next((f["content"] for f in files if f.get("path") == "index.html"), "")
        if not index.strip():
            issues.append("index.html is empty.")
        else:
            css_refs, js_refs = _extract_web_refs(index)

            if not css_refs:
                issues.append("index.html does not reference a stylesheet (<link rel='stylesheet' ...>).")
            if not js_refs:
                issues.append("index.html does not reference a script (<script src='...'>).")

            for ref in css_refs + js_refs:
                if ref not in path_set:
                    issues.append(f"index.html references '{ref}' but that file is missing.")

        # Three.js-specific sanity (if requested or detected)
        if _is_threejs_project(spec, explicit_stack):
            if "main.js" not in path_set:
                issues.append("Three.js project missing main.js entry file.")
            if "style.css" not in path_set:
                issues.append("Three.js project missing style.css.")

            if '<script type="importmap"' not in index and "<script type='importmap'" not in index:
                issues.append("Three.js project missing <script type='importmap'> in index.html.")
            # require module entry
            if 'type="module"' not in index and "type='module'" not in index:
                issues.append("Three.js project should load scripts with type='module' in index.html.")

            # README should mention a server
            readme = next((f["content"] for f in files if f.get("path") == "README.md"), "")
            if "http.server" not in readme and "localhost" not in readme:
                issues.append("Three.js README should explain running a local server (e.g., python -m http.server).")

    # --- Python checks ---
    py_files = [f for f in files if isinstance(f.get("path"), str) and f["path"].endswith(".py")]
    if py_files:
        if "main.py" not in path_set and "app.py" not in path_set:
            issues.append("Python project has .py files but no obvious entrypoint (main.py or app.py).")
        for f in py_files:
            p = f["path"]
            content = f.get("content", "")
            try:
                compile(content, p, "exec")
            except SyntaxError as e:
                issues.append(f"Python syntax error in {p}: {e.msg} (line {e.lineno}).")

    return issues


# -----------------------
# Generate / repair
# -----------------------
def generate_project_spec(seed: Optional[str], quality: str, stack: str) -> dict:
    preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS[DEFAULT_QUALITY])
    theme = seed.strip() if seed else ""

    system_prompt = (
        BASE_SYSTEM_PROMPT
        + "\n\n"
        + f"Quality level: {quality}\n"
        + f"Max files (soft): {preset['max_files']}\n"
        + _stack_rules(stack)
    )

    user_prompt = f"""
Generate a completely original software project idea and its full starter code.

Make it feel random and creative, but still runnable.

Theme hint (optional): {theme}

Return JSON matching the schema exactly.
""".strip()

    last_err = None
    for _ in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=preset["temperature"],
                response_format={"type": "json_schema", "json_schema": PROJECT_SCHEMA},
            )
            spec = json.loads(resp.choices[0].message.content)
            _enforce_limits(spec, preset)
            return spec
        except Exception as e:
            last_err = e
            time.sleep(0.25)

    raise RuntimeError(f"Failed to generate a valid project: {last_err}")


def repair_project_spec(original_spec: dict, issues: List[str], seed: Optional[str], quality: str, stack: str) -> dict:
    preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS[DEFAULT_QUALITY])
    theme = (seed or "").strip()

    user_prompt = f"""
This generated project has problems.

Issues detected:
{json.dumps(issues, indent=2)}

Requested stack: {stack}
Quality: {quality}
Theme hint (optional): {theme}

Project JSON:
{json.dumps(original_spec, ensure_ascii=False)}

Fix the project. Return the full corrected project JSON (same schema).
""".strip()

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": REPAIR_SYSTEM_PROMPT + "\n\n" + _stack_rules(stack)},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        response_format={"type": "json_schema", "json_schema": PROJECT_SCHEMA},
    )

    spec = json.loads(resp.choices[0].message.content)
    _enforce_limits(spec, preset)
    return spec


# -----------------------
# Background job runner
# -----------------------
def _run_generation_job(job_id: str, seed: str, quality: str, stack: str):
    try:
        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS[DEFAULT_QUALITY])

        with JOBS_LOCK:
            JOBS[job_id]["status"] = "running"

        # Pass 1: generate
        spec = generate_project_spec(seed=seed, quality=quality, stack=stack)
        issues = smoke_test_project_spec(spec, explicit_stack=stack)

        # Repair passes depend on quality
        for _ in range(preset["repair_passes"]):
            if not issues:
                break
            spec = repair_project_spec(spec, issues, seed=seed, quality=quality, stack=stack)
            issues = smoke_test_project_spec(spec, explicit_stack=stack)

        # Last resort: regenerate once + repair loop again
        if issues:
            spec = generate_project_spec(seed=seed, quality=quality, stack=stack)
            issues = smoke_test_project_spec(spec, explicit_stack=stack)

            for _ in range(preset["repair_passes"]):
                if not issues:
                    break
                spec = repair_project_spec(spec, issues, seed=seed, quality=quality, stack=stack)
                issues = smoke_test_project_spec(spec, explicit_stack=stack)

        if issues:
            raise RuntimeError(f"Quality check failed: {issues}")

        folder = _write_project(spec)

        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["project"] = folder

    except Exception as e:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)


# -----------------------
# Routes
# -----------------------
@app.get("/")
def index():
    return render_template("index.html", model=MODEL)

@app.get("/generate")
def generate():
    seed = request.args.get("seed", "")
    quality = (request.args.get("quality", DEFAULT_QUALITY) or DEFAULT_QUALITY).lower()
    stack = (request.args.get("stack", "random") or "random").lower()

    keep = (request.args.get("keep", "0") or "0").strip() in ("1", "true", "yes", "on")

    if quality not in QUALITY_PRESETS:
        quality = DEFAULT_QUALITY

    allowed_stacks = {"random", "web", "threejs", "python", "api"}
    if stack not in allowed_stacks:
        stack = "random"

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "queued", "project": None, "error": None}

    def run_job():
        _run_generation_job(job_id, seed, quality, stack)
        # If generation succeeded, apply initial keep choice
        with JOBS_LOCK:
            proj = JOBS.get(job_id, {}).get("project")
            status_ = JOBS.get(job_id, {}).get("status")
        if status_ == "done" and proj:
            pdir = _project_dir(proj)
            if pdir.exists():
                _set_kept(pdir, keep)

    t = threading.Thread(target=run_job, daemon=True)
    t.start()

    return redirect(url_for("generating", job_id=job_id))


@app.get("/generating/<job_id>")
def generating(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        abort(404)
    return render_template("generating.html", job_id=job_id)


@app.get("/status/<job_id>")
def status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return {"status": "missing"}, 404
    return {
        "status": job["status"],
        "project": job["project"],
        "error": job["error"],
    }


@app.get("/project/<project_name>")
def project_view(project_name):
    project_dir = GENERATED_DIR / project_name
    kept = _is_kept(project_dir)
    if not project_dir.exists():
        abort(404)

    files = sorted([p.relative_to(project_dir).as_posix() for p in project_dir.rglob("*") if p.is_file()])

    readme_text = ""
    readme_md = project_dir / "README.md"
    if readme_md.exists():
        readme_text = readme_md.read_text(encoding="utf-8")

    readme_html = md.markdown(readme_text) if readme_text else ""

    is_web = (project_dir / "index.html").exists()

    preferred = None
    for candidate in ("README.md", "index.html", "main.js", "main.py", "app.py"):
        if (project_dir / candidate).exists():
            preferred = candidate
            break

    return render_template(
        "project.html",
        project_name=project_name,
        files=files,
        readme_html=readme_html,
        is_web=is_web,
        preferred_file=preferred,
        kept=kept,
    )

@app.get("/project/<project_name>/file/<path:relpath>")
def view_file(project_name, relpath):
    project_dir = GENERATED_DIR / project_name
    if not project_dir.exists():
        abort(404)
    if not _is_safe_relpath(relpath):
        abort(400, "Unsafe path")

    full = project_dir / relpath
    if not full.exists() or not full.is_file():
        abort(404)

    if not _ext_allowed(relpath):
        abort(403, "File type not viewable")

    return send_from_directory(project_dir, relpath)


@app.get("/project/<project_name>/run/")
def run_project_root(project_name):
    project_dir = GENERATED_DIR / project_name
    index_file = project_dir / "index.html"
    if not index_file.exists():
        abort(404, "No index.html to run")
    # Serve index.html from a *directory-style* URL so relative assets load under /run/
    return send_from_directory(project_dir, "index.html")


@app.get("/project/<project_name>/run/<path:relpath>")
def run_project_file(project_name, relpath):
    project_dir = GENERATED_DIR / project_name
    if not project_dir.exists():
        abort(404)
    if not _is_safe_relpath(relpath):
        abort(400, "Unsafe path")

    full = project_dir / relpath
    if not full.exists() or not full.is_file():
        abort(404)

    return send_from_directory(project_dir, relpath)

@app.get("/project/<project_name>/assets/<path:relpath>")
def project_assets(project_name, relpath):
    project_dir = GENERATED_DIR / project_name
    if not project_dir.exists():
        abort(404)
    if not _is_safe_relpath(relpath):
        abort(400, "Unsafe path")
    full = project_dir / relpath
    if not full.exists() or not full.is_file():
        abort(404)
    return send_from_directory(project_dir, relpath)

@app.post("/project/<project_name>/keep")
def set_keep(project_name):
    project_dir = _project_dir(project_name)
    if not project_dir.exists():
        abort(404)

    data = request.get_json(silent=True) or {}
    kept = bool(data.get("kept", False))

    _set_kept(project_dir, kept)
    return {"ok": True, "kept": kept}


@app.post("/project/<project_name>/delete")
def delete_project(project_name):
    project_dir = _project_dir(project_name)
    if not project_dir.exists():
        return {"ok": True, "deleted": False}

    # Only allow delete if not kept (prevents accidents)
    if _is_kept(project_dir):
        return {"ok": False, "error": "Project is marked kept; unkeep it first."}, 409

    _delete_project_dir(project_dir)
    return {"ok": True, "deleted": True}

if __name__ == "__main__":
    app.run(debug=True, port=5000)
