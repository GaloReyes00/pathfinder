"""Extract technical skills from a job posting.

The default extractor is a small, deterministic vocabulary matcher. If a Hugging Face
Inference API token is available, PATHFINDER_USE_HF_LLM=1 enables an LLM-assisted
extractor; the vocabulary matcher remains the fallback.
"""
import json
import os
import re


SKILL_ALIASES = {
    "Python": ["python"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C": ["c"],
    "JavaScript": ["javascript", "js"],
    "HTML": ["html"],
    "CSS": ["css"],
    "SQL": ["sql", "postgresql"],
    "MATLAB": ["matlab"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Apache Spark": ["apache spark"],
    "Apache Airflow": ["apache airflow"],
    "ETL pipelines": ["etl pipeline", "etl pipelines", "extract transform load"],
    "distributed systems": ["distributed systems", "distributed storage system", "distributed storage", "fault tolerance", "partitioning"],
    "data structures": ["data structures"],
    "algorithms": ["algorithms", "algorithm analysis"],
    "artificial intelligence": ["artificial intelligence", "ai"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "deep neural nets", "deep neural networks"],
    "neural networks": ["neural networks", "neural nets"],
    "natural language processing": ["natural language processing", "nlp", "text processing", "text-processing"],
    "databases": ["databases", "database", "data warehouse", "on-device database"],
    "database design": ["database design", "database schema", "relational schema", "relational schemas", "design tables"],
    "cybersecurity": ["cybersecurity", "computer security", "security engineering"],
    "cryptography": ["cryptography", "encryption", "key management"],
    "data privacy": ["data privacy", "privacy regulations", "privacy protection"],
    "computer networks": ["computer networks", "networking", "networking basics", "high-speed networking", "tcp/ip", "dns", "tls", "firewalls", "sockets"],
    "TCP/IP": ["tcp/ip"],
    "Linux": ["linux"],
    "operating systems": ["operating systems", "operating system internals", "os internals", "kernel modules", "device drivers", "virtual memory", "file systems"],
    "software engineering": ["software engineering", "release process"],
    "object-oriented programming": ["object-oriented programming", "object oriented programming", "object-oriented design", "oop"],
    "web development": ["web development", "web applications", "front end", "front-end", "frontend", "responsive front ends"],
    "mobile development": ["mobile development", "mobile developer", "mobile app", "mobile apps", "native app", "cross-platform app", "iphone", "ios", "android", "swift", "kotlin", "react native", "flutter"],
    "React": ["react"],
    "Node.js": ["node.js", "nodejs"],
    "Git": ["git"],
    "version control": ["version control"],
    "network protocols": ["network protocols", "dns", "tls", "firewalls"],
    "user interface design": ["user interface design", "user interface", "interface design", "ui patterns", "user experience", "usability", "ux", "accessible screens", "figma"],
}

SKILL_VOCABULARY = list(SKILL_ALIASES)


def _contains_phrase(text, phrase):
    """Match a phrase without accidentally matching it inside a longer word."""
    if phrase.lower() == "c":
        return re.search(r"(?<![\w+#])c(?![\w+#])", text, re.IGNORECASE) is not None
    if phrase.lower() in ("c++", "cpp"):
        pattern = r"(?<![\w+#])" + re.escape(phrase) + r"(?![\w+#])"
    else:
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def extract_skills_from_text(job_posting):
    """Extract recognized skills using the local vocabulary."""
    text = job_posting.lower()
    skills = []

    for skill, aliases in SKILL_ALIASES.items():
        if skill == "React" and _contains_phrase(text, "react native"):
            continue
        if any(_contains_phrase(text, alias) for alias in aliases):
            skills.append(skill)

    return skills


def call_hf_chat(messages, max_tokens=400, temperature=0.1, model=None):
    """Call a chat model.

    If PATHFINDER_LLM_BASE_URL is set, the call goes to that OpenAI-compatible API (see
    pathfinder/llm.py); this is the free route, for example Groq. Otherwise it calls a Hugging Face
    model using HF_TOKEN from the environment, which needs paid Inference Providers credits.
    """
    from pathfinder import llm
    if llm.configured():
        return llm.chat(messages, max_tokens=max_tokens, temperature=temperature, model=model)

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Add it as a Colab secret or environment variable.")

    from huggingface_hub import InferenceClient

    model_name = model or os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    client = InferenceClient(model=model_name, token=token)
    response = client.chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def _skills_from_model(job_posting):
    prompt = (
        "Extract technical skills explicitly requested in this job posting. "
        "Return only a JSON array of skill names. Do not infer unrelated skills.\n\n"
        + job_posting
    )
    answer = call_hf_chat([
        {"role": "system", "content": "You extract technical skills from job descriptions."},
        {"role": "user", "content": prompt},
    ])

    match = re.search(r"\[[\s\S]*?\]", answer)
    if not match:
        return []

    try:
        model_skills = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    if not isinstance(model_skills, list):
        return []

    # Convert model wording to the project's standard skill names.
    found = []
    for item in model_skills:
        if not isinstance(item, str):
            continue
        for skill, aliases in SKILL_ALIASES.items():
            if item.strip().lower() == skill.lower() or any(
                item.strip().lower() == alias.lower() for alias in aliases
            ):
                if skill not in found:
                    found.append(skill)
                break
    return found


def extract_skills(job_posting, use_llm=None):
    """Extract technical skills from a job posting.

    Set PATHFINDER_USE_HF_LLM=1 to try Hugging Face first. If the model is unavailable,
    the local vocabulary extractor is used so the rest of the application can still run.
    """
    if not isinstance(job_posting, str) or not job_posting.strip():
        raise ValueError("Job posting cannot be empty.")

    if use_llm is None:
        use_llm = os.getenv("PATHFINDER_USE_HF_LLM", "0") == "1"

    if use_llm:
        try:
            model_skills = _skills_from_model(job_posting)
            if model_skills:
                return model_skills
        except Exception:
            pass

    return extract_skills_from_text(job_posting)
