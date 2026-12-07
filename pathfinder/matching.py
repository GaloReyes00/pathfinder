"""Rank SFSU courses by how well they support skills from a job posting."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_FILE = DATA_DIR / "courses.json"
COURSE_SKILLS_FILE = DATA_DIR / "course_skills.json"
EMBEDDING_MODEL_NAME = os.getenv(
    "PATHFINDER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_THRESHOLD = 0.42


# Conservative related terms used if the embedding model is unavailable.
SKILL_TOPICS = {
    "SQL": ["database systems", "relational database", "database design"],
    "databases": ["database systems", "relational database", "data management"],
    "database design": ["data modeling", "database systems"],
    "AWS": ["cloud computing", "cloud services"],
    "Azure": ["cloud computing", "cloud services"],
    "Google Cloud": ["cloud computing", "cloud services"],
    "Apache Spark": ["big data", "distributed computing"],
    "Apache Airflow": ["workflow automation", "data pipelines"],
    "ETL pipelines": ["data integration", "etl", "data pipelines"],
    "distributed systems": ["distributed computing", "distributed systems"],
    "data structures": ["data structures"],
    "algorithms": ["algorithm analysis"],
    "machine learning": ["machine learning", "predictive modeling"],
    "deep learning": ["deep learning", "neural networks"],
    "artificial intelligence": ["artificial intelligence", "intelligent systems"],
    "neural networks": ["neural networks", "deep learning"],
    "natural language processing": ["natural language processing", "language processing"],
    "cybersecurity": ["computer security", "network security"],
    "cryptography": ["cryptography", "information security"],
    "data privacy": ["data privacy", "information security"],
    "computer networks": ["computer networks", "network protocols"],
    "Linux": ["linux", "unix"],
    "operating systems": ["operating system principles", "operating systems"],
    "software engineering": ["software engineering"],
    "web development": ["web software development", "web development"],
    "mobile development": ["mobile applications", "mobile development"],
    "user interface design": ["user interface design", "human-computer interaction"],
}


def _normalize(text):
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _contains_phrase(text, phrase):
    phrase = _normalize(phrase)
    if not phrase:
        return False
    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return re.search(pattern, text) is not None


def _course_id(course_id):
    return re.sub(r"\s+", " ", str(course_id).strip().upper())


def load_courses():
    """Load the SFSU course dataset."""
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_course_skills():
    """Load the manually reviewed skill tags for each course."""
    if not COURSE_SKILLS_FILE.exists():
        return {}
    with open(COURSE_SKILLS_FILE, "r", encoding="utf-8") as file:
        items = json.load(file)
    return {
        _course_id(item.get("course_id")): item.get("skills", [])
        for item in items
    }


@lru_cache(maxsize=1)
def _load_embedding_model():
    """Load the sentence-transformer once. Return None if it is unavailable."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception:
        return None


def _get_courses(courses):
    if courses is None:
        return load_courses()
    if isinstance(courses, dict):
        return list(courses.values())
    return courses


def score_courses(skills, courses=None, use_embeddings=None):
    """Rank courses using reviewed course tags, direct text matches, and embeddings.

    Direct matches receive full credit. A close keyword or semantic match receives partial
    credit. If sentence-transformers cannot load, the reviewed tags and keyword rules still work.
    The return format remains compatible with planner.build_plan().
    """
    if not isinstance(skills, list):
        raise ValueError("Skills must be a list.")

    clean_skills = []
    seen = set()
    for skill in skills:
        if isinstance(skill, str) and skill.strip():
            key = _normalize(skill)
            if key not in seen:
                clean_skills.append(skill.strip())
                seen.add(key)

    course_list = _get_courses(courses)
    course_skill_map = load_course_skills()

    if use_embeddings is None:
        use_embeddings = os.getenv("PATHFINDER_USE_EMBEDDINGS", "1") == "1"

    model = _load_embedding_model() if use_embeddings and clean_skills else None
    similarities = None

    if model is not None and course_list and clean_skills:
        try:
            course_texts = []
            for course in course_list:
                tags = course_skill_map.get(_course_id(course.get("id")), [])
                course_texts.append(
                    course.get("title", "") + ". " +
                    course.get("description", "") + ". Skills: " + ", ".join(tags)
                )
            skill_vectors = model.encode(clean_skills, normalize_embeddings=True)
            course_vectors = model.encode(course_texts, normalize_embeddings=True)
            similarities = skill_vectors @ course_vectors.T
        except Exception:
            similarities = None
            model = None

    results = []

    for course_index, course in enumerate(course_list):
        course_id = course.get("id")
        tags = course_skill_map.get(_course_id(course_id), [])
        searchable_text = _normalize(
            course.get("title", "") + " " + course.get("description", "")
        )
        tag_set = {_normalize(tag) for tag in tags}

        matched_skills = []
        related_matches = []
        match_evidence = {}
        skill_scores = {}

        for skill_index, skill in enumerate(clean_skills):
            skill_key = _normalize(skill)
            direct_evidence = None

            if skill_key in tag_set:
                direct_evidence = "course skill dataset"
            elif _contains_phrase(searchable_text, skill):
                direct_evidence = skill

            if direct_evidence:
                matched_skills.append(skill)
                match_evidence[skill] = direct_evidence
                skill_scores[skill] = 1.0
                continue

            related_evidence = None
            related_score = 0.0

            for term in SKILL_TOPICS.get(skill, []):
                if _contains_phrase(searchable_text, term) or _normalize(term) in tag_set:
                    related_evidence = term
                    related_score = 0.5
                    break

            if not related_evidence and similarities is not None and model is not None:
                similarity = float(similarities[skill_index][course_index])
                if similarity >= EMBEDDING_THRESHOLD:
                    related_evidence = "semantic similarity"
                    related_score = similarity

            if related_evidence:
                related_matches.append(skill)
                match_evidence[skill] = related_evidence
                skill_scores[skill] = round(related_score, 4)
            else:
                skill_scores[skill] = 0.0

        total_score = sum(skill_scores.values())
        score = total_score / len(clean_skills) if clean_skills else 0.0

        results.append({
            "course_id": course_id,
            "title": course.get("title"),
            "units": course.get("units"),
            "score": round(score, 4),
            "matched_skills": matched_skills,
            "related_matches": related_matches,
            "match_evidence": match_evidence,
            "skill_scores": skill_scores,
        })

    results.sort(key=lambda course: course["score"], reverse=True)
    return results
