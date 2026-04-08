import re
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from lexicon import DOMAIN_LEXICON


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "resume_models.pkl"
DATA_PATH = Path(__file__).resolve().parent / "ResumeData.csv"
MIN_KW_LEN = 3
MAX_KW_WORDS = 3

#Generated mostly by chat, but this looks about right.
BASIC_STOPWORDS = {
    "experience", "plus", "base", 
    
    "alabama", "alaska", "arizona", "arkansas",
    "california", "colorado", "connecticut", "delaware", "florida", "georgia",
    "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky",
    "louisiana", "maine", "maryland", "massachusetts", "michigan", "minnesota",
    "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york",
    "north carolina", "north dakota", "ohio", "oklahoma", "oregon",
    "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington",
    "west virginia", "wisconsin", "wyoming",

    "highly", "motivated", "passionate", "hardworking", "dedicated",
    "enthusiastic", "responsible", "sincere", "quick", "learner", "team",
    "player", "detail", "oriented", "results", "driven", "dynamic", "self",
    "starter", "proactive", "excellent", "strong", "good", "solid", "basic",
    "advanced", "extensive", "various", "multiple", "several", "many", "more",
    "most", "some", "well", "successfully", "effectively", "efficiently",
    "ability", "capable", "experienced", "knowledge", "familiar",
    "familiarity", "exposure", "understanding", "involved", "including",
    "includes", "included", "participated", "contributing", "contribution",
    "worked", "working", "work", "help", "helped", "support", "supported",
    "utilize", "utilized", "using", "use", "build", "built", "building",
    "develop", "developed", "developing", "design", "designed", "designing",
    "implement", "implemented", "implementing", "create", "created",
    "creating", "project", "projects", "system", "systems", "application",
    "applications", "software", "solution", "solutions", "technology",
    "technologies", "task", "tasks", "requirement", "requirements",
    "process", "processes", "improvement", "improvements", "environment",
    "environments", "collaborative", "collaboration", "communication",
    "leadership", "problem", "solving", "analytical", "skills", "skill", "real", "time", 
    "platform", "local", "computer", "laptop", "desktop", "server", "cloud",
    "display", "include", "softwareengineerintern", "intern", "engineer", "edu",
    "job", "helpful", "require"

    "Software", "Application", "System", "Platform", "Tool", "Technology",
    "Technical", "Program", "Code", "Coding", "Programming", "Script",
    "Scripting", "Framework", "Library", "Stack", "Solution", "Service",
    "Interface", "Component", "Module", "Functionality", "Feature",
    "Implementation", "Integration", "Deployment", "Installation",
    "Configuration", "Setup", "Environment", "Architecture",
    "Infrastructure", "Database", "Server", "Client", "Backend",
    "Frontend", "Full-stack", "Repository", "Versioning", "Pipeline",
    "Workflow", "Instance", "Container", "Cloud", "Automation",
    "Analytics", "require", "dashboard",

    "Development", "Design", "Testing", "Debugging", "Optimization",
    "Maintenance", "Enhancement", "Migration", "Refactoring",
    "Documentation", "Review", "Analysis", "Research", "Prototyping",
    "Monitoring", "Troubleshooting", "Collaboration", "Agile", "Scrum",
    "Sprint", "SDLC", "CI/CD", "DevOps",

    "Data", "Dataset", "Data-driven", "Data analysis",
    "Data processing", "Data pipeline", "Data modeling",
    "Big data", "Structured data", "Unstructured data",
    "Real-time data", "Metrics", "Reporting", "Visualization",

    "Artificial Intelligence", "Machine Learning", "Deep Learning",
    "Neural Networks", "Model", "Algorithm", "Predictive",
    "Classification", "Regression", "Training", "Inference",
    "Feature engineering", "Accuracy", "Computer Vision", "NLP",

    "Security", "Authentication", "Authorization", "Encryption",
    "Network", "Networking", "Protocol", "Distributed system",
    "Scalable", "High availability", "Fault tolerance", "Performance",
    "Load balancing", "Logging",

    "Cloud computing", "Cloud services", "Virtualization",
    "Deployment pipeline", "Microservices", "Serverless",
    "Infrastructure as Code", "Containerization",

    "Experienced", "Proficient", "Familiar", "Knowledge of",
    "Hands-on", "Exposure to", "Understanding of", "Worked on",
    "Involved in", "Responsible for", "Passionate about",
    "Results-oriented", "Detail-oriented", "Team player",
    "Problem-solving", "Analytical", "Innovative", "Dynamic",
    "Self-motivated",

    "Capstone", "Coursework", "Academic project",
    "Research project", "Final year project", "Simulation",
    "Case study", "Study", "Paper", "Comparative analysis",
    "Survey",

    "Stakeholders", "Business logic", "Requirements",
    "User-centric", "Scalable solution", "Enterprise-grade",
    "Industry-standard", "End-to-end", "Robust",
    "Cutting-edge", "State-of-the-art", "Next-generation",
    "Seamless", "Innovative solution",

    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"
}


def _normalize_text(text: str) -> str:
    text = text or ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "Category" not in df.columns or "Text" not in df.columns:
        raise ValueError("If replacing the dataset, make sure the new ResumeData.csv has Category and Text columns.")
    df = df.dropna(subset=["Category", "Text"]).copy()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Text"] = df["Text"].astype(str).map(_normalize_text)
    df = df[df["Text"].str.len() > 10]
    return df.reset_index(drop=True)


def _train_models(df: pd.DataFrame) -> Dict:
    category_pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=35000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LinearSVC(C=1.0)),
        ]
    )

    x_train, _, y_train, _ = train_test_split(
        df["Text"],
        df["Category"],
        test_size=0.2,
        random_state=42,
        stratify=df["Category"],
    )
    category_pipeline.fit(x_train, y_train)

    relevance_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=40000,
        min_df=2,
        sublinear_tf=True,
    )
    resume_matrix = relevance_vectorizer.fit_transform(df["Text"])

    payload = {
        "category_pipeline": category_pipeline,
        "relevance_vectorizer": relevance_vectorizer,
        "resume_matrix": resume_matrix,
        "categories": df["Category"].tolist(),
        "texts": df["Text"].tolist(),
    }
    return payload


def load_train(force_retrain: bool = False) -> Dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not force_retrain:
        return joblib.load(MODEL_PATH)

    df = _load_dataset()
    payload = _train_models(df)
    joblib.dump(payload, MODEL_PATH, compress=3)
    return payload


def _top_row_terms(
    sparse_row: sparse.spmatrix, feature_names: np.ndarray, top_n: int = 40
) -> List[str]:
    if not sparse.issparse(sparse_row):
        sparse_row = sparse.csr_matrix(np.asarray(sparse_row))
    row = sparse_row.tocoo()
    if row.nnz == 0:
        return []
    ranked_idx = np.argsort(row.data)[::-1][:top_n]
    return [feature_names[row.col[i]] for i in ranked_idx]


def _kw_relev(term: str) -> bool:
    if not term:
        return False
    if any(ch.isdigit() for ch in term):
        return False
    if len(term.split()) > MAX_KW_WORDS:
        return False
    words = term.split()
    if any(len(w) < MIN_KW_LEN for w in words):
        return False
    if all(w in BASIC_STOPWORDS for w in words):
        return False
    if any(w in BASIC_STOPWORDS for w in words) and len(words) == 1:
        return False
    if len(set(words)) == 1 and len(words) > 1:
        return False

    # Keyword check: Prevents irrelevant keywords. See lexicon file for full list.
    if len(words) == 1:
        if words[0] not in DOMAIN_LEXICON:
            return False
    else:
        lex_hits = sum(1 for w in words if w in DOMAIN_LEXICON)
        if lex_hits == 0:
            return False
        if any((w not in DOMAIN_LEXICON and len(w) > 12) for w in words):
            return False
    return True


def _kw_contrib_extract(
    doc_vec: sparse.spmatrix,
    jd_vec: sparse.spmatrix,
    feature_names: np.ndarray,
    top_n: int = 10,
) -> List[str]:
    # tfidf(doc_term) * tfidf(jd_term)
    contrib = doc_vec.multiply(jd_vec)
    if contrib.nnz == 0:
        return []
    row = contrib.tocoo()
    ranked = np.argsort(row.data)[::-1]
    terms: List[str] = []
    seen = set()
    for idx in ranked:
        term = feature_names[row.col[idx]]
        if term in seen:
            continue
        if not _kw_relev(term):
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= top_n:
            break

    # Keep bigram if unigram already appears. Should reduce redundancy.
    selected_bigrams = [t for t in terms if " " in t]
    filtered: List[str] = []
    for term in terms:
        if " " not in term and any(f" {term} " in f" {bg} " for bg in selected_bigrams):
            continue
        filtered.append(term)
    return filtered[:top_n]


def analyze_resume(
    resume_text: str,
    job_description: str,
    models: Dict,
    top_k_matches: int = 3,
    suggestion_terms: int = 10,
) -> Dict:
    resume_text = _normalize_text(resume_text)
    job_description = _normalize_text(job_description)
    if len(resume_text) < 20 or len(job_description) < 20:
        raise ValueError("Resume and job description text must be at least 20 characters.")

    category_pipeline = models["category_pipeline"]
    relevance_vectorizer = models["relevance_vectorizer"]
    resume_matrix = models["resume_matrix"]
    categories = np.array(models["categories"])
    texts = np.array(models["texts"])

    pred_cat = category_pipeline.predict([resume_text])[0]

    resume_vec = relevance_vectorizer.transform([resume_text])
    jd_vec = relevance_vectorizer.transform([job_description])
    relevance_score = float(cosine_similarity(resume_vec, jd_vec)[0][0])
    relev_percent = max(0.0, min(100.0, relevance_score * 100.0))

    category_mask = categories == pred_cat
    category_indices = np.where(category_mask)[0]
    if category_indices.size == 0:
        raise ValueError("No resumes found for predicted category. That's my bad. Sorry...")

    cat_resume_matrix = resume_matrix[category_indices]
    category_jd_sim = cosine_similarity(cat_resume_matrix, jd_vec).ravel()
    top_local_idx = np.argsort(category_jd_sim)[::-1][:top_k_matches]
    top_global_idx = category_indices[top_local_idx]

    top_matches = []
    for i, idx in enumerate(top_global_idx, start=1):
        resume_keywords = _kw_contrib_extract(
            doc_vec=resume_matrix[idx],
            jd_vec=jd_vec,
            feature_names=np.array(relevance_vectorizer.get_feature_names_out()),
            top_n=8,
        )
        top_matches.append(
            {
                "rank": i,
                "category": str(categories[idx]),
                "jd_match_percent": float(max(0.0, min(100.0, category_jd_sim[top_local_idx[i - 1]] * 100.0))),
                "keywords": resume_keywords,
            }
        )

    feature_names = np.array(relevance_vectorizer.get_feature_names_out())

    top_matrix = cat_resume_matrix[top_local_idx]
    agg_top = top_matrix.mean(axis=0)
    agg_user = resume_vec

    top_terms = _kw_contrib_extract(
        doc_vec=sparse.csr_matrix(np.asarray(agg_top)),
        jd_vec=jd_vec,
        feature_names=feature_names,
        top_n=180,
    )
    user_terms = set(_kw_contrib_extract(agg_user, jd_vec, feature_names, top_n=180))

    missing_terms = [term for term in top_terms if term not in user_terms][:suggestion_terms]

    suggestions: List[str] = []
    if missing_terms:
        suggestions.append(
            "Add bullets that incorporate these specific keywords from the JD and relevant resumes: <i>"
            + ", ".join(missing_terms[: min(10, len(missing_terms))])
            + "</i>"
        )
    user_aligned_terms = _kw_contrib_extract(resume_vec, jd_vec, feature_names, top_n=12)
    if user_aligned_terms:
        suggestions.append(
            "Incorporate measurable outcomes into your existing keyword coverage: <i>"
            + ", ".join(user_aligned_terms[: min(8, len(user_aligned_terms))])
            + "</i>"
        )
    overlap_ratio = len(user_terms) / max(1, len(top_terms))
    if overlap_ratio < 0.35:
        suggestions.append(
            "Resume keyword coverage is <strong style='color: gray;'>Low</strong>; ensure your accomplishments and experiences include coverage of relevant keywords."
        )
    elif overlap_ratio < 0.6:
        suggestions.append(
            "Resume keyword coverage is <strong style='color: #026dc4;'>Medium</strong>; your resume could benefit from more keyword coverage in your high-impact projects."
        )
    elif overlap_ratio < 0.9:
        suggestions.append(
            "Resume keyword coverage is <strong style='color: purple;'>Strong</strong>; focus on keeping resume elements concise while retaining keyword coverage."
        )
    if not suggestions or overlap_ratio >= 0.9:
        suggestions.append(
            "Resume keyword coverage is <strong style='color: #C6930A;'>Incredible</strong>. Your resume almost perfectly matches the job description."
        )

    return {
        "pred_cat": pred_cat,
        "relev_percent": round(relev_percent, 2),
        "top_matches": top_matches,
        "suggestions": suggestions,
    }
