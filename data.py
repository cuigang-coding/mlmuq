from __future__ import annotations

"""
Data loading, outcome harmonisation and leakage-free preprocessing for MLMUQ.

All decisions implemented here follow the Stage 0 plan (CORE-4):
  * ECS: Current_Job_Level Entry -> L2; Mid with Starting_Salary < 90,000 -> L3,
    Mid with Starting_Salary >= 90,000 -> L4; Senior -> L5 (L1 absent).
  * JP: Not Placed -> L1; Placed mapped by within-sample salary quartiles:
    <= 63,000 -> L2; 64,000-65,000 -> L3; 66,000 -> L4; >= 67,000 -> L5.
  * NG: current status groups; full-time paid employment mapped by current
    monthly income (< 100k -> L3; 100k-199,999 -> L4; >= 200k -> L5); 9
    full-time records with missing income are excluded.
  * NG Course is deterministically mapped to broad disciplines (keyword rules).
  * NG Skills_Prepared is expanded into 6 binary indicators + 1 missing flag.
  * Missing-value imputation and scaling are fitted on the meta-training split
    only and applied to the test split (Decision A, no leakage).
  * JP PII columns (id, name, college_name) are dropped; ECS Student_ID dropped.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch


DATASET_SOURCES = {
    "ecs": {
        "name": "Education-Career-Success",
        "url": "https://www.kaggle.com/datasets/adilshamim8/education-and-career-success",
        "license": "See Kaggle dataset page",
    },
    "jp": {
        "name": "Job-Placement",
        "url": "https://www.kaggle.com/datasets/mahad049/job-placement-dataset",
        "license": "See Kaggle dataset page",
    },
    "ng": {
        "name": "Nigerian-Graduates-2018",
        "url": "https://www.kaggle.com/datasets/stutern/nigerian-gradaute-report-2018",
        "license": "CC BY-SA 4.0 (Stutern, Nigerian Graduate Report 2018)",
    },
}

DOMAIN_NAMES = ["ECS", "JP", "NG"]

# Shared broad discipline taxonomy (index 0 is reserved for the missing token).
DISCIPLINE_CATEGORIES = [
    "__MISSING__",
    "Computer & IT",
    "Engineering & Built Environment",
    "Natural Sciences",
    "Medicine & Health Sciences",
    "Agriculture & Environmental Sciences",
    "Business, Finance & Management",
    "Social Sciences",
    "Arts & Humanities",
    "Law",
    "Education",
    "Other",
]
DISCIPLINE_INDEX = {name: i for i, name in enumerate(DISCIPLINE_CATEGORIES)}

DEGREE_CATEGORIES = [
    "__MISSING__",
    "Bachelor's degree",
    "Higher National Diploma (HND)",
    "Master's degree",
    "Ordinary National Diploma (OND)",
    "MBA degree",
    "PhDs/Doctorate Degree",
]
DEGREE_INDEX = {name: i for i, name in enumerate(DEGREE_CATEGORIES)}

# ---------- unified harmonised feature schema ----------
ACADEMIC_CONT = ["gpa", "hs_gpa", "sat_score", "grad_year"]
ACADEMIC_CAT = ["discipline", "degree_level", "institution"]
SKILLS_CONT = [
    "soft_skills",
    "networking",
    "certifications",
    "skill_critical_thinking",
    "skill_complex_problem_solving",
    "skill_working_with_others",
    "skill_written_communication",
    "skill_spoken_communication",
    "skill_knowledge_studied",
    "skills_missing",
]
EXPERIENCE_CONT = [
    "internships",
    "projects",
    "years_experience",
    "years_experience_missing",
]

MODALITY_ORDER = ["academic", "skills", "experience"]
MODALITY_CONT = {
    "academic": ACADEMIC_CONT,
    "skills": SKILLS_CONT,
    "experience": EXPERIENCE_CONT,
}
MODALITY_CAT = {
    "academic": ACADEMIC_CAT,
    "skills": [],
    "experience": [],
}
# Structural availability per dataset (academic, skills, experience).
PRESENCE_BY_DOMAIN = {
    0: [1.0, 1.0, 1.0],
    1: [1.0, 0.0, 1.0],
    2: [1.0, 1.0, 0.0],
}

NG_SKILL_PATTERNS = {
    "skill_critical_thinking": "Critical thinking skills",
    "skill_complex_problem_solving": "Ability to solve complex problems",
    "skill_working_with_others": "Ability to work with others",
    "skill_written_communication": "Written communication skills",
    "skill_spoken_communication": "Spoken communication skills",
    "skill_knowledge_studied": "Knowledge of the skill(s) you are studying",
}

NG_L1_STATUSES = {
    "Unemployed",
    "Youth Corper (NYSC)",
    "Engaged in full-time further study, training or research",
    "Engaged in part-time further study, training or research",
    "Taking time out to prepare for further studies, GMAT, professional exams",
    "Doing something else (e.g. looking after home or family)",
}
NG_L2_STATUSES = {
    "Self-employed/freelance/entrepreneur",
    "Voluntary or other unpaid work or on an internship",
    "Due to start a job in the next month/developing a professional portfolio/creative practice",
}
NG_FULLTIME = "Working full time (paid employment)"


class DataError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Deterministic discipline mapping
# ---------------------------------------------------------------------------
def _contains_any(text: str, keywords: Iterable[str]) -> bool:
    return any(k in text for k in keywords)


def discipline_for_course(course: object) -> str:
    """Map a course/field/stream string to the shared broad discipline taxonomy."""
    if course is None or (isinstance(course, float) and np.isnan(course)):
        return "Other"
    s = str(course).strip().lower()
    if not s:
        return "Other"

    # 1. Education (matches "Education & Economics", "Science Education", etc.)
    if "education" in s:
        return "Education"
    # 2. Law
    if _contains_any(s, ["law", "jurisprudence", "legal"]):
        return "Law"
    # 3. Medicine & health sciences
    if _contains_any(
        s,
        [
            "medicine",
            "medical",
            "nursing",
            "public health",
            "health",
            "pharmac",
            "pharmaceutic",
            "anatomy",
            "physiology",
            "pathology",
            "ophthalmolog",
            "radiography",
            "dental",
            "nutrition",
            "dietetics",
            "home science",
            "rehabilitation",
            "veterinary",
            "clinical",
            "haematolog",
            "hematolog",
            "immunolog",
        ],
    ):
        return "Medicine & Health Sciences"
    # 4. Agriculture & environmental sciences
    if _contains_any(
        s,
        [
            "agricultur",
            "agronom",
            "crop",
            "soil",
            "animal science",
            "animal health",
            "forest",
            "fisher",
            "environment",
            "geography",
        ],
    ):
        return "Agriculture & Environmental Sciences"
    # 5. Engineering & built environment
    if _contains_any(
        s,
        [
            "engineer",
            "architecture",
            "surveying",
            "survey",
            "urban",
            "regional planning",
            "building",
            "estate management",
            "quantity",
            "transport",
            "metallurgical",
            "production and industrial",
            "geoinformatics",
        ],
    ):
        return "Engineering & Built Environment"
    # 6. Computer & IT
    if _contains_any(
        s,
        ["computer", "information technology", "information system", "software", "cyber"],
    ):
        return "Computer & IT"
    # 7. Social sciences (checked before business for "Public Administration")
    if _contains_any(
        s,
        [
            "politic",
            "sociolog",
            "anthropolog",
            "psycholog",
            "international",
            "social",
            "public administration",
            "demograph",
            "mass communication",
            "library",
            "economics",
        ],
    ):
        return "Social Sciences"
    # 8. Business, finance & management
    if _contains_any(
        s,
        [
            "account",
            "bank",
            "finance",
            "business",
            "marketing",
            "insur",
            "actuar",
            "acturi",
            "hospitality",
            "tourism",
            "industrial relations",
            "personnel",
            "management",
        ],
    ):
        return "Business, Finance & Management"
    # 9. Natural sciences
    if _contains_any(
        s,
        [
            "physics",
            "astronom",
            "mathemat",
            "statistic",
            "chemistry",
            "geolog",
            "geophysic",
            "biology",
            "biochem",
            "microbiolog",
            "zoolog",
            "botany",
            "genetic",
            "science",
            "marine",
        ],
    ):
        return "Natural Sciences"
    # 10. Arts & humanities
    if _contains_any(
        s,
        [
            "english",
            "history",
            "philosoph",
            "linguist",
            "language",
            "french",
            "igbo",
            "theatre",
            "theater",
            "film",
            "arts",
            "religion",
            "religious",
            "music",
            "archeolog",
            "archaeolog",
            "literature",
            "creative",
        ],
    ):
        return "Arts & Humanities"
    return "Other"


# ---------------------------------------------------------------------------
# Outcome harmonisation (five-level shared label; internal codes 0..4 = L1..L5)
# ---------------------------------------------------------------------------
def _derive_ecs_label(df: pd.DataFrame) -> pd.Series:
    level = df["Current_Job_Level"].astype(str).str.strip().str.lower()
    salary = pd.to_numeric(df["Starting_Salary"], errors="coerce")
    y = pd.Series(np.nan, index=df.index, dtype=float)
    y[level == "entry"] = 1.0  # L2
    y[(level == "mid") & (salary < 90000)] = 2.0  # L3
    y[(level == "mid") & (salary >= 90000)] = 3.0  # L4
    y[level == "senior"] = 4.0  # L5
    return y


def _derive_jp_label(df: pd.DataFrame) -> pd.Series:
    status = df["placement_status"].astype(str).str.strip().str.lower()
    salary = pd.to_numeric(df["salary"], errors="coerce")
    y = pd.Series(np.nan, index=df.index, dtype=float)
    not_placed = status.str.contains("not placed")
    placed = status.str.contains("placed") & ~not_placed
    y[not_placed] = 0.0  # L1
    y[placed & (salary <= 63000)] = 1.0  # L2
    y[placed & (salary >= 64000) & (salary <= 65000)] = 2.0  # L3
    y[placed & (salary == 66000)] = 3.0  # L4
    y[placed & (salary >= 67000)] = 4.0  # L5
    return y


def _ng_income_band(raw: object) -> float:
    s = str(raw).strip().replace("‎", "").strip()
    if not s or s.lower() == "nan":
        return np.nan
    if s.lower().startswith("under"):
        return 2.0  # L3
    import re

    m = re.search(r"([\d,]+)", s)
    if m is None:
        return np.nan
    lower = int(m.group(1).replace(",", ""))
    if lower < 100000:
        return 2.0  # L3
    if lower < 200000:
        return 3.0  # L4
    return 4.0  # L5


def _derive_ng_label(df: pd.DataFrame) -> pd.Series:
    status = df["What best describes your current status?"].astype(str).str.strip()
    income = df["What is your current monthly income level?"]
    y = pd.Series(np.nan, index=df.index, dtype=float)
    y[status.isin(NG_L1_STATUSES)] = 0.0
    y[status.isin(NG_L2_STATUSES)] = 1.0
    fulltime = status == NG_FULLTIME
    bands = income.map(_ng_income_band)
    y.loc[fulltime] = bands.loc[fulltime]
    return y


def _add_broad_discipline(column: pd.Series) -> pd.Series:
    return column.map(lambda v: DISCIPLINE_INDEX[discipline_for_course(v)])


def _build_ecs_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    feats = pd.DataFrame(index=df.index)
    for c in ACADEMIC_CONT + SKILLS_CONT + EXPERIENCE_CONT:
        feats[c] = np.nan
    feats["gpa"] = pd.to_numeric(df["University_GPA"], errors="coerce")
    feats["hs_gpa"] = pd.to_numeric(df["High_School_GPA"], errors="coerce")
    feats["sat_score"] = pd.to_numeric(df["SAT_Score"], errors="coerce")
    feats["soft_skills"] = pd.to_numeric(df["Soft_Skills_Score"], errors="coerce")
    feats["networking"] = pd.to_numeric(df["Networking_Score"], errors="coerce")
    feats["certifications"] = pd.to_numeric(df["Certifications"], errors="coerce")
    feats["internships"] = pd.to_numeric(df["Internships_Completed"], errors="coerce")
    feats["projects"] = pd.to_numeric(df["Projects_Completed"], errors="coerce")

    cat = pd.DataFrame(index=df.index)
    cat["discipline"] = df["Field_of_Study"].map(
        lambda v: DISCIPLINE_INDEX[discipline_for_course(v)]
    )
    cat["degree_level"] = 0  # not recorded in ECS -> missing token
    cat["institution"] = "__MISSING__"  # not recorded -> missing token

    fair = pd.DataFrame(index=df.index)
    fair["dataset"] = "ECS"
    fair["gender"] = df["Gender"].astype(str).str.strip()
    fair["age"] = pd.to_numeric(df["Age"], errors="coerce")
    fair["field_raw"] = df["Field_of_Study"].astype(str).str.strip()
    fair["discipline"] = fair["field_raw"].map(discipline_for_course)
    fair["grad_year"] = np.nan
    fair["school"] = ""
    return feats, cat, fair


def _build_jp_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feats = pd.DataFrame(index=df.index)
    for c in ACADEMIC_CONT + SKILLS_CONT + EXPERIENCE_CONT:
        feats[c] = np.nan
    feats["gpa"] = pd.to_numeric(df["gpa"], errors="coerce")
    years = pd.to_numeric(df["years_of_experience"], errors="coerce")
    feats["years_experience"] = years
    feats["years_experience_missing"] = years.isna().astype(float)

    cat = pd.DataFrame(index=df.index)
    cat["discipline"] = df["stream"].map(
        lambda v: DISCIPLINE_INDEX[discipline_for_course(v)]
    )
    cat["degree_level"] = 0  # constant Bachelor's (all rows) -> dropped
    cat["institution"] = "__MISSING__"  # college_name dropped as PII/high-cardinality

    fair = pd.DataFrame(index=df.index)
    fair["dataset"] = "JP"
    fair["gender"] = df["gender"].astype(str).str.strip()
    fair["age"] = pd.to_numeric(df["age"], errors="coerce")
    fair["field_raw"] = df["stream"].astype(str).str.strip()
    fair["discipline"] = fair["field_raw"].map(discipline_for_course)
    fair["grad_year"] = np.nan
    fair["school"] = ""
    return feats, cat, fair


def _build_ng_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feats = pd.DataFrame(index=df.index)
    for c in ACADEMIC_CONT + SKILLS_CONT + EXPERIENCE_CONT:
        feats[c] = np.nan
    feats["grad_year"] = pd.to_numeric(df["Year of graduation"], errors="coerce")

    skills_raw = df["Which of these skills/knowledge did your higher education prepare you for?"]
    skills_str = skills_raw.fillna("").astype(str).str.strip()
    is_missing = skills_str.eq("")
    for target, phrase in NG_SKILL_PATTERNS.items():
        vals = skills_str.str.contains(phrase, regex=False).astype(float)
        vals[is_missing] = np.nan  # missing block -> imputed later + flag
        feats[target] = vals
    feats["skills_missing"] = is_missing.astype(float)

    cat = pd.DataFrame(index=df.index)
    cat["discipline"] = df["Title of course studied"].map(
        lambda v: DISCIPLINE_INDEX[discipline_for_course(v)]
    )
    deg = df["What is your highest level of education?"].astype(str).str.strip()
    cat["degree_level"] = deg.map(lambda v: DEGREE_INDEX.get(v, 0))
    school = df["Polytechnic/University attended"].fillna("").astype(str).str.strip()
    cat["institution"] = school

    fair = pd.DataFrame(index=df.index)
    fair["dataset"] = "NG"
    fair["gender"] = (
        df["What is your gender"].astype(str).str.strip().replace({"": "Prefer not to say"})
    )
    fair["age"] = np.nan  # not collected in NG
    fair["field_raw"] = df["Title of course studied"].fillna("").astype(str).str.strip()
    fair["discipline"] = fair["field_raw"].map(discipline_for_course)
    fair["grad_year"] = pd.to_numeric(df["Year of graduation"], errors="coerce")
    fair["school"] = school
    return feats, cat, fair


# ---------------------------------------------------------------------------
# Dataset containers
# ---------------------------------------------------------------------------
@dataclass
class ModalityData:
    continuous: torch.Tensor
    categorical: torch.Tensor
    cardinalities: list[int]


@dataclass
class MetaDataset:
    modalities: dict[str, ModalityData]
    mask: torch.Tensor  # [N, 3] floats: academic, skills, experience availability
    labels: torch.Tensor  # [N] long (0..4 = L1..L5)
    domains: torch.Tensor  # [N] long (0=ECS, 1=JP, 2=NG)
    train_mask: torch.Tensor  # bool [N]
    test_mask: torch.Tensor  # bool [N]
    fairness: pd.DataFrame  # aligned with rows (index reset 0..N-1)
    label_counts: dict[str, list[int]]  # per-domain counts over all retained rows
    split_counts: dict[str, dict[str, int]]
    seed: int
    institution_vocab: list[str]

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])

    def subset_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "labels": self.labels,
            "domains": self.domains,
            "mask": self.mask,
        }


@dataclass
class TaskEpisode:
    support_idx: torch.Tensor
    query_idx: torch.Tensor
    domain: int


def _fit_split_indices(
    labels_by_domain: dict[int, np.ndarray], seed: int, test_size: float = 0.2
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import train_test_split

    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for dom, y in labels_by_domain.items():
        idx = np.arange(len(y))
        stratify = y if min(np.bincount(y)) >= 2 else None
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, random_state=seed, stratify=stratify
        )
        out[dom] = (np.sort(train_idx), np.sort(test_idx))
    return out


def load_and_preprocess(
    ecs_csv: Path | str,
    jp_csv: Path | str,
    ng_csv: Path | str,
    seed: int = 42,
    test_size: float = 0.2,
    max_institutions: int = 30,
) -> MetaDataset:
    """Load all three raw CSVs and build the harmonised meta-dataset.

    The 80/20 stratified split is drawn per dataset using ``seed``; all
    imputation/standardisation/vocabulary statistics are fitted on the
    meta-training partition only and applied to the test partition.
    """
    ecs_df = pd.read_csv(ecs_csv, encoding="utf-8-sig")
    jp_df = pd.read_csv(jp_csv, encoding="utf-8-sig")
    ng_df = pd.read_csv(ng_csv, encoding="utf-8-sig")

    ecs_y = _derive_ecs_label(ecs_df)
    jp_y = _derive_jp_label(jp_df)
    ng_y = _derive_ng_label(ng_df)

    # Retain rows with a valid mapped label.
    ecs_df = ecs_df.loc[ecs_y.notna()].reset_index(drop=True)
    ecs_y = ecs_y.loc[ecs_y.notna()].reset_index(drop=True)
    jp_df = jp_df.loc[jp_y.notna()].reset_index(drop=True)
    jp_y = jp_y.loc[jp_y.notna()].reset_index(drop=True)
    ng_df = ng_df.loc[ng_y.notna()].reset_index(drop=True)
    ng_y = ng_y.loc[ng_y.notna()].reset_index(drop=True)

    per_domain = {}
    per_domain_fair = {}
    labels_by_domain = {}

    for dom, (df, y, builder) in enumerate(
        [
            (ecs_df, ecs_y, _build_ecs_raw),
            (jp_df, jp_y, _build_jp_raw),
            (ng_df, ng_y, _build_ng_raw),
        ]
    ):
        feats, cat, fair = builder(df)
        feats = feats.reset_index(drop=True)
        cat = cat.reset_index(drop=True)
        fair = fair.reset_index(drop=True)
        y_arr = y.astype(float).to_numpy()
        if pd.isna(y_arr).any():
            raise DataError(f"Unmapped labels remain in domain {dom}.")
        per_domain[dom] = (feats, cat)
        per_domain_fair[dom] = fair
        labels_by_domain[dom] = y_arr.astype(int)

    splits = _fit_split_indices(labels_by_domain, seed=seed, test_size=test_size)

    # ------------------------------------------------------------------
    # Fit preprocessing on training rows only
    # ------------------------------------------------------------------
    cont_cols = ACADEMIC_CONT + SKILLS_CONT + EXPERIENCE_CONT
    fit_stats: dict[int, dict[str, dict[str, float]]] = {}
    for dom, (feats, cat) in per_domain.items():
        train_idx, _ = splits[dom]
        stats: dict[str, dict[str, float]] = {}
        train_feats = feats.iloc[train_idx]
        for col in cont_cols:
            vals = pd.to_numeric(train_feats[col], errors="coerce")
            if vals.notna().sum() == 0:
                continue  # structurally absent in this dataset
            median = float(vals.median())
            filled = vals.fillna(median)
            mean = float(filled.mean())
            std = float(filled.std(ddof=0))
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            stats[col] = {"median": median, "mean": mean, "std": std}
        fit_stats[dom] = stats

    # Institution vocabulary from NG training rows only.
    ng_feats, ng_cat = per_domain[2]
    ng_train_idx, _ = splits[2]
    school_counts = (
        ng_cat.iloc[ng_train_idx]["institution"]
        .astype(str)
        .str.strip()
        .replace("", "__MISSING__")
        .value_counts()
    )
    top_schools = [
        s
        for s in school_counts.index.tolist()
        if s != "__MISSING__" and s != "Others (For foreign trained students)"
    ][:max_institutions]
    institution_vocab = ["__MISSING__", "Other"] + top_schools
    institution_index = {name: i for i, name in enumerate(institution_vocab)}

    # ------------------------------------------------------------------
    # Transform all rows (train + test) with fitted statistics
    # ------------------------------------------------------------------
    all_cont_parts = []
    all_cat_parts = []
    all_labels = []
    all_domains = []
    all_train = []
    all_fair = []

    for dom, (feats, cat) in per_domain.items():
        n = len(feats)
        train_idx, test_idx = splits[dom]

        cont_out = pd.DataFrame(index=feats.index)
        for col in cont_cols:
            if col not in fit_stats[dom]:
                cont_out[col] = 0.0  # structurally absent -> zero
                continue
            st = fit_stats[dom][col]
            vals = pd.to_numeric(feats[col], errors="coerce").fillna(st["median"])
            cont_out[col] = (vals - st["mean"]) / st["std"]

        cat_out = pd.DataFrame(index=cat.index)
        cat_out["discipline"] = pd.to_numeric(cat["discipline"], errors="coerce").fillna(0)
        cat_out["degree_level"] = pd.to_numeric(cat["degree_level"], errors="coerce").fillna(0)
        if dom == 2:
            schools = cat["institution"].astype(str).str.strip().replace("", "__MISSING__")
            cat_out["institution"] = schools.map(
                lambda s: institution_index.get(s, 1)
            )
        else:
            cat_out["institution"] = 0

        all_cont_parts.append(cont_out.to_numpy(dtype=np.float32))
        all_cat_parts.append(cat_out.to_numpy(dtype=np.int64))
        all_labels.append(labels_by_domain[dom])
        all_domains.append(np.full(n, dom, dtype=np.int64))
        train_flag = np.zeros(n, dtype=bool)
        train_flag[train_idx] = True
        all_train.append(train_flag)

        fair = per_domain_fair[dom].copy()
        all_fair.append(fair)

    cont_all = np.concatenate(all_cont_parts, axis=0)
    cat_all = np.concatenate(all_cat_parts, axis=0)
    labels_all = np.concatenate(all_labels, axis=0)
    domains_all = np.concatenate(all_domains, axis=0)
    train_all = np.concatenate(all_train, axis=0)
    fairness = pd.concat(all_fair, ignore_index=True)

    mask_np = np.zeros((len(labels_all), 3), dtype=np.float32)
    for dom in range(3):
        mask_np[domains_all == dom] = PRESENCE_BY_DOMAIN[dom]

    # Slice the flattened continuous matrix back into modality blocks.
    col_offset = 0
    modalities: dict[str, ModalityData] = {}
    cont_slices: dict[str, np.ndarray] = {}
    for m in MODALITY_ORDER:
        cols = MODALITY_CONT[m]
        cont_slices[m] = cont_all[:, col_offset : col_offset + len(cols)]
        col_offset += len(cols)

    # Categorical block: academic holds discipline, degree_level, institution.
    cat_col_offset = 0
    cat_slices: dict[str, np.ndarray] = {}
    for m in MODALITY_ORDER:
        cols = MODALITY_CAT[m]
        cat_slices[m] = cat_all[:, cat_col_offset : cat_col_offset + len(cols)]
        cat_col_offset += len(cols)

    card_map = {
        "academic": [
            len(DISCIPLINE_CATEGORIES),
            len(DEGREE_CATEGORIES),
            len(institution_vocab),
        ],
        "skills": [],
        "experience": [],
    }
    for m in MODALITY_ORDER:
        cont_t = torch.tensor(cont_slices[m], dtype=torch.float32)
        cat_np = cat_slices[m]
        if cat_np.shape[1] == 0:
            cat_t = torch.empty((len(labels_all), 0), dtype=torch.long)
        else:
            cat_t = torch.tensor(cat_np, dtype=torch.long)
        modalities[m] = ModalityData(
            continuous=cont_t,
            categorical=cat_t,
            cardinalities=list(card_map[m]),
        )

    label_counts = {
        DOMAIN_NAMES[dom]: [
            int((labels_by_domain[dom] == c).sum()) for c in range(5)
        ]
        for dom in range(3)
    }
    split_counts = {}
    for dom in range(3):
        tr, te = splits[dom]
        split_counts[DOMAIN_NAMES[dom]] = {"train": int(len(tr)), "test": int(len(te))}

    return MetaDataset(
        modalities=modalities,
        mask=torch.tensor(mask_np, dtype=torch.float32),
        labels=torch.tensor(labels_all, dtype=torch.long),
        domains=torch.tensor(domains_all, dtype=torch.long),
        train_mask=torch.tensor(train_all, dtype=torch.bool),
        test_mask=torch.tensor(~train_all, dtype=torch.bool),
        fairness=fairness,
        label_counts=label_counts,
        split_counts=split_counts,
        seed=seed,
        institution_vocab=institution_vocab,
    )


def subset_features(modalities: dict[str, ModalityData], mask: Tensor, idx: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
    """Select rows ``idx`` from the modality tensors."""
    return {
        m: {
            "continuous": modalities[m].continuous[idx],
            "categorical": modalities[m].categorical[idx],
        }
        for m in MODALITY_ORDER
    }


def batch_from_indices(dataset: MetaDataset, idx: torch.Tensor, device: torch.device | str):
    x = subset_features(dataset.modalities, dataset.mask, idx)
    x = {
        m: {k: v.to(device) for k, v in d.items()}
        for m, d in x.items()
    }
    mask = dataset.mask[idx].to(device)
    y = dataset.labels[idx].to(device)
    return x, mask, y


def tabular_features(dataset: MetaDataset, idx: torch.Tensor | np.ndarray) -> np.ndarray:
    """Flatten the unified multi-modal representation to a 2-D tabular matrix
    (standardised continuous features + one-hot categorical features) for
    tree/NN baselines.  Uses exactly the same train-fitted preprocessing."""
    if isinstance(idx, torch.Tensor):
        idx_np = idx.detach().cpu().numpy()
    else:
        idx_np = np.asarray(idx)
    parts = []
    for m in MODALITY_ORDER:
        cont = dataset.modalities[m].continuous[idx_np].detach().cpu().numpy()
        parts.append(cont)
        cat = dataset.modalities[m].categorical[idx_np].detach().cpu().numpy()
        for j, card in enumerate(dataset.modalities[m].cardinalities):
            onehot = np.zeros((len(idx_np), card), dtype=np.float32)
            col = cat[:, j]
            valid = (col >= 0) & (col < card)
            onehot[np.arange(len(idx_np))[valid], col[valid]] = 1.0
            parts.append(onehot)
    parts.append(dataset.mask[idx_np].detach().cpu().numpy())
    return np.concatenate(parts, axis=1).astype(np.float32)


def tabular_feature_names(dataset: MetaDataset) -> list[str]:
    names: list[str] = []
    for m in MODALITY_ORDER:
        names.extend(MODALITY_CONT[m])
        for j, card in enumerate(dataset.modalities[m].cardinalities):
            cat_name = MODALITY_CAT[m][j]
            names.extend([f"{cat_name}_{k}" for k in range(card)])
    names.extend([f"mask_{m}" for m in MODALITY_ORDER])
    return names


# ---------------------------------------------------------------------------
# Episodic task sampling
# ---------------------------------------------------------------------------
def sample_task_episodes(
    dataset: MetaDataset,
    num_tasks: int,
    support_per_class: int,
    query_per_class: int,
    num_classes: int = 5,
    seed: int | None = None,
    allowed_indices: np.ndarray | torch.Tensor | None = None,
    domain_probs: np.ndarray | None = None,
    query_sampling: str = "balanced",
    query_prior_exponent: float = 1.0,
) -> list[TaskEpisode]:
    """Sample episodic tasks (support/query) from the meta-training partition."""
    rng = np.random.default_rng(seed)
    if allowed_indices is None:
        allowed_mask = dataset.train_mask.detach().cpu().numpy()
    else:
        if isinstance(allowed_indices, torch.Tensor):
            allowed_indices = allowed_indices.detach().cpu().numpy()
        allowed_mask = np.zeros(dataset.num_samples, dtype=bool)
        allowed_mask[np.asarray(allowed_indices)] = True

    labels_np = dataset.labels.detach().cpu().numpy()
    domains_np = dataset.domains.detach().cpu().numpy()

    if domain_probs is None:
        # Uniform over domains that contain training data.
        available_domains = [
            d for d in range(3) if np.any(allowed_mask & (domains_np == d))
        ]
        domain_probs = np.zeros(3)
        for d in available_domains:
            domain_probs[d] = 1.0 / len(available_domains)

    episodes: list[TaskEpisode] = []
    for _ in range(num_tasks):
        attempts = 0
        while attempts < 100:
            attempts += 1
            dom = int(rng.choice(3, p=domain_probs))
            dom_idx = np.where(allowed_mask & (domains_np == dom))[0]
            if len(dom_idx) == 0:
                continue
            support_idx: list[int] = []
            query_idx: list[int] = []
            valid_classes = 0
            if query_sampling in ("natural", "weighted"):
                # Balanced support sets for few-shot adaptation, but query sets
                # follow either the empirical class distribution ("natural") or
                # a tempered prior q(y) proportional to p(y)^alpha ("weighted").
                for c in range(num_classes):
                    cls_idx = dom_idx[labels_np[dom_idx] == c]
                    if len(cls_idx) == 0:
                        continue
                    valid_classes += 1
                    replace = len(cls_idx) < support_per_class
                    sampled = rng.choice(cls_idx, size=support_per_class, replace=replace)
                    support_idx.extend(sampled.tolist())
                if valid_classes < 2:
                    continue
                query_total = query_per_class * valid_classes
                support_set = set(support_idx)
                remaining = np.array([i for i in dom_idx if i not in support_set])
                if len(remaining) == 0:
                    remaining = dom_idx
                replace = len(remaining) < query_total
                if query_sampling == "weighted":
                    counts = np.bincount(
                        labels_np[dom_idx], minlength=num_classes
                    ).astype(np.float64) + 1e-12
                    class_w = counts ** float(query_prior_exponent)
                    row_w = class_w[labels_np[remaining]]
                    row_w = row_w / row_w.sum()
                    query_idx = rng.choice(
                        remaining, size=query_total, replace=replace, p=row_w
                    ).tolist()
                else:
                    query_idx = rng.choice(
                        remaining, size=query_total, replace=replace
                    ).tolist()
            else:
                for c in range(num_classes):
                    cls_idx = dom_idx[labels_np[dom_idx] == c]
                    if len(cls_idx) == 0:
                        continue
                    valid_classes += 1
                    need = support_per_class + query_per_class
                    replace = len(cls_idx) < need
                    sampled = rng.choice(cls_idx, size=need, replace=replace)
                    support_idx.extend(sampled[:support_per_class].tolist())
                    query_idx.extend(sampled[support_per_class:].tolist())
                if valid_classes < 2:
                    continue
            episodes.append(
                TaskEpisode(
                    support_idx=torch.tensor(support_idx, dtype=torch.long),
                    query_idx=torch.tensor(query_idx, dtype=torch.long),
                    domain=dom,
                )
            )
            break
        if len(episodes) < 1:
            raise DataError("Could not sample any valid task episode.")
    if len(episodes) < num_tasks:
        raise DataError(f"Could only sample {len(episodes)} of {num_tasks} tasks.")
    return episodes


def course_to_discipline_table(ng_csv: Path | str) -> pd.DataFrame:
    """Return the complete deterministic NG course -> broad discipline mapping."""
    df = pd.read_csv(ng_csv, encoding="utf-8-sig")
    courses = (
        df["Title of course studied"].fillna("").astype(str).str.strip().value_counts()
    )
    rows = [
        {"course": c, "discipline": discipline_for_course(c), "count": int(n)}
        for c, n in courses.items()
    ]
    return pd.DataFrame(rows).sort_values(["discipline", "count"], ascending=[True, False])



def domain_class_priors(dataset: MetaDataset) -> np.ndarray:
    """Per-row class prior estimated on the meta-training split per dataset.

    Because episodic meta-training samples classes uniformly within each
    dataset, the resulting predictive distribution has an (approximately)
    uniform class prior.  Multiplying posterior class probabilities by the
    empirical meta-training class distribution of the sample's dataset
    restores the natural deployment prior (a standard balanced-training
    prior correction).  Returns an array of shape ``[N, num_classes]``.
    """
    num_classes = 5
    labels = dataset.labels.detach().cpu().numpy()
    domains = dataset.domains.detach().cpu().numpy()
    train_mask = dataset.train_mask.detach().cpu().numpy()
    priors = np.ones((dataset.num_samples, num_classes), dtype=np.float32)
    for d in range(3):
        mask = train_mask & (domains == d)
        counts = np.bincount(labels[mask], minlength=num_classes).astype(np.float32)
        counts = counts / max(1.0, float(counts.sum()))
        priors[domains == d] = counts[None, :]
    return priors
