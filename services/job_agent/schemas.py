from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class NormalizedJob(BaseModel):
    """Unified job schema across all ATS and remote board connectors."""

    source: str
    external_id: str
    url: str
    company: str
    title: str
    location: str = ""
    is_remote: bool = False
    description: str = ""
    raw_salary_text: str | None = None
    published_at: str | None = None


TrustCategory = Literal["legit", "ghost", "scam"]
AuthTag = Literal["keep_remote", "keep_visa", "review_unclear", "discard"]
FitDecision = Literal["apply_path_a", "path_b_your_call", "stretch", "skip"]


class TrustAssessment(BaseModel):
    """Strict LLM schema for job legitimacy, ghost-job, and scam detection."""

    model_config = ConfigDict(extra="forbid")

    trust_score: int = Field(..., ge=0, le=100)
    category: TrustCategory
    red_flags: list[str]
    reasoning: str = Field(..., min_length=1)


class FitAssessment(BaseModel):
    """Strict LLM schema for role fit, work authorization, and Path A/B routing."""

    model_config = ConfigDict(extra="forbid")

    fit_score: int = Field(..., ge=0, le=100)
    auth_tag: AuthTag
    path_b_signals: list[str]
    decision: FitDecision
    missing_skills: list[str]
    rationale: str = Field(..., min_length=1)


class GroundedBullet(BaseModel):
    """Single tailored resume/application bullet tied to explicit profile claim IDs."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    source_claim_ids: list[str] = Field(..., min_length=1)


class GroundedDraft(BaseModel):
    """Strict LLM schema for hallucination-checked tailored application bullets."""

    model_config = ConfigDict(extra="forbid")

    bullets: list[GroundedBullet] = Field(..., min_length=1)


SupportedCurrency = Literal["USD", "EUR", "GBP", "CAD", "NGN", "AUD", "INR", "CHF"]
SalaryPeriod = Literal["annual", "monthly", "hourly"]


class FitExtraction(FitAssessment):
    """Stage 5 fit schema extending FitAssessment with optional disclosed JD salary & junior/intern signal."""

    disclosed_salary_min: float | None = None
    disclosed_salary_max: float | None = None
    disclosed_salary_currency: SupportedCurrency | None = None
    disclosed_salary_period: SalaryPeriod | None = None
    is_junior_or_intern: bool = False


class TailoredApplication(BaseModel):
    """Strict LLM schema for tailored CV bullets, hiring-manager outreach, and LinkedIn search query."""

    model_config = ConfigDict(extra="forbid")

    bullets: list[GroundedBullet] = Field(..., min_length=1)
    outreach_message: str = Field(..., min_length=1)
    outreach_claim_ids: list[str] = Field(default_factory=list)
    linkedin_search_query: str = Field(..., min_length=1)
    tailored_summary: str = ""


class TailoredSummaryDraft(BaseModel):
    """Strict LLM schema for on-demand tailored CV Professional Summary."""

    model_config = ConfigDict(extra="forbid")

    tailored_summary: str = Field(..., min_length=1)
    source_claim_ids: list[str] = Field(default_factory=list)


class CoverLetterDraft(BaseModel):
    """Grounded tailored cover letter tied to verified candidate claims and the job description."""

    model_config = ConfigDict(extra="forbid")

    greeting: str = Field(default="Dear Hiring Team,", min_length=1)
    paragraphs: list[str] = Field(..., min_length=2, max_length=4)
    closing: str = Field(default="Sincerely,", min_length=1)
    source_claim_ids: list[str] = Field(..., min_length=1)


class ProfileClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ProfileExperience(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., min_length=1)
    company: str = Field(..., min_length=1)
    period: str = ""
    scope: str = ""
    highlights: list[str] = Field(default_factory=list)


class ProfileProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    summary: str = ""
    stack: str = ""
    highlights: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)


class ProfileLeadership(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., min_length=1)
    organization: str = ""
    period: str = ""
    highlights: list[str] = Field(default_factory=list)


class ProfileEducation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    degree: str = Field(..., min_length=1)
    institution: str = ""
    status: str = ""
    details: str = ""


class ProfileTierSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: int = Field(..., ge=1, le=5)
    name: str = Field(..., min_length=1)
    target_roles: list[str] = Field(..., min_length=1)
    anchor_query: str = Field(..., min_length=1)


class ProfileUpdateDraft(BaseModel):
    """Structured LLM profile comparison & update from resume, GitHub, and portfolio."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    candidate_summary: str = Field(..., min_length=1)
    skills: list[str] = Field(..., min_length=1)
    skill_groups: dict[str, list[str]] = Field(default_factory=dict)
    experience: list[ProfileExperience] = Field(default_factory=list)
    projects: list[ProfileProject] = Field(default_factory=list)
    leadership: list[ProfileLeadership] = Field(default_factory=list)
    education: list[ProfileEducation] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    claims: list[ProfileClaim] = Field(..., min_length=1)
    suggested_tiers: list[ProfileTierSuggestion] = Field(default_factory=list)
    diff_notes: list[str] = Field(default_factory=list)


class WeeklyGrowthSprint(BaseModel):
    """Structured weekly learning sprint generated by the Sunday Growth agent."""

    model_config = ConfigDict(extra="forbid")

    focus_skills: list[str] = Field(..., min_length=1, max_length=2)
    micro_project_title: str = Field(..., min_length=1)
    micro_project_steps: list[str] = Field(..., min_length=1, max_length=5)
    estimated_hours: int = Field(..., ge=1, le=20)
    rationale: str = Field(..., min_length=1)


class GrowthDefenseQuestions(BaseModel):
    """Targeted code-defense or delayed retention questions grounded in candidate code."""

    model_config = ConfigDict(extra="forbid")

    questions: list[str] = Field(..., min_length=1, max_length=3)


class GrowthDefenseGrade(BaseModel):
    """Structured rubric grade for Gate 2 code defense or Gate 3 delayed retention."""

    model_config = ConfigDict(extra="forbid")

    score: int = Field(..., ge=0, le=100)
    passed: bool
    feedback: str = Field(..., min_length=1)
    missing_concepts: list[str] = Field(default_factory=list)
