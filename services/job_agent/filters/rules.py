from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_DEFAULT_REMOTE_REGIONS: tuple[str, ...] = (
    "worldwide",
    "global",
    "anywhere",
    "emea",
)

_DEFAULT_TARGET_ROLE_KEYWORDS: tuple[str, ...] = (
    "data",
    "ml",
    "machine learning",
    "ai",
    "artificial intelligence",
    "deep learning",
    "nlp",
    "llm",
    "computer vision",
    "analytics",
    "analyst",
    "bi",
    "business intelligence",
    "scientist",
    "research",
    "quant",
    "mlops",
    "telemetry",
    "iot",
    "predictive",
    "bioinformatics",
    "computational",
    "algorithm",
)

_DEFAULT_UNRELATED_DEPT_KEYWORDS: tuple[str, ...] = (
    "sales",
    "account executive",
    "sdr",
    "bdr",
    "recruiter",
    "recruiting",
    "human resources",
    "hr",
    "people ops",
    "marketing",
    "brand",
    "legal",
    "counsel",
    "attorney",
    "finance",
    "accounting",
    "payroll",
    "customer success",
    "facilities",
    "executive assistant",
    "copywriter",
    "social media",
    "graphic designer",
    "ux designer",
    "product designer",
)

_DEFAULT_GRAD_INTERN_REGIONS: tuple[str, ...] = (
    "uk",
    "united kingdom",
    "london",
    "ireland",
    "dublin",
    "germany",
    "berlin",
    "munich",
    "netherlands",
    "amsterdam",
    "france",
    "paris",
    "switzerland",
    "zurich",
    "sweden",
    "stockholm",
    "canada",
    "toronto",
    "vancouver",
    "europe",
    "us",
    "united states",
)

_MODE_TO_REGIONS: dict[str, tuple[str, ...]] = {
    "remote_worldwide": ("worldwide", "global", "anywhere"),
    "remote_emea": ("emea", "europe"),
    "remote_africa": ("africa",),
    "remote_americas": ("americas", "north america", "latam"),
    "remote_apac": ("apac",),
    "remote_us": ("us", "u.s.", "usa", "united states"),
    "remote_uk": ("uk", "united kingdom"),
    "remote_eu": ("eu", "europe", "european union"),
    "remote_canada": ("canada",),
}

_AUTH_CLEARANCE_RE = re.compile(
    r"\b(?:security\s+clearance|ts/sci|u\.?s\.?\s+citizen(?:ship)?)\b",
    re.IGNORECASE,
)

_AUTH_NO_SPONSOR_RE = re.compile(
    r"\b(?:"
    r"no\s+visa\s+sponsorship|"
    r"without\s+(?:visa\s+)?sponsorship|"
    r"(?:unable|cannot|will\s+not|do(?:es)?\s+not)\s+(?:provide\s+)?sponsor|"
    r"not\s+(?:currently\s+)?able\s+to\s+sponsor|"
    r"relocation\s+(?:assistance|package|support)\s+(?:is\s+|will\s+)?not\s+(?:be\s+)?(?:provided|available|offered)|"
    r"no\s+relocation\s+(?:assistance|package|support)"
    r")\b",
    re.IGNORECASE,
)

_REGION_LOCK_PATTERNS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (
        ("us", "u.s.", "usa", "united states", "north america", "americas"),
        re.compile(
            r"\b(?:u\.?s\.?a?\.?\s+only|united\s+states\s+only|u\.?s\.?\s+time\s*zones?\s+only|"
            r"north\s+america\s+only|americas\s+only|"
            r"must\s+be\s+authorized\s+to\s+work\s+in\s+(?:the\s+)?(?:u\.?s\.?|united\s+states)|"
            r"must\s+(?:reside|be\s+(?:located|based))\s+in\s+(?:the\s+)?(?:u\.?s\.?|united\s+states))\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("uk", "united kingdom", "london"),
        re.compile(
            r"\b(?:uk\s+only|united\s+kingdom\s+only|"
            r"must\s+be\s+authorized\s+to\s+work\s+in\s+(?:the\s+)?(?:uk|united\s+kingdom)|"
            r"must\s+(?:reside|be\s+(?:located|based))\s+in\s+(?:the\s+)?(?:uk|united\s+kingdom))\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("eu", "europe", "european union", "germany", "berlin", "munich"),
        re.compile(
            r"\b(?:eu\s+only|germany\s+only|"
            r"must\s+be\s+authorized\s+to\s+work\s+in\s+(?:the\s+)?(?:eu|germany)|"
            r"must\s+(?:reside|be\s+(?:located|based))\s+in\s+(?:the\s+)?(?:eu|germany))\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("canada", "toronto", "vancouver", "north america", "americas"),
        re.compile(
            r"\b(?:canada\s+only|"
            r"must\s+be\s+authorized\s+to\s+work\s+in\s+canada|"
            r"must\s+(?:reside|be\s+(?:located|based))\s+in\s+canada)\b",
            re.IGNORECASE,
        ),
    ),
)

_GENERAL_RIGHT_TO_WORK_RE = re.compile(
    r"\b(?:legally\s+authorized\s+to\s+work\s+in|right\s+to\s+work\s+in)\b",
    re.IGNORECASE,
)

_AUTH_VISA_RE = re.compile(
    r"\b(?:"
    r"visa\s+sponsorship|"
    r"sponsorship\s+(?:is\s+)?available|"
    r"will\s+sponsor|"
    r"relocation\s+(?:assistance|package|support)"
    r")\b",
    re.IGNORECASE,
)

_REMOTE_DESC_KEEP_BASE_RE = re.compile(
    r"(?:\bwork\s+from\s+anywhere\b|\bhire\s+(?:globally|worldwide)\b|\bdeel\b|remote\.com|\bemployer\s+of\s+record\b)",
    re.IGNORECASE,
)

_KNOWN_REMOTE_LOCK_ZONES: dict[str, tuple[str, ...]] = {
    "u.s.a": ("us", "u.s.", "usa", "united states"),
    "u.s.": ("us", "u.s.", "usa", "united states"),
    "usa": ("us", "u.s.", "usa", "united states"),
    "us": ("us", "u.s.", "usa", "united states"),
    "united states": ("us", "u.s.", "usa", "united states"),
    "uk": ("uk", "united kingdom", "london"),
    "united kingdom": ("uk", "united kingdom", "london"),
    "canada": ("canada", "toronto", "vancouver"),
    "germany": ("germany", "berlin", "munich", "europe", "eu"),
    "france": ("france", "paris", "europe", "eu"),
    "europe": ("europe", "eu", "emea"),
    "north america": ("north america", "americas"),
    "americas": ("americas", "north america"),
    "california": ("us", "u.s.", "usa", "united states", "california"),
    "texas": ("us", "u.s.", "usa", "united states", "texas"),
    "new york": ("us", "u.s.", "usa", "united states", "new york"),
    "india": ("india",),
    "mexico": ("mexico", "latam"),
    "brazil": ("brazil", "latam"),
    "poland": ("poland", "europe", "eu"),
    "spain": ("spain", "europe", "eu"),
    "portugal": ("portugal", "europe", "eu"),
    "israel": ("israel",),
    "australia": ("australia", "apac"),
    "latam": ("latam",),
    "apac": ("apac",),
    "singapore": ("singapore", "apac"),
    "philippines": ("philippines", "apac"),
    "kenya": ("kenya", "africa"),
    "south africa": ("south africa", "africa"),
    "ghana": ("ghana", "africa"),
    "nigeria": ("nigeria", "africa"),
}

_CITY_TO_COUNTRY_TAGS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:san\s+francisco|new\s+york|nyc|seattle|austin|boston|chicago|los\s+angeles|california|texas)\b", re.I), ("us", "u.s.", "usa", "united states")),
    (re.compile(r",\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)\b"), ("us", "u.s.", "usa", "united states")),
    (re.compile(r"\b(?:london|manchester)\b", re.I), ("uk", "united kingdom", "london")),
    (re.compile(r"\b(?:berlin|munich|paris|amsterdam|dublin)\b", re.I), ("europe", "eu")),
    (re.compile(r"\b(?:toronto|vancouver)\b", re.I), ("canada",)),
)

_REGION_LOCKED_REMOTE_RE = re.compile(
    r"(?:"
    r"\bremote[-–—\s]*(?:friendly|opportunity)?[-–—:,(/\s]+(?P<zone1>u\.?s\.?a?|united\s+states|uk|united\s+kingdom|canada|germany|france|europe|north\s+america|americas|california|texas|new\s+york|india|mexico|brazil|poland|spain|portugal|israel|australia|latam|apac|singapore|philippines|kenya|south\s+africa|ghana|nigeria)\b|"
    r"\b(?P<zone2>us|u\.s\.|usa|uk|canada|india|mexico|brazil|poland|spain|portugal|australia|nigeria)\s*[-–—]?\s*remote\b|"
    r"\b(?P<zone3>united\s+states|usa|us|uk|canada|india|mexico|brazil|nigeria)\s*\(remote\)|"
    r"\bhybrid\b.*\b(?:uk|united\s+kingdom|us|u\.s\.|usa|united\s+states|london|berlin|paris|new\s+york|san\s+francisco|canada|europe)\b"
    r")",
    re.IGNORECASE,
)

_GENERIC_REMOTE_RE = re.compile(r"\bremote\b", re.IGNORECASE)
_DESC_REMOTE_RE = re.compile(r"\b(?:fully\s+remote|100%\s+remote)\b", re.IGNORECASE)
_GRAD_INTERN_TITLE_RE = re.compile(
    r"\b(?:intern|internship|student\s+researcher|graduate\s+(?:data|ml|ai|scientist|engineer|analyst|trainee))\b",
    re.IGNORECASE,
)

_TOO_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|lead|staff|principal|distinguished|director|vp|vice\s+president|head\s+of|chief|"
    r"ceo|cto|coo|cfo|cio|cdo|cpo|cmo|cro|cso|caio|manager)\b",
    re.IGNORECASE,
)

_YEARS_EXP_RE = re.compile(
    r"\b(?P<yrs>[0-9]{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w/,-]+\s+){0,3}experience\b",
    re.IGNORECASE,
)

_SCAM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "scam:upfront_fee",
        re.compile(
            r"(?:"
            r"\b(?:upfront|equipment|laptop|training|onboarding)\s+(?:fee|deposit|cost|payment)\b|"
            r"\bpay\s+for\s+(?:your\s+)?(?:own\s+)?(?:laptop|equipment)\b|"
            r"\bpurchase\s+(?:your\s+own\s+)?equipment\s+from\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "scam:messaging_interview",
        re.compile(
            r"(?:"
            r"\b(?:interview|apply|contact|reach\s+out|message\s+us)\s+(?:via|on|through|over|at)\s+(?:telegram|whatsapp)\b|"
            r"\b(?:telegram|whatsapp)\s+(?:interview|screening|only)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "scam:free_webmail",
        re.compile(
            r"[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|aol|protonmail|yandex|mail)\.(?:com|co\.uk|net)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "scam:crypto_check_deposit",
        re.compile(
            r"\b(?:check\s+deposit|cashier'?s\s+check|wire\s+funds|crypto(?:currency)?\s+(?:wallet|deposit|payment|fee))\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class TargetingConfig:
    """User-configurable work-authorization, location, seniority, and role-targeting rules."""

    local_locations: tuple[str, ...] = ()
    allowed_remote_regions: tuple[str, ...] = _DEFAULT_REMOTE_REGIONS
    requires_visa_sponsorship: bool = True
    seniority_level: str = "junior_associate"
    exclude_senior_titles: bool = True
    max_required_years: int = 4
    target_role_keywords: tuple[str, ...] = _DEFAULT_TARGET_ROLE_KEYWORDS
    unrelated_dept_keywords: tuple[str, ...] = _DEFAULT_UNRELATED_DEPT_KEYWORDS
    allow_grad_intern_regions: tuple[str, ...] = _DEFAULT_GRAD_INTERN_REGIONS

    @classmethod
    def from_profile(cls, profile: Mapping[str, Any] | None) -> TargetingConfig:
        if not profile:
            return cls()
        auth = profile.get("work_authorization") or {}
        targeting = profile.get("targeting") or {}

        local_locs = tuple(
            str(x).strip().lower()
            for x in (auth.get("local_locations") or [])
            if str(x).strip()
        )
        regions: list[str] = []
        for r in auth.get("allowed_remote_regions") or []:
            val = str(r).strip().lower()
            if val and val not in regions:
                regions.append(val)
        for mode in auth.get("allowed_modes") or []:
            for mapped in _MODE_TO_REGIONS.get(str(mode).strip().lower(), ()):
                if mapped not in regions:
                    regions.append(mapped)
        if not regions:
            regions = list(_DEFAULT_REMOTE_REGIONS)

        sen_level = str(targeting.get("seniority_level") or "junior_associate").strip().lower()
        exclude_senior = bool(
            targeting.get("exclude_senior_titles", sen_level in {"junior", "junior_associate", "entry", "intern"})
        )
        max_years = int(targeting.get("max_required_years", 4 if exclude_senior else 99))

        target_kw = (
            tuple(
                str(x).strip().lower()
                for x in (targeting.get("target_role_keywords") or _DEFAULT_TARGET_ROLE_KEYWORDS)
                if str(x).strip()
            )
            if targeting.get("target_role_keywords") or not profile.get("positioning_tiers")
            else extract_target_role_terms(profile)
        )
        if targeting.get("target_role_keywords") and profile.get("positioning_tiers"):
            target_kw = tuple(dict.fromkeys([*target_kw, *extract_target_role_terms({"positioning_tiers": profile.get("positioning_tiers")})]))
        unrelated_kw = tuple(
            str(x).strip().lower()
            for x in (targeting.get("unrelated_dept_keywords") or _DEFAULT_UNRELATED_DEPT_KEYWORDS)
            if str(x).strip()
        )
        grad_regions = tuple(
            str(x).strip().lower()
            for x in (targeting.get("allow_grad_intern_regions") or _DEFAULT_GRAD_INTERN_REGIONS)
            if str(x).strip()
        )

        return cls(
            local_locations=local_locs,
            allowed_remote_regions=tuple(regions),
            requires_visa_sponsorship=bool(auth.get("requires_visa_sponsorship", True)),
            seniority_level=sen_level,
            exclude_senior_titles=exclude_senior,
            max_required_years=max_years,
            target_role_keywords=target_kw,
            unrelated_dept_keywords=unrelated_kw,
            allow_grad_intern_regions=grad_regions,
        )


def _compile_terms_regex(terms: Sequence[str]) -> re.Pattern[str] | None:
    cleaned = [t.strip() for t in terms if t and t.strip()]
    if not cleaned:
        return None
    escaped = [re.escape(t).replace(r"\ ", r"\s+") for t in cleaned]
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


def is_local_location(
    location: str,
    title: str = "",
    local_locations: Sequence[str] = (),
) -> bool:
    """Return True when job location or title matches any configured local market keyword."""
    pat = _compile_terms_regex(local_locations)
    if pat is None:
        return False
    return bool(pat.search(location or "") or pat.search(title or ""))


def _is_zone_allowed(zone_aliases: Sequence[str], allowed: set[str]) -> bool:
    return any(alias.lower() in allowed for alias in zone_aliases)


def _has_region_locked_remote(title_loc: str, allowed: set[str]) -> bool:
    for m in _REGION_LOCKED_REMOTE_RE.finditer(title_loc):
        zone = (m.group("zone1") or m.group("zone2") or m.group("zone3") or "").strip().lower()
        aliases = _KNOWN_REMOTE_LOCK_ZONES.get(zone, (zone,)) if zone else ()
        if not zone or not _is_zone_allowed(aliases, allowed):
            return True
    if _GENERIC_REMOTE_RE.search(title_loc):
        for pat, aliases in _CITY_TO_COUNTRY_TAGS:
            if pat.search(title_loc) and not _is_zone_allowed(aliases, allowed):
                return True
    return False


@dataclass(frozen=True)
class RuleResult:
    auth_tag: str
    rule_flags: list[str]
    eligible: bool


_GENERIC_SINGLE_ROLE_WORDS = frozenset(
    {
        "scientist", "analyst", "engineer", "research", "researcher",
        "science", "specialist", "associate", "intern", "internship",
        "fellow", "fellowship", "graduate", "trainee", "data",
    }
)
_SENIORITY_PREFIX_RE = re.compile(
    r"^(?:junior|associate|entry[-\s]?level|entry|senior|sr\.?|lead|staff|principal|graduate|trainee)\s+",
    re.IGNORECASE,
)

# First two entries cover clinical lab and clinical care professions (used to gate wet-lab JD checks).
_SPECIALIST_PROFESSION_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:"
        r"med(?:ical)?\s+lab(?:oratory)?(?:\s+(?:scientist|science|tech(?:nician|nologist)?|intern))?|"
        r"clinical\s+lab(?:oratory)?(?:\s+(?:scientist|science|tech(?:nician|nologist)?|intern))?|"
        r"clinical\s+scientist|\bmls\b|\bmlscn\b|"
        r"lab(?:oratory)?\s+(?:scientist|technician|technologist)|"
        r"phlebotomist|microbiologist|pathologist|hematologist|histotechnologist|cytotechnologist|wet\s*lab"
        r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:"
        r"pharmacist|pharmacy\s+tech(?:nician)?|registered\s+nurse|staff\s+nurse|nursing\s+officer|"
        r"medical\s+officer|physician|surgeon|dentist|optometrist|physiotherapist|radiographer|"
        r"radiologist|sonographer|veterinarian|medical\s+science\s+liaison|"
        r"clinical\s+research\s+(?:coordinator|nurse)"
        r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tax|billing|payroll|claims|kyc|aml|compliance|credit\s+control|loan|procurement|"
        r"purchasing|hris|workday|help\s*desk|service\s+desk|soc|cyber\s*security|infosec|"
        r"quality\s+control|qc|food\s+safety)\s+analyst\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:food|soil|environmental|agricultural|polymer|materials|formulation)\s+scientist\b",
        re.IGNORECASE,
    ),
)


def extract_target_role_terms(profile: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Extract target role keywords and positioning tier titles from profile, falling back to defaults."""
    if not profile:
        return _DEFAULT_TARGET_ROLE_KEYWORDS
    raw: list[str] = []
    targeting = profile.get("targeting") or {}
    raw.extend(str(x) for x in (targeting.get("target_role_keywords") or []))
    for tier in profile.get("positioning_tiers") or []:
        if isinstance(tier, Mapping):
            raw.extend(str(x) for x in (tier.get("target_roles") or []))

    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for chunk in re.split(r"[/,()]+", item):
            term = " ".join(chunk.split()).strip()
            for variant in (term, _SENIORITY_PREFIX_RE.sub("", term).strip()):
                low = variant.lower()
                if len(low) >= 2 and low not in seen:
                    seen.add(low)
                    out.append(low)
    return tuple(out) if out else _DEFAULT_TARGET_ROLE_KEYWORDS


def compile_specific_target_regex(target_terms: Sequence[str]) -> re.Pattern[str] | None:
    """Build a word-boundary regex from user target terms excluding ultra-generic single words."""
    specific = [t for t in target_terms if t.strip().lower() not in _GENERIC_SINGLE_ROLE_WORDS]
    return _compile_terms_regex(specific)


def user_targets_clinical_profession(target_terms: Sequence[str]) -> bool:
    """Return True when the user's own target roles include clinical lab or clinical care professions."""
    blob = " | ".join(target_terms)
    return any(pat.search(blob) for pat in _SPECIALIST_PROFESSION_RES[:2])


def is_off_target_role_title(
    title: str,
    target_terms: Sequence[str] | None = None,
) -> bool:
    """Return True when title belongs to a specialist profession absent from the user's target search."""
    t = title or ""
    terms = tuple(target_terms) if target_terms is not None else _DEFAULT_TARGET_ROLE_KEYWORDS
    specific_re = compile_specific_target_regex(terms)
    if specific_re is not None and specific_re.search(t):
        return False
    target_blob = " | ".join(terms)
    return any(pat.search(t) and not pat.search(target_blob) for pat in _SPECIALIST_PROFESSION_RES)


def _clean_text(text: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", text).split())


def apply_rules(
    title: str,
    location: str = "",
    description: str = "",
    is_remote: bool = False,
    *,
    config: TargetingConfig | None = None,
) -> RuleResult:
    """Classify work authorization, seniority/role fit, and obvious scam flags."""
    cfg = config or TargetingConfig()
    clean_desc = _clean_text(description)
    title_loc = f"{title} {location}".strip()
    full_text = f"{title_loc} {clean_desc}".strip()
    flags: list[str] = []

    is_local = is_local_location(location, title, cfg.local_locations)
    allowed_regions = set(cfg.allowed_remote_regions) | set(cfg.local_locations)

    auth_excluded = False
    if _AUTH_CLEARANCE_RE.search(full_text):
        auth_excluded = True
    else:
        for aliases, pat in _REGION_LOCK_PATTERNS:
            if pat.search(full_text) and not _is_zone_allowed(aliases, allowed_regions):
                auth_excluded = True
                break
        if not auth_excluded and not is_local:
            if _GENERAL_RIGHT_TO_WORK_RE.search(full_text):
                auth_excluded = True
            elif cfg.requires_visa_sponsorship and _AUTH_NO_SPONSOR_RE.search(full_text):
                auth_excluded = True

    remote_keep_re = _compile_terms_regex(cfg.allowed_remote_regions)
    grad_region_re = _compile_terms_regex(cfg.allow_grad_intern_regions)

    if auth_excluded:
        auth_tag = "discard"
        flags.append("auth:excluded")
    elif is_local:
        auth_tag = "keep_remote"
    elif _has_region_locked_remote(title_loc, allowed_regions):
        auth_tag = "discard"
        flags.append("auth:region_locked_remote")
    elif _AUTH_VISA_RE.search(full_text):
        auth_tag = "keep_visa"
    elif (remote_keep_re is not None and remote_keep_re.search(title_loc)) or _REMOTE_DESC_KEEP_BASE_RE.search(
        clean_desc
    ) or (
        remote_keep_re is not None
        and _GENERIC_REMOTE_RE.search(clean_desc)
        and remote_keep_re.search(clean_desc)
    ):
        auth_tag = "keep_remote"
    elif is_remote or _GENERIC_REMOTE_RE.search(title_loc) or _DESC_REMOTE_RE.search(clean_desc):
        auth_tag = "review_unclear"
    elif _GRAD_INTERN_TITLE_RE.search(title) and grad_region_re is not None and grad_region_re.search(location):
        auth_tag = "review_unclear"
    elif location.strip():
        auth_tag = "discard"
        flags.append("auth:onsite_outside_local")
    else:
        auth_tag = "review_unclear"

    if cfg.exclude_senior_titles:
        too_senior_yrs = any(
            int(m.group("yrs")) > cfg.max_required_years for m in _YEARS_EXP_RE.finditer(clean_desc)
        )
        if _TOO_SENIOR_TITLE_RE.search(title) or too_senior_yrs:
            flags.append("seniority:too_senior")

    unrelated_re = _compile_terms_regex(cfg.unrelated_dept_keywords)
    if (unrelated_re is not None and unrelated_re.search(title)) or is_off_target_role_title(
        title, cfg.target_role_keywords
    ):
        flags.append("role:unrelated_dept")

    target_re = _compile_terms_regex(cfg.target_role_keywords)
    if target_re is not None and not target_re.search(title):
        flags.append("role:off_target")

    for flag_name, pattern in _SCAM_PATTERNS:
        if pattern.search(full_text):
            flags.append(flag_name)

    eligible = (auth_tag != "discard") and not any(
        f.startswith(("scam:", "seniority:", "role:")) for f in flags
    )
    return RuleResult(auth_tag=auth_tag, rule_flags=flags, eligible=eligible)
