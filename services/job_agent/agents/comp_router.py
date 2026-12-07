from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import httpx

from services.job_agent.filters.rules import is_local_location
from services.job_agent.schemas import FitExtraction, TrustAssessment

logger = logging.getLogger(__name__)

FX_API_URL = "https://open.er-api.com/v6/latest/USD"
SUPPORTED_CURRENCIES = ("USD", "EUR", "GBP", "CAD", "NGN", "AUD", "INR", "CHF")
FALLBACK_FX_RATES_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "CAD": 1.38,
    "NGN": 1550.0,
    "AUD": 1.54,
    "INR": 84.5,
    "CHF": 0.88,
}

ROUTE_AUTO_DISCARD = "auto_discard"
ROUTE_PATH_A = "Apply (Path A)"
ROUTE_UNDISCLOSED = "Apply (Comp Undisclosed — Check)"
ROUTE_PATH_B = "Path B — Your Call"
ROUTE_PATH_C = "Path C — Research & Fellowships"
ROUTE_STRETCH = "Stretch"
ROUTE_SKIP = "Skip"

_INTERN_TITLE_RE = re.compile(
    r"\b(?:intern|internship|apprentice|apprenticeship|graduate\s+trainee)\b",
    re.IGNORECASE,
)
_PATH_C_TITLE_RE = re.compile(
    r"\b(?:fellow|fellowship|residency|ai\s+resident|research\s+resident|"
    r"scholars?\s+program|research\s+scholar|student\s+researcher|ai\s+for\s+science|"
    r"alignment\s+research)\b",
    re.IGNORECASE,
)


def is_path_c_job(job: Mapping[str, Any]) -> bool:
    """Return True when a role is a curated or ATS research fellowship/residency."""
    return str(job.get("source") or "") == "path_c_fellowship" or bool(
        _PATH_C_TITLE_RE.search(str(job.get("title") or ""))
    )


_SALARY_RE = re.compile(
    r"(?P<prefix>CA\$|C\$|AU\$|A\$|US\$|CHF|NGN|USD|EUR|GBP|CAD|AUD|INR|[$€£₦₹]|(?<![A-Za-z])(?-i:N)(?=\s*\d))?\s*"
    r"(?P<min>\d[\d,]*(?:\.\d+)?)\s*(?P<min_k>[kKmM])?"
    r"(?:\s*(?:-|–|—|to)\s*"
    r"(?:CA\$|C\$|AU\$|A\$|US\$|CHF|NGN|USD|EUR|GBP|CAD|AUD|INR|[$€£₦₹]|(?<![A-Za-z])(?-i:N)(?=\s*\d))?\s*"
    r"(?P<max>\d[\d,]*(?:\.\d+)?)\s*(?P<max_k>[kKmM])?)?"
    r"(?:\s*(?P<suffix>CHF|NGN|USD|EUR|GBP|CAD|AUD|INR))?",
    re.IGNORECASE,
)
_HOURLY_RE = re.compile(r"(?:/\s*h(?:ou)?r\b|\bper\s+hour\b|\bhourly\b)", re.IGNORECASE)
_MONTHLY_RE = re.compile(r"(?:/\s*mo(?:nth)?\b|\bper\s+month\b|\bmonthly\b)", re.IGNORECASE)

_SYMBOL_TO_CURRENCY = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "C$": "CAD",
    "CA$": "CAD",
    "CAD": "CAD",
    "A$": "AUD",
    "AU$": "AUD",
    "AUD": "AUD",
    "₦": "NGN",
    "N": "NGN",
    "NGN": "NGN",
    "₹": "INR",
    "INR": "INR",
    "CHF": "CHF",
}


@dataclass(frozen=True)
class CompBaseline:
    """Private compensation baseline kept strictly inside Python memory."""

    base_annual: float
    bonus_annual: float = 0.0
    benefits_annual: float = 0.0
    path_a_min_uplift_pct: float = 20.0
    currency: str = "USD"

    @property
    def total_annual(self) -> float:
        return self.base_annual + self.bonus_annual + self.benefits_annual

    @property
    def path_a_threshold(self) -> float:
        return self.total_annual * (1.0 + self.path_a_min_uplift_pct / 100.0)


@dataclass(frozen=True)
class DisclosedComp:
    annual_amount: float
    currency: str
    display_text: str


@dataclass(frozen=True)
class RoutingResult:
    """Safe routing decision containing zero private baseline figures."""

    route: str
    caution_trust: bool
    safe_comp_label: str
    path_b_signals: list[str]
    disclosed_salary_text: str | None = None
    auth_tag: str | None = None


def _parse_float_env(env: Mapping[str, str], key: str, default: float | None = None) -> float:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        if default is not None:
            return default
        raise ValueError(f"Missing required compensation baseline env var: {key}")
    try:
        return float(str(raw).replace(",", "").strip())
    except ValueError as exc:
        # Never echo secret values in exception messages.
        raise ValueError(f"Invalid numeric value for env var: {key}") from exc


def load_comp_baseline(
    env: Mapping[str, str] | None = None,
    *,
    optional: bool = False,
) -> CompBaseline | None:
    """Load private comp baseline from env vars without exposing values; returns None if optional and unset."""
    src = env if env is not None else os.environ
    raw_base = src.get("CURRENT_BASE_ANNUAL")
    if optional and (raw_base is None or not str(raw_base).strip()):
        return None
    currency = (
        src.get("CURRENT_COMP_CURRENCY") or src.get("BASELINE_CURRENCY") or "USD"
    ).strip().upper()
    if currency not in FALLBACK_FX_RATES_USD:
        currency = "USD"
    return CompBaseline(
        base_annual=_parse_float_env(src, "CURRENT_BASE_ANNUAL"),
        bonus_annual=_parse_float_env(src, "CURRENT_BONUS_ANNUAL", 0.0),
        benefits_annual=_parse_float_env(src, "CURRENT_BENEFITS_ANNUAL", 0.0),
        path_a_min_uplift_pct=_parse_float_env(src, "PATH_A_MIN_UPLIFT_PCT", 20.0),
        currency=currency,
    )


async def fetch_fx_rates(client: httpx.AsyncClient | None = None) -> dict[str, float]:
    """Fetch USD-based FX rates once per batch, falling back cleanly if offline."""
    rates = dict(FALLBACK_FX_RATES_USD)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=5.0)
    try:
        resp = await http.get(FX_API_URL)
        resp.raise_for_status()
        payload = resp.json()
        raw_rates = payload.get("rates") or {}
        for cur in SUPPORTED_CURRENCIES:
            val = raw_rates.get(cur)
            if isinstance(val, (int, float)) and val > 0:
                rates[cur] = float(val)
    except Exception as exc:
        logger.warning("FX lookup failed (%s); using static fallback FX rates.", exc)
    finally:
        if owns_client:
            await http.aclose()
    return rates


def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
    fx_rates: Mapping[str, float],
) -> float | None:
    """Convert amount between supported currencies via USD pivot."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    src_rate = fx_rates.get(src)
    dst_rate = fx_rates.get(dst)
    if not src_rate or not dst_rate:
        return None
    usd_amount = amount / src_rate
    return usd_amount * dst_rate


def _scale_amount(num_str: str, suffix: str | None) -> float:
    val = float(num_str.replace(",", ""))
    if suffix:
        s = suffix.lower()
        if s == "k":
            val *= 1_000.0
        elif s == "m":
            val *= 1_000_000.0
    return val


def _annualize(amount: float, period_text: str) -> float:
    if _HOURLY_RE.search(period_text):
        return amount * 2080.0
    if _MONTHLY_RE.search(period_text):
        return amount * 12.0
    return amount


def parse_salary_text(raw_text: str | None) -> DisclosedComp | None:
    """Parse raw JD salary strings across supported currencies, ranges, k/M, hourly/monthly/annual."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    for m in _SALARY_RE.finditer(text):
        prefix = (m.group("prefix") or "").upper()
        suffix = (m.group("suffix") or "").upper()
        currency = _SYMBOL_TO_CURRENCY.get(prefix) or _SYMBOL_TO_CURRENCY.get(suffix)
        if not currency:
            continue

        min_val = _scale_amount(m.group("min"), m.group("min_k") or m.group("max_k"))
        max_raw = m.group("max")
        if max_raw:
            max_val = _scale_amount(max_raw, m.group("max_k") or m.group("min_k"))
            mid_val = (min_val + max_val) / 2.0
        else:
            mid_val = min_val

        # Skip tiny non-salary numbers (e.g., "$5 bonus" or "2026") when not hourly.
        if mid_val <= 0 or (mid_val < 15 and not _HOURLY_RE.search(text)):
            continue
        annual = _annualize(mid_val, text)
        return DisclosedComp(annual_amount=annual, currency=currency, display_text=text)
    return None


def resolve_disclosed_comp(
    raw_salary_text: str | None,
    fit: FitExtraction | None,
) -> DisclosedComp | None:
    """Resolve disclosed JD salary from raw ATS salary field first, then FitExtraction."""
    parsed = parse_salary_text(raw_salary_text)
    if parsed is not None:
        return parsed
    if fit is None or fit.disclosed_salary_currency is None:
        return None

    low = fit.disclosed_salary_min
    high = fit.disclosed_salary_max
    if low is None and high is None:
        return None
    if low is not None and high is not None:
        base_amt = (low + high) / 2.0
        span = f"{int(low):,}-{int(high):,}" if low != high else f"{int(low):,}"
    else:
        base_amt = float(low if low is not None else high)
        span = f"{int(base_amt):,}"

    period = fit.disclosed_salary_period or "annual"
    if period == "hourly":
        annual = base_amt * 2080.0
        period_tag = "/hr"
    elif period == "monthly":
        annual = base_amt * 12.0
        period_tag = "/mo"
    else:
        annual = base_amt
        period_tag = "/yr"

    return DisclosedComp(
        annual_amount=annual,
        currency=fit.disclosed_salary_currency,
        display_text=f"{fit.disclosed_salary_currency} {span}{period_tag}",
    )


def _merge_upside_signals(fit: FitExtraction) -> list[str]:
    signals = [s.strip() for s in fit.path_b_signals if s and s.strip()]
    lowered = {s.lower() for s in signals}
    if fit.auth_tag == "keep_visa" and not any("visa" in s or "relocat" in s for s in lowered):
        signals.append("visa_sponsorship")
    return signals


def route_job(
    job: dict[str, Any],
    trust: TrustAssessment,
    fit: FitExtraction | None,
    baseline: CompBaseline | None,
    fx_rates: Mapping[str, float],
    *,
    local_locations: Sequence[str] = (),
) -> RoutingResult:
    """Apply Stage 5 deterministic routing rules without exposing baseline numbers."""
    if trust.trust_score < 40:
        return RoutingResult(
            route=ROUTE_AUTO_DISCARD,
            caution_trust=False,
            safe_comp_label="Auto-discarded (low trust)",
            path_b_signals=[],
            disclosed_salary_text=job.get("raw_salary_text"),
        )

    caution_trust = 40 <= trust.trust_score <= 70
    if fit is None:
        return RoutingResult(
            route=ROUTE_SKIP,
            caution_trust=caution_trust,
            safe_comp_label="Fit evaluation unavailable",
            path_b_signals=[],
            disclosed_salary_text=job.get("raw_salary_text"),
        )

    upside_signals = _merge_upside_signals(fit)
    disclosed = resolve_disclosed_comp(job.get("raw_salary_text"), fit)
    disclosed_text = disclosed.display_text if disclosed else None

    is_local = is_local_location(
        str(job.get("location") or ""),
        str(job.get("title") or ""),
        local_locations,
    ) and "auth:excluded" not in (job.get("rule_flags") or [])
    effective_auth = (
        "keep_remote"
        if is_local and fit.auth_tag in ("discard", "review_unclear")
        else fit.auth_tag
    )

    if effective_auth == "discard":
        return RoutingResult(
            route=ROUTE_SKIP,
            caution_trust=caution_trust,
            safe_comp_label="Geo-ineligible",
            path_b_signals=upside_signals,
            disclosed_salary_text=disclosed_text,
            auth_tag=effective_auth,
        )

    unclear_remote_rescue = False
    if effective_auth == "review_unclear":
        explicitly_remote = bool(job.get("is_remote")) or (
            "remote" in str(job.get("location") or "").lower()
        )
        if not (explicitly_remote and fit.fit_score >= 75):
            return RoutingResult(
                route=ROUTE_SKIP,
                caution_trust=caution_trust,
                safe_comp_label="Work auth unclear — skipped",
                path_b_signals=upside_signals,
                disclosed_salary_text=disclosed_text,
                auth_tag=effective_auth,
            )
        caution_trust = True
        unclear_remote_rescue = True

    if is_path_c_job(job):
        if fit.fit_score < 45:
            return RoutingResult(
                route=ROUTE_SKIP,
                caution_trust=caution_trust,
                safe_comp_label="Below fit threshold for Path C",
                path_b_signals=upside_signals,
                disclosed_salary_text=disclosed_text,
                auth_tag=effective_auth,
            )
        safe_label = (
            f"Path C research/fellowship ({disclosed.display_text})"
            if disclosed is not None
            else "Path C research/fellowship — check cohort & fit"
        )
        if unclear_remote_rescue:
            safe_label += " (verify geo)"
        return RoutingResult(
            route=ROUTE_PATH_C,
            caution_trust=caution_trust,
            safe_comp_label=safe_label,
            path_b_signals=upside_signals,
            disclosed_salary_text=disclosed_text,
            auth_tag=effective_auth,
        )

    has_upside = len(upside_signals) > 0
    missing_count = len(fit.missing_skills)
    is_intern_like = fit.is_junior_or_intern or bool(_INTERN_TITLE_RE.search(str(job.get("title", ""))))

    if disclosed is not None and baseline is not None:
        annual_in_baseline = convert_currency(
            disclosed.annual_amount, disclosed.currency, baseline.currency, fx_rates
        )
        if annual_in_baseline is not None:
            if annual_in_baseline >= baseline.path_a_threshold:
                safe_label = f"Meets Path A target ({disclosed.display_text})"
                if fit.fit_score < 45:
                    route = ROUTE_SKIP
                elif fit.fit_score < 70 and 2 <= missing_count <= 4:
                    route = ROUTE_STRETCH
                else:
                    route = ROUTE_PATH_A
            else:
                safe_label = f"Below Path A target ({disclosed.display_text})"
                if has_upside and (annual_in_baseline < baseline.total_annual or is_intern_like or fit.fit_score >= 45):
                    route = ROUTE_PATH_B
                elif 2 <= missing_count <= 4 and fit.fit_score >= 50:
                    route = ROUTE_STRETCH
                else:
                    route = ROUTE_SKIP
            if unclear_remote_rescue and route != ROUTE_SKIP:
                safe_label += " (verify geo)"
            return RoutingResult(
                route=route,
                caution_trust=caution_trust,
                safe_comp_label=safe_label,
                path_b_signals=upside_signals,
                disclosed_salary_text=disclosed.display_text,
                auth_tag=effective_auth,
            )

    if disclosed is not None and baseline is None:
        safe_label = f"Disclosed comp ({disclosed.display_text})"
        if is_intern_like and has_upside and fit.fit_score >= 45:
            route = ROUTE_PATH_B
        elif fit.fit_score >= 70:
            route = ROUTE_PATH_A
        elif 2 <= missing_count <= 4 and fit.fit_score >= 45:
            route = ROUTE_STRETCH
        elif has_upside and fit.decision == "path_b_your_call" and fit.fit_score >= 45:
            route = ROUTE_PATH_B
        else:
            route = ROUTE_SKIP
        if unclear_remote_rescue and route != ROUTE_SKIP:
            safe_label += " (verify geo)"
        return RoutingResult(
            route=route,
            caution_trust=caution_trust,
            safe_comp_label=safe_label,
            path_b_signals=upside_signals,
            disclosed_salary_text=disclosed.display_text,
            auth_tag=effective_auth,
        )

    safe_label = "Comp undisclosed — verify range"
    if is_intern_like and has_upside and fit.fit_score >= 45:
        route = ROUTE_PATH_B
    elif fit.fit_score >= 70:
        route = ROUTE_UNDISCLOSED
    elif 2 <= missing_count <= 4 and fit.fit_score >= 45:
        route = ROUTE_STRETCH
    elif has_upside and fit.decision == "path_b_your_call" and fit.fit_score >= 45:
        route = ROUTE_PATH_B
    else:
        route = ROUTE_SKIP

    if unclear_remote_rescue and route != ROUTE_SKIP:
        safe_label += " (verify geo)"

    return RoutingResult(
        route=route,
        caution_trust=caution_trust,
        safe_comp_label=safe_label,
        path_b_signals=upside_signals,
        disclosed_salary_text=None,
        auth_tag=effective_auth,
    )
