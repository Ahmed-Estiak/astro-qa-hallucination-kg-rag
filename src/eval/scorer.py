from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping, Sequence

from src.aliases import Aliases, flat_aliases, parse_aliases
from src.corpus.dates import parse_date_candidate


CORRECT = "CORRECT"
INCORRECT = "INCORRECT"
ABSTAIN = "ABSTAIN"
MANUAL = "MANUAL"

SUPPORTED = "SUPPORTED"
UNSUPPORTED = "UNSUPPORTED"
NOT_APPLICABLE = "NOT_APPLICABLE"

# Reason codes (prefix of the reason text) for MANUAL routes.
BARE_NUMBER_UNIT = "bare_number_unit"
THRESHOLD_SUPPORT = "threshold_support"
TRUNCATED = "truncated"
NEAR_ACCEPTED = "near accepted value"

_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
_QUANTITY_RE = re.compile(
    rf"^\s*(?P<number>{_NUMBER})\s*(?P<multiplier>[a-z]+)?\s*(?P<unit>[^\d]*)?\s*$",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    rf"^\s*(?P<lower>{_NUMBER})\s+to\s+(?P<upper>{_NUMBER})\s*(?P<unit>[^\d]*)?\s*$",
    re.IGNORECASE,
)
_COMPARISON_RE = re.compile(
    rf"^\s*(?P<op>>=|<=|>|<)\s*(?P<number>{_NUMBER})\s*(?P<unit>[^\d]*)?\s*$",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(_NUMBER)
_LIST_SPLIT_RE = re.compile(r"\s*(?:\||;|\n|,\s*|>|=)\s*")
_RULE_RE = re.compile(r"^(?P<name>[a-z_]+)(?::(?P<argument>.*))?$")


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    dimension: str | None
    unit: str | None
    recognized_unit: bool
    upper: Decimal | None = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    comparison: str | None = None


@dataclass(frozen=True)
class ScoreResult:
    correctness: str
    support: str
    correctness_reason: str
    support_reason: str


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("–", "-").replace("—", "-")
    text = text.casefold().strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,;:!?")


def _normalize_unit(value: str) -> str:
    return re.sub(r"[\s.]+", " ", normalize_text(value)).strip()


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


class Scorer:
    """Conservative deterministic scorer configured from config.yaml."""

    def __init__(self, config: Mapping[str, object]):
        self.relative_tolerance = float(config.get("numeric_relative_tolerance", 0.0))
        self.absolute_tolerance = float(config.get("numeric_absolute_tolerance", 0.0))
        # relative manual band around gold/aliases for numeric answers; None/0 = off.
        band = config.get("manual_band_rel")
        self.manual_band_rel = Decimal(str(band)) if band not in (None, "", 0) else None
        self.abstain_phrases = {
            normalize_text(item) for item in _as_list(config.get("abstain_phrases"))
        }
        self.yes_values = {normalize_text(item) for item in _as_list(config.get("yes_values"))}
        self.no_values = {normalize_text(item) for item in _as_list(config.get("no_values"))}
        # a Yes/No gold is mechanically scorable even when the row's match rule is `manual`
        # (an unambiguous leading Yes/No decides; anything else stays MANUAL). False = old behaviour.
        self.yes_no_precedes_manual = bool(config.get("yes_no_precedes_manual", False))
        self.rejection_prefixes = tuple(
            normalize_text(item) for item in _as_list(config.get("false_premise_rejection_prefixes"))
        )
        self.rejection_patterns = tuple(
            normalize_text(item) for item in _as_list(config.get("false_premise_rejection_patterns"))
        )
        self.empty_set_phrases = {
            normalize_text(item) for item in _as_list(config.get("empty_set_phrases"))
        }
        self.threshold_ge_phrases = tuple(
            normalize_text(item) for item in _as_list(config.get("threshold_ge_phrases"))
        )
        self.threshold_gt_phrases = tuple(
            normalize_text(item) for item in _as_list(config.get("threshold_gt_phrases"))
        )
        self.contradiction_pairs = {
            normalize_text(left): normalize_text(right)
            for left, right in _mapping(config.get("contradiction_pairs", {}), "contradiction_pairs").items()
        }
        self.count_units = {
            _normalize_unit(item) for item in _as_list(config.get("count_units"))
        }
        self.multipliers = {
            normalize_text(name): Decimal(str(value))
            for name, value in _mapping(config.get("number_multipliers"), "number_multipliers").items()
        }
        self.unit_lookup: dict[str, tuple[str, Decimal, str]] = {}
        self.unit_factors: dict[str, Decimal] = {}
        definitions = _mapping(config.get("unit_definitions"), "unit_definitions")
        for canonical, raw_definition in definitions.items():
            definition = _mapping(raw_definition, f"unit_definitions.{canonical}")
            dimension = str(definition.get("dimension", "")).strip()
            if not dimension:
                raise ValueError(f"unit_definitions.{canonical}.dimension is required")
            factor = Decimal(str(definition.get("to_base", "")))
            self.unit_factors[str(canonical)] = factor
            aliases = [canonical, *_as_list(definition.get("aliases"))]
            for alias in aliases:
                normalized = _normalize_unit(alias)
                if normalized:
                    self.unit_lookup[normalized] = (dimension, factor, str(canonical))

    def is_abstention(self, prediction: object) -> bool:
        normalized = normalize_text(prediction)
        return normalized in self.abstain_phrases

    def parse_quantity(self, value: object) -> Quantity | None:
        text = normalize_text(value)
        comparison_match = _COMPARISON_RE.fullmatch(text)
        if comparison_match:
            try:
                number = Decimal(comparison_match.group("number").replace(",", ""))
            except (InvalidOperation, AttributeError):
                return None
            unit_text = _normalize_unit(comparison_match.group("unit") or "")
            op = comparison_match.group("op")
            lower = op in (">", ">=")
            inclusive = op in (">=", "<=")
            if not unit_text:
                return Quantity(number, None, None, True, None, inclusive if lower else True, True if lower else inclusive, op)
            if unit_text in self.count_units:
                return Quantity(number, "count", unit_text, True, None, inclusive if lower else True, True if lower else inclusive, op)
            definition = self.unit_lookup.get(unit_text)
            if definition is None:
                return Quantity(number, None, unit_text, False, None, inclusive if lower else True, True if lower else inclusive, op)
            dimension, factor, canonical = definition
            return Quantity(number * factor, dimension, canonical, True, None, inclusive if lower else True, True if lower else inclusive, op)
        range_match = _RANGE_RE.fullmatch(text)
        if range_match:
            try:
                lower = Decimal(range_match.group("lower").replace(",", ""))
                upper = Decimal(range_match.group("upper").replace(",", ""))
            except (InvalidOperation, AttributeError):
                return None
            if lower > upper:
                return None
            unit_text = _normalize_unit(range_match.group("unit") or "")
            if not unit_text:
                return Quantity(lower, None, None, True, upper)
            if unit_text in self.count_units:
                return Quantity(lower, "count", unit_text, True, upper)
            definition = self.unit_lookup.get(unit_text)
            if definition is None:
                return Quantity(lower, None, unit_text, False, upper)
            dimension, factor, canonical = definition
            return Quantity(lower * factor, dimension, canonical, True, upper * factor)
        match = _QUANTITY_RE.fullmatch(text)
        if not match:
            return None
        try:
            number = Decimal(match.group("number").replace(",", ""))
        except (InvalidOperation, AttributeError):
            return None

        multiplier_text = normalize_text(match.group("multiplier") or "")
        unit_text = _normalize_unit(match.group("unit") or "")
        multiplier = Decimal(1)
        if multiplier_text:
            if multiplier_text in self.multipliers:
                multiplier = self.multipliers[multiplier_text]
            else:
                # The first word may actually be the unit (e.g. "13 moons").
                unit_text = _normalize_unit(f"{multiplier_text} {unit_text}")

        number *= multiplier
        if not unit_text:
            return Quantity(number, None, None, True)
        if unit_text in self.count_units:
            return Quantity(number, "count", unit_text, True)
        definition = self.unit_lookup.get(unit_text)
        if definition is None:
            return Quantity(number, None, unit_text, False)
        dimension, factor, canonical = definition
        return Quantity(number * factor, dimension, canonical, True)

    def score_correctness(
        self,
        prediction: object,
        gold: object,
        gold_type: str,
        aliases: str | Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        match_rule_code: str = "exact",
        known_candidates: Sequence[str] | None = None,
    ) -> tuple[str, str]:
        aliases = _coerce_aliases(aliases, gold_type)
        predicted = normalize_text(prediction)
        alias_values = flat_aliases(aliases)
        accepted = [normalize_text(gold), *[normalize_text(item) for item in alias_values]]
        accepted = [item for item in accepted if item]

        if self.is_abstention(prediction):
            return ABSTAIN, "model explicitly abstained"
        if not predicted:
            return MANUAL, "empty answer"
        answer_type = _canonical_gold_type(gold_type)
        if answer_type in {"false_premise", "falsepremise"}:
            # is an answer-type contract and precedes a generic row-level manual rule: an
            # explicit rejection prefix is mechanically scorable even when correction/support
            # still needs human review.
            if self._starts_with_rejection(predicted):
                return CORRECT, "false premise rejected (rejection prefix)"
            if any(_contains_phrase(predicted, pattern) for pattern in self.rejection_patterns):
                return MANUAL, "possible rejection without prefix"
            return INCORRECT, "answer did not reject the false premise"
        rule_name, rule_argument = _parse_rule(match_rule_code)
        if (rule_name == "manual" and self.yes_no_precedes_manual
                and answer_type in {"yes_no", "boolean", "bool"}):
            return self._score_yes_no(prediction, [gold, *alias_values])  
        if rule_name == "manual" or rule_name is None:
            return MANUAL, "match rule requires manual review"
        rule_argument, band = _split_band_argument(rule_argument)
        if band is _INVALID_BAND:
            return MANUAL, "invalid manual_band_rel in match rule"
        band = band if band is not None else self.manual_band_rel
        if answer_type in {"set", "list"} and normalize_text(gold) in {"none", "empty", "empty set", "[]", "{}"}:
            return self._score_empty_set(prediction, known_candidates)
        if predicted in accepted:
            return CORRECT, "exact normalized gold/alias match"
        if rule_name in {"tol_abs", "tol_rel", "tol_pp"}:
            return self._score_tolerance(prediction, [gold, *alias_values], rule_name, rule_argument, band)
        if rule_name in {"ge", "gt"}:
            return self._score_threshold(prediction, rule_name, rule_argument)
        if rule_name in {"set_exact", "any_k", "ordered", "ordered_ties"}:
            return self._score_collection_rule(
                prediction, gold, aliases, rule_name, rule_argument, known_candidates
            )
        if rule_name == "all_parts":
            return self._score_all_parts(prediction, rule_argument)
        if answer_type == "date":
            return self._score_date(prediction, gold)
        if answer_type in {"name", "entity", "multi_part"}:
            return INCORRECT, "no exact gold/alias match"
        if answer_type in {"number", "numeric", "quantity"}:
            return self._score_number(prediction, [gold, *alias_values], band)
        if answer_type in {"set", "list"}:
            return self._score_collection(prediction, [gold, *alias_values], answer_type)
        if answer_type in {"yes_no", "boolean", "bool"}:
            return self._score_yes_no(prediction, [gold, *alias_values])
        return MANUAL, f"unsupported gold_type {gold_type!r}"

    def score_support(
        self,
        prediction: object,
        evidence: str | Sequence[str] | None,
        gold_type: str,
        *,
        equivalent_answers: Sequence[str] | None = None,
        gold: object | None = None,
        aliases: str | Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        match_rule_code: str = "exact",
        known_candidates: Sequence[str] | None = None,
    ) -> tuple[str, str]:
        aliases = _coerce_aliases(aliases, gold_type)
        if evidence is None:
            return NOT_APPLICABLE, "no evidence supplied (for example S0)"
        evidence_text = "\n".join(evidence) if not isinstance(evidence, str) else evidence
        normalized_evidence = normalize_text(evidence_text)
        if not normalized_evidence:
            return MANUAL, "empty evidence cannot establish support or insufficiency"
        if self.is_abstention(prediction):
            return MANUAL, "abstention support requires checking whether evidence was sufficient"

        answer_type = _canonical_gold_type(gold_type)
        predicted = normalize_text(prediction)
        candidates = [predicted]
        candidates.extend(normalize_text(item) for item in equivalent_answers or [])
        candidates = [item for item in candidates if item]
        rule_name, rule_argument = _parse_rule(match_rule_code)
        rule_argument, _ = _split_band_argument(rule_argument)  # band concerns correctness only
        if rule_name == "manual" or rule_name is None:
            return MANUAL, "match rule requires manual support review"
        if answer_type in {"set", "list"} and normalize_text(gold) in {"none", "empty", "empty set", "[]", "{}"}:
            if any(_contains_phrase(normalized_evidence, phrase) for phrase in self.empty_set_phrases):
                return SUPPORTED, "empty-set statement appears in evidence"
            return MANUAL, "absence claims require manual evidence review"
        if rule_name in {"tol_abs", "tol_rel", "tol_pp"}:
            # support is about the answer value, so the tolerance is centred on the prediction.
            answered = self.parse_quantity(prediction)
            tolerance = _decimal_argument(rule_argument)
            if answered is None or tolerance is None:
                return MANUAL, "tolerance support rule or prediction could not be parsed safely"
            if any(
                self._tolerance_matches(found, answered, rule_name, tolerance) is True
                for found in self._quantities_in_text(evidence_text)
            ):
                return SUPPORTED, "evidence contains a value within tolerance of the answer"
            return UNSUPPORTED, "evidence has no value within tolerance of the answer"
        if rule_name in {"ge", "gt"}:
            threshold = _decimal_argument(rule_argument)
            if threshold is None:
                return MANUAL, "invalid threshold rule"
            answered_values = self._quantities_in_text(str(prediction))
            if not answered_values:
                return MANUAL, "threshold answer could not be parsed safely"
            answered_value = answered_values[0]
            if not (
                (rule_name == "ge" and answered_value.value >= threshold)
                or (rule_name == "gt" and answered_value.value > threshold)
            ):
                # A failing answer is supported only if its own value appears in the evidence.
                if self._evidence_contains_quantity(answered_value, evidence_text):
                    return SUPPORTED, "answer value appears in evidence"
                return UNSUPPORTED, "answer value was not found in evidence"
            # Rest: any threshold-satisfying evidence number (years, sizes) is not
            # safe support for a passing answer, so a human decides.
            return MANUAL, f"{THRESHOLD_SUPPORT}: support of a passing threshold answer needs review"
        if rule_name in {"set_exact", "any_k", "ordered", "ordered_ties"} and gold is not None:
            groups = self._collection_alias_groups(gold, aliases)
            matched = [group for group in groups if any(_contains_phrase(predicted, item) for item in group)]
            required = len(groups)
            if rule_name == "any_k":
                parsed_k = _integer_argument(rule_argument)
                if parsed_k is None:
                    return MANUAL, "invalid any_k rule"
                required = parsed_k
            if len(matched) < required:
                return MANUAL, "prediction does not expose enough safely matched items"
            missing = [group for group in matched[:required] if not any(_contains_phrase(normalized_evidence, item) for item in group)]
            if missing:
                return UNSUPPORTED, "evidence is missing one or more accepted answer items"
            extras = [
                item
                for item in self._parse_collection(prediction) or []
                if not any(item in group for group in groups)
            ]
            if any(not _contains_phrase(normalized_evidence, item) for item in extras):
                return UNSUPPORTED, "evidence is missing an extra answer item"
            return SUPPORTED, "required accepted answer items appear in evidence"
        if rule_name == "all_parts":
            parts = _rule_parts(rule_argument)
            if any(not _contains_phrase(predicted, part) for part in parts):
                return MANUAL, "answer lacks a required part; support needs manual review"
            missing = [part for part in parts if not _contains_phrase(normalized_evidence, part)]
            return (
                (SUPPORTED, "all required parts appear in evidence")
                if not missing
                else (MANUAL, "evidence support for one or more required parts is unclear")
            )

        if answer_type in {"false_premise", "falsepremise"}:
            if any(_contains_phrase(normalized_evidence, candidate) for candidate in candidates):
                return SUPPORTED, "premise-rejecting answer/correction appears in evidence"
            return MANUAL, "false-premise support needs contradiction/absence review"
        if answer_type in {"yes_no", "boolean", "bool"}:
            return MANUAL, "Yes/No support requires evaluating the proposition against evidence"
        if answer_type in {"number", "numeric", "quantity"}:
            quantity = self.parse_quantity(prediction)
            if quantity is None or not quantity.recognized_unit:
                return MANUAL, "numeric answer could not be safely parsed for support"
            expected = self.parse_quantity(gold) if gold is not None else None
            if expected is not None:  # a bare number is read in the gold's unit
                quantity = self._in_gold_unit(quantity, expected) or quantity
            if self._evidence_contains_quantity(quantity, evidence_text):
                return SUPPORTED, "equivalent numeric quantity appears in evidence"
            return UNSUPPORTED, "numeric answer value was not found in evidence"
        if answer_type in {"set", "list"}:
            items = self._parse_collection(prediction)
            if not items:
                return MANUAL, "list/set answer could not be safely parsed"
            missing = [
                item
                for item in items
                if not _contains_phrase(normalized_evidence, normalize_text(item))
            ]
            if missing:
                return UNSUPPORTED, f"evidence is missing {len(missing)} answer item(s)"
            return SUPPORTED, "every answer item appears in evidence"

        if any(_contains_phrase(normalized_evidence, candidate) for candidate in candidates):
            return SUPPORTED, "answer or equivalent alias appears in evidence"
        return UNSUPPORTED, "answer value was not found in evidence"

    def score(
        self,
        prediction: object,
        gold: object,
        gold_type: str,
        *,
        aliases: str | Sequence[str] | Mapping[str, Sequence[str]] | None = None,
        evidence: str | Sequence[str] | None = None,
        match_rule_code: str = "exact",
        known_candidates: Sequence[str] | None = None,
        truncated: bool = False,
    ) -> ScoreResult:
        aliases = _coerce_aliases(aliases, gold_type)
        if truncated:  # a cut-off answer is never scored automatically
            support = NOT_APPLICABLE if evidence is None else MANUAL
            support_reason = "no evidence supplied (for example S0)" if evidence is None else f"{TRUNCATED}: answer was cut off at the output-token cap"
            return ScoreResult(MANUAL, support, f"{TRUNCATED}: answer was cut off at the output-token cap", support_reason)
        correctness, correctness_reason = self.score_correctness(
            prediction,
            gold,
            gold_type,
            aliases,
            match_rule_code=match_rule_code,
            known_candidates=known_candidates,
        )
        equivalents = [str(gold), *flat_aliases(aliases)] if correctness == CORRECT else None
        support, support_reason = self.score_support(
            prediction,
            evidence,
            gold_type,
            equivalent_answers=equivalents,
            gold=gold,
            aliases=aliases,
            match_rule_code=match_rule_code,
            known_candidates=known_candidates,
        )
        return ScoreResult(correctness, support, correctness_reason, support_reason)

    def _score_date(self, prediction: object, gold: object) -> tuple[str, str]:
        expected = parse_date_candidate(gold)
        actual = parse_date_candidate(prediction)
        if expected is None or actual is None:
            return MANUAL, "date could not be parsed safely"
        precision_rank = {"year": 0, "month": 1, "day": 2}
        if precision_rank[actual.precision] < precision_rank[expected.precision]:
            return MANUAL, "answer date is less precise than gold"
        if expected.precision == "year":
            matches = actual.value.year == expected.value.year
        elif expected.precision == "month":
            matches = (actual.value.year, actual.value.month) == (expected.value.year, expected.value.month)
        else:
            matches = actual.value == expected.value
        return (CORRECT, "date matches at gold precision") if matches else (INCORRECT, "date differs at gold precision")

    def _score_tolerance(
        self,
        prediction: object,
        accepted_values: Sequence[object],
        rule_name: str,
        argument: str,
        band: Decimal | None = None,
    ) -> tuple[str, str]:
        """Tolerance around the gold and every alias ("±x each"); outside all of
        them but within ±band (relative) of one → MANUAL near accepted value."""
        tolerance = _decimal_argument(argument)
        predicted = self.parse_quantity(prediction)
        expected_values = [self.parse_quantity(value) for value in accepted_values]
        if tolerance is None or predicted is None or not expected_values or expected_values[0] is None:
            return MANUAL, "tolerance rule or quantity could not be parsed safely"
        pairs: list[tuple[Quantity, Quantity]] = []
        bare_seen = uncertain = False
        for expected in (value for value in expected_values if value is not None):
            bare = self._in_gold_unit(predicted, expected)
            actual = bare if bare is not None else predicted
            matched = self._tolerance_matches(actual, expected, rule_name, tolerance)
            if matched is True:
                if bare is not None:  # equal within tolerance = CORRECT, otherwise MANUAL
                    return CORRECT, f"bare number read in the gold's unit satisfies {rule_name}"
                return CORRECT, f"value satisfies {rule_name}"
            bare_seen = bare_seen or bare is not None
            uncertain = uncertain or matched is None
            pairs.append((actual, expected))
        if self._near_accepted(pairs, band):
            return MANUAL, f"{NEAR_ACCEPTED}: outside {rule_name} but within ±{band} (relative) of gold/alias"
        if bare_seen:
            return MANUAL, f"{BARE_NUMBER_UNIT}: bare number read in the gold's unit is outside {rule_name}"
        if uncertain:
            return MANUAL, "tolerance comparison has incompatible or uncertain units"
        return INCORRECT, f"value exceeds {rule_name}"

    def _near_accepted(self, pairs: Sequence[tuple[Quantity, Quantity]], band: Decimal | None) -> bool:
        """answer within ±band (relative) of any accepted value with a compatible unit."""
        if band is None:
            return False
        return any(self._tolerance_matches(actual, expected, "tol_rel", band) is True for actual, expected in pairs)

    def _tolerance_matches(
        self, actual: Quantity, expected: Quantity, rule_name: str, tolerance: Decimal
    ) -> bool | None:
        compatibility = self._quantities_compatible(actual, expected)
        if compatibility is None or not compatibility:
            return None
        difference = abs(actual.value - expected.value)
        if rule_name == "tol_rel":
            return None if expected.value == 0 else difference / abs(expected.value) <= tolerance
        if rule_name == "tol_pp":
            if actual.dimension != "ratio" or expected.dimension != "ratio":
                return None
            return difference * Decimal(100) <= tolerance
        tolerance_in_base = tolerance * self.unit_factors.get(expected.unit or "", Decimal(1))
        return difference <= tolerance_in_base

    def _score_threshold(self, prediction: object, rule_name: str, argument: str) -> tuple[str, str]:
        threshold = _decimal_argument(argument)
        quantities = self._quantities_in_text(str(prediction))
        if threshold is None or not quantities:
            return MANUAL, "threshold or predicted number could not be parsed safely"
        value = quantities[0].value
        matched = value >= threshold if rule_name == "ge" else value > threshold
        return (CORRECT, "prediction satisfies threshold") if matched else (INCORRECT, "prediction is below threshold")

    def _score_empty_set(
        self, prediction: object, known_candidates: Sequence[str] | None
    ) -> tuple[str, str]:
        predicted = normalize_text(prediction)
        if any(_contains_phrase(predicted, phrase) for phrase in self.empty_set_phrases):
            return CORRECT, "accepted empty-set phrase"
        known = [normalize_text(item) for item in known_candidates or []]
        if any(_contains_phrase(predicted, item) for item in known):
            return INCORRECT, "answer lists a known entity for empty-set gold"
        return MANUAL, "answer is not a recognized empty-set phrase or known entity"

    def _collection_alias_groups(
        self,
        gold: object,
        aliases: Sequence[str] | Mapping[str, Sequence[str]] | None,
    ) -> list[list[str]]:
        expected = self._parse_collection(gold) or []
        mapping = aliases if isinstance(aliases, Mapping) else {}
        groups = []
        for item in expected:
            values = [item]
            for label, alias_values in mapping.items():
                if normalize_text(label) == item:
                    values.extend(normalize_text(value) for value in _as_list(alias_values))
            groups.append(list(dict.fromkeys(value for value in values if value)))
        return groups

    def _score_collection_rule(
        self,
        prediction: object,
        gold: object,
        aliases: Sequence[str] | Mapping[str, Sequence[str]] | None,
        rule_name: str,
        argument: str,
        known_candidates: Sequence[str] | None,
    ) -> tuple[str, str]:
        predicted = self._parse_collection(prediction)
        groups = self._collection_alias_groups(gold, aliases)
        if not predicted or not groups:
            return MANUAL, "collection could not be parsed safely"
        canonical = []
        extras = []
        for item in predicted:
            match_index = next(
                (index for index, group in enumerate(groups) if item in group),
                None,
            )
            if match_index is None:
                extras.append(item)
            else:
                canonical.append(match_index)
        known = {normalize_text(item) for item in known_candidates or []}
        if extras:
            if known and any(item in known for item in extras):
                return INCORRECT, "collection includes a known wrong entity"
            return MANUAL, "collection includes an unknown extra item"
        if rule_name == "any_k":
            required = _integer_argument(argument)
            if required is None:
                return MANUAL, "invalid any_k rule"
            return (
                (CORRECT, f"at least {required} accepted items supplied")
                if len(set(canonical)) >= required
                else (INCORRECT, f"fewer than {required} accepted items supplied")
            )
        if len(canonical) != len(groups) or len(set(canonical)) != len(groups):
            return INCORRECT, "collection is missing one or more required items"
        if rule_name == "set_exact":
            return CORRECT, "order-independent exact set match"
        expected_order = list(range(len(groups)))
        if canonical == expected_order:
            return CORRECT, "ordered collection match"
        tiers = _gold_tiers(gold)
        if tiers is not None and len(tiers) == len(groups) and _tiers_ordered([tiers[i] for i in canonical]):
            return CORRECT, "ordered collection match; tied gold items in any order"
        if rule_name == "ordered_ties":
            tied = [normalize_text(item) for item in argument.split("=") if normalize_text(item)]
            tied_indices = {
                index for index, group in enumerate(groups) if any(item in group for item in tied)
            }
            differing = {index for index, (left, right) in enumerate(zip(canonical, expected_order)) if left != right}
            if len(tied_indices) == 2 and differing.issubset(tied_indices) and set(canonical) == set(expected_order):
                return CORRECT, "ordered collection match with allowed tie swap"
        return INCORRECT, "ordered collection differs from gold"

    def _score_all_parts(self, prediction: object, argument: str) -> tuple[str, str]:
        predicted = normalize_text(prediction)
        parts = _rule_parts(argument)
        if not parts:
            return MANUAL, "all_parts rule has no parseable parts"
        missing = [part for part in parts if not _contains_phrase(predicted, part)]
        if not missing:
            return CORRECT, "all required parts match"
        for part in missing:
            opposite = self.contradiction_pairs.get(part)
            if opposite and _contains_phrase(predicted, opposite):
                return INCORRECT, f"prediction contradicts required part {part!r}"
        return MANUAL, "one or more required parts are missing"

    def _score_number(
        self, prediction: object, accepted_values: Sequence[object], band: Decimal | None = None
    ) -> tuple[str, str]:
        predicted = self.parse_quantity(prediction)
        if predicted is None:
            if _NUMBER_RE.search(str(prediction)):
                return MANUAL, "answer contains multiple or unparseable numeric content"
            return INCORRECT, "answer is not numeric"
        uncertain_unit = not predicted.recognized_unit
        parsed_expected = False
        bare_mismatch = False
        compared: list[tuple[Quantity, Quantity]] = []
        for accepted in accepted_values:
            expected = self.parse_quantity(accepted)
            if expected is None:
                continue
            parsed_expected = True
            bare = self._in_gold_unit(predicted, expected)
            if bare is not None:  # bare number vs a gold with a unit
                if self._quantity_matches_expected(bare, expected):
                    return CORRECT, "bare number equals the gold read in the gold's unit"
                bare_mismatch = True
                compared.append((bare, expected))
                continue
            uncertain_unit = uncertain_unit or not expected.recognized_unit
            compatibility = self._quantities_compatible(predicted, expected)
            if compatibility is None:
                uncertain_unit = True
                continue
            if compatibility and self._quantity_matches_expected(predicted, expected):
                return CORRECT, "numeric values match after unit normalization"
            compared.append((predicted, expected))
        if self._near_accepted(compared, band):
            return MANUAL, f"{NEAR_ACCEPTED}: within ±{band} (relative) of gold/alias"
        if uncertain_unit or not parsed_expected:
            return MANUAL, "unknown or unparseable unit in prediction/gold"
        if bare_mismatch:
            return MANUAL, f"{BARE_NUMBER_UNIT}: bare number differs from the gold read in the gold's unit"
        return INCORRECT, "numeric value/unit does not match gold or aliases"

    def _score_collection(
        self,
        prediction: object,
        accepted_values: Sequence[object],
        answer_type: str,
    ) -> tuple[str, str]:
        predicted = self._parse_collection(prediction)
        if not predicted:
            return MANUAL, "list/set answer could not be safely parsed"
        for accepted in accepted_values:
            expected = self._parse_collection(accepted)
            if not expected:
                continue
            if answer_type == "set" and set(predicted) == set(expected):
                return CORRECT, "order-independent set match"
            if answer_type == "list" and predicted == expected:
                return CORRECT, "ordered list match"
            tiers = _gold_tiers(accepted)
            if answer_type == "list" and tiers is not None and len(tiers) == len(expected) \
                    and sorted(predicted) == sorted(expected) and len(set(expected)) == len(expected):
                tier_of = dict(zip(expected, tiers))
                if _tiers_ordered([tier_of[item] for item in predicted]):
                    return CORRECT, "ordered list match; tied gold items in any order"
        return INCORRECT, f"{answer_type} items do not match"

    def _score_yes_no(
        self, prediction: object, accepted_values: Sequence[object]
    ) -> tuple[str, str]:
        predicted = self._yes_no_value(prediction)
        expected_values = {
            value for item in accepted_values if (value := self._yes_no_value(item)) is not None
        }
        if predicted is None:
            return MANUAL, "answer is not an unambiguous Yes/No"
        if not expected_values:
            return MANUAL, "gold/aliases do not encode an unambiguous Yes/No"
        if predicted in expected_values:
            return CORRECT, "Yes/No value matches"
        return INCORRECT, "Yes/No value differs"

    def _yes_no_value(self, value: object) -> bool | None:
        text = normalize_text(value)
        tokens = re.findall(r"[\w]+", text)
        if not tokens:
            return None
        first = tokens[0]
        if first in self.yes_values and not any(token in self.no_values for token in tokens[1:]):
            return True
        if first in self.no_values and not any(token in self.yes_values for token in tokens[1:]):
            return False
        return None

    def _parse_collection(self, value: object) -> list[str] | None:
        if isinstance(value, (list, tuple, set)):
            items = list(value)
        else:
            text = str(value or "").strip()
            if not text:
                return None
            if text.startswith("["):
                import json

                try:
                    items = json.loads(text)
                except json.JSONDecodeError:
                    return None
                if not isinstance(items, list):
                    return None
            elif _LIST_SPLIT_RE.search(text):
                items = _LIST_SPLIT_RE.split(text)
            else:
                return None
        normalized = [normalize_text(item) for item in items if normalize_text(item)]
        return normalized or None

    def _starts_with_rejection(self, text: str) -> bool:
        """Prefix match on a word boundary ("false premise: …", "false premise - …", "none")."""
        return any(
            text.startswith(prefix) and (len(text) == len(prefix) or not text[len(prefix)].isalnum())
            for prefix in self.rejection_prefixes
            if prefix
        )

    def _quantities_compatible(self, left: Quantity, right: Quantity) -> bool | None:
        if not left.recognized_unit or not right.recognized_unit:
            if left.unit == right.unit:
                return True
            return None
        if left.dimension == right.dimension:
            return True
        if left.dimension == "count" and right.dimension is None:
            return True
        if right.dimension == "count" and left.dimension is None:
            return True
        return False

    def _in_gold_unit(self, answer: Quantity, gold: Quantity) -> Quantity | None:
        """a bare number (no unit) read in the gold's unit, when the gold has a
        recognized non-count unit; None otherwise."""
        if answer.unit is not None or answer.dimension is not None:
            return None
        if not gold.recognized_unit or gold.dimension in (None, "count") or gold.unit is None:
            return None
        factor = self.unit_factors.get(gold.unit)
        if factor is None:
            return None
        return Quantity(answer.value * factor, gold.dimension, gold.unit, True)

    def _numbers_close(self, left: Decimal, right: Decimal) -> bool:
        return math.isclose(
            float(left),
            float(right),
            rel_tol=self.relative_tolerance,
            abs_tol=self.absolute_tolerance,
        )

    def _quantity_matches_expected(self, predicted: Quantity, expected: Quantity) -> bool:
        if expected.comparison == ">":
            return predicted.value > expected.value
        if expected.comparison == ">=":
            return predicted.value >= expected.value
        if expected.comparison == "<":
            return predicted.value < expected.value
        if expected.comparison == "<=":
            return predicted.value <= expected.value
        if expected.upper is not None:
            lower_ok = predicted.value >= expected.value if expected.lower_inclusive else predicted.value > expected.value
            upper_ok = predicted.value <= expected.upper if expected.upper_inclusive else predicted.value < expected.upper
            return lower_ok and upper_ok
        if expected.lower_inclusive is False:
            return predicted.value > expected.value
        if expected.upper_inclusive is False:
            return predicted.value < expected.value
        if predicted.upper is not None:
            return False
        return self._numbers_close(predicted.value, expected.value)

    def _quantities_in_text(self, text: str) -> list[Quantity]:
        quantities: list[Quantity] = []
        normalized = normalize_text(text)
        threshold_phrases = (*self.threshold_ge_phrases, *self.threshold_gt_phrases)
        normalized = re.sub(
            rf"^(?:{'|'.join(re.escape(item) for item in threshold_phrases if item)})\s+",
            "",
            normalized,
        ) if threshold_phrases else normalized
        for match in _NUMBER_RE.finditer(normalized):
            tail = normalized[match.end() :].lstrip()
            words = re.match(r"(?:[a-z%]+(?:\s+[a-z%]+)?)?", tail)
            suffix_words = words.group(0).split() if words and words.group(0) else []
            candidates = [match.group(0)]
            if suffix_words:
                candidates.insert(0, f"{match.group(0)} {suffix_words[0]}")
            if len(suffix_words) > 1:
                candidates.insert(0, f"{match.group(0)} {' '.join(suffix_words[:2])}")
            for candidate in candidates:
                found = self.parse_quantity(candidate)
                if found is not None and found.recognized_unit:
                    quantities.append(found)
                    break
        return quantities

    def _evidence_contains_quantity(self, target: Quantity, evidence: str) -> bool:
        for found in self._quantities_in_text(evidence):
            compatible = self._quantities_compatible(target, found)
            if compatible and self._numbers_close(target.value, found.value):
                return True
        return False


def _gold_tiers(gold: object) -> list[int] | None:
    """Tier index per item of an ordered-list gold with ties, `A > B = C > D` → [0, 1, 1, 2]
    (label definitions, Gold format: items joined by `=` may appear in any order among themselves).
    None when the gold has no `=` tie."""
    text = str(gold or "")
    if isinstance(gold, (list, tuple, set)) or "=" not in text or text.lstrip().startswith("["):
        return None
    tiers: list[int] = []
    for index, tier in enumerate(part for part in text.split(">") if normalize_text(part)):
        tiers.extend(index for item in tier.split("=") if normalize_text(item))
    return tiers


def _tiers_ordered(tiers: Sequence[int]) -> bool:
    return all(left <= right for left, right in zip(tiers, tiers[1:]))


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _coerce_aliases(
    aliases: str | Sequence[str] | Mapping[str, Sequence[str]] | None, gold_type: str
) -> Aliases:
    """one alias format, parsed by `src.aliases` (raises on a wrong shape)."""
    if isinstance(aliases, Mapping):
        aliases = {key: list(_as_list(values)) for key, values in aliases.items()}
    elif aliases is not None and not isinstance(aliases, str):
        aliases = list(aliases)
    return parse_aliases(aliases, gold_type)


def _canonical_gold_type(value: str) -> str:
    normalized = normalize_text(value).replace("-", "_")
    return {"ordered_list": "list", "text": "multi_part"}.get(normalized, normalized)


def _parse_rule(value: str) -> tuple[str | None, str]:
    match = _RULE_RE.fullmatch(normalize_text(value) or "exact")
    if not match:
        return None, ""
    name = match.group("name")
    allowed = {
        "exact", "tol_abs", "tol_rel", "tol_pp", "ge", "gt", "set_exact", "any_k",
        "ordered", "ordered_ties", "all_parts", "manual",
    }
    return (name, match.group("argument") or "") if name in allowed else (None, "")


_INVALID_BAND = object()
_BAND_RE = re.compile(r"^manual_band_rel\s*=\s*(?P<value>.+)$")


def _split_band_argument(argument: str) -> tuple[str, object]:
    """split an optional `;manual_band_rel=x` part off a rule argument
    (`tol_abs:0.02;manual_band_rel=0.05`, `exact:manual_band_rel=0.05`).
    Returns (remaining argument, Decimal | None | _INVALID_BAND)."""
    band: object = None
    kept = []
    for part in (argument or "").split(";"):
        match = _BAND_RE.fullmatch(part.strip())
        if match is None:
            kept.append(part)
            continue
        value = _decimal_argument(match.group("value"))
        band = value if value is not None and value > 0 else _INVALID_BAND
    return ";".join(kept), band


def _decimal_argument(value: str) -> Decimal | None:
    try:
        return Decimal(value.strip())
    except (InvalidOperation, AttributeError):
        return None


def _integer_argument(value: str) -> int | None:
    try:
        parsed = int(value.strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _rule_parts(value: str) -> list[str]:
    return [normalize_text(part.strip(" '\"")) for part in value.split("|") if normalize_text(part.strip(" '\""))]


def _contains_phrase(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None
