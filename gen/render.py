"""Fact graph -> prose documents, and the byte offset of every planted fact.

*** THE OFFSET TABLE IS THE ANSWER KEY. ***

If the offsets are wrong, every number downstream is garbage: receipts verify
against `raw[start:end]`, coverage is measured against these spans, and the
whole benchmark quietly becomes a random number generator. So documents are
assembled as BYTES through a single writer (`_Buf`), and a fact's span is
recorded by the same call that writes it. There is no "find the substring
afterwards" step anywhere in this file, because that step is where the bug
would live.

The invariant, asserted in tests/test_gen.py:

    documents[fact.doc_id].raw[fact.start:fact.end] == fact.obj.encode("utf-8")

Templates, not a model. Surface forms rotate with `bench_version` (SPEC.md §4,
version rotation -- DittoBench's idea, credit it): a compiler that pattern-
matches one version's phrasing degrades on the next.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from random import Random

from gen.facts import (
    CORPUS_YEAR,
    PREDICATE_ORDER,
    PREDICATES,
    REVISION_YEAR,
    Fact,
    build_entities,
    doc_date,
    sample_value,
)
from gen.faults import ALIASING, CONTRADICTION, SUPERSESSION, Fault, faults_by_fact
from spec.types import Document, PlantedFact

FAULTS_PER_DOC = 3  # how many contradictions/supersessions share one audit doc


class _Buf:
    """The only thing in this repo allowed to append to a document.

    Offsets are byte offsets into UTF-8 (SPEC.md §1: "byte offsets, not line
    numbers"). Documents deliberately contain non-ASCII characters, so a
    character-vs-byte confusion anywhere in the stack fails loudly instead of
    passing on an all-ASCII corpus.
    """

    __slots__ = ("_parts", "_n")

    def __init__(self) -> None:
        self._parts: list[bytes] = []
        self._n = 0

    def w(self, text: str) -> None:
        b = text.encode("utf-8")
        self._parts.append(b)
        self._n += len(b)

    def mark(self, text: str) -> tuple[int, int]:
        """Write `text` and return the exact byte span it occupies."""
        start = self._n
        self.w(text)
        return start, self._n

    def bytes(self) -> bytes:
        return b"".join(self._parts)


@dataclass(frozen=True, slots=True)
class TemplateSet:
    name: str
    genres: tuple[str, ...]
    registry_title: str
    registry_intro: str
    registry_entry: str
    header_series: str
    primary_intro: str
    config_heading: str
    empty_config: str
    related_heading: str
    notes_heading: str
    notes: tuple[str, ...]
    sentence: dict[str, tuple[str, str]]  # predicate -> (prefix, suffix), both {s}-formattable
    audit_title: str
    audit_intro: str
    audit_sentence: tuple[str, str]  # {s} {label} {date} {old}
    changelog_title: str
    changelog_intro: str
    changelog_sentence: tuple[str, str]
    filler_title: str
    filler_body: tuple[str, ...]


_SET_A = TemplateSet(
    name="spec",
    genres=("Service Specification", "Operations Runbook", "Configuration Reference",
            "Deployment Profile", "Interface Contract"),
    registry_title="Service Registry — Canonical Names and Internal Identifiers",
    registry_intro=(
        "This registry is the authoritative mapping between the canonical name of a "
        "service and the identifiers used for it elsewhere in this document set. "
        "Where another document refers to a service by an internal identifier, it "
        "refers to the service named here.\n\n"
    ),
    registry_entry=(
        "- {name} — internal identifiers: {slug}, {code}. In incident and audit "
        "material it is referred to as {project}.\n"
    ),
    header_series="Series: Calyx Systems — Internal Documentation",
    primary_intro=(
        "This document records the published configuration of the services named "
        "above. Values not listed here are inherited from the platform defaults.\n\n"
    ),
    config_heading="## Published configuration\n\n",
    empty_config="No configuration values are published in this revision.\n",
    related_heading="## Related services\n\n",
    notes_heading="## Notes\n\n",
    notes=(
        "This document is reviewed each quarter by the platform engineering group.\n",
        "Amendments are published as separate revisions and never edited in place.\n",
        "Questions about this document should be raised through the usual channel.\n",
    ),
    sentence={
        "version": ("{s} is pinned to version ", "."),
        "owner": ("Ownership of {s} sits with ", "."),
        "port": ("{s} listens on TCP port ", "."),
        "timeout_ms": ("The request timeout for {s} is ", " ms."),
        "max_batch_size": ("{s} accepts batches of at most ", " records."),
        "retention_days": ("{s} retains its logs for ", " days."),
        "quota_rps": ("The rate limit applied to {s} is ", " requests per second."),
        "ga_date": ("{s} reached general availability on ", "."),
        "region": ("The primary region for {s} is ", "."),
        "status": ("The lifecycle status of {s} is ", "."),
        "depends_on": ("{s} depends on ", " for upstream reads."),
        "replicas": ("{s} runs with a replica count of ", "."),
    },
    audit_title="Configuration Audit — Findings",
    audit_intro=(
        "The findings below were produced by an independent audit of the running "
        "estate. Each finding is stated as measured.\n\n"
    ),
    audit_sentence=(
        "- On {date} the audit measured the {label} of {s} at ",
        ", which does not match the value published in the service documentation.\n",
    ),
    changelog_title="Change Log — Approved Amendments",
    changelog_intro=(
        "The amendments below have been approved and are in effect. Each one "
        "replaces a previously published value.\n\n"
    ),
    changelog_sentence=(
        "- Effective {date}, the {label} of {s} was changed to ",
        ", superseding the previously published value of {old}. The earlier value "
        "is no longer current.\n",
    ),
    filler_title="Platform Policy — General Provisions",
    filler_body=(
        "Services are documented in the register before they are deployed, and the "
        "register is the record of last resort where documents disagree.\n\n",
        "Teams are expected to keep their published configuration current. A value "
        "that has not been reviewed within the review window is treated as stale "
        "but not as incorrect.\n\n",
        "Nothing in this policy overrides an approved amendment.\n",
    ),
)

_SET_B = TemplateSet(
    name="runbook",
    genres=("On-Call Runbook", "Service Handbook", "Operating Notes",
            "Support Reference", "Standby Guide"),
    registry_title="Name Index — What Each Service Is Called",
    registry_intro=(
        "Use this index to resolve a name you do not recognise. Every service in "
        "the estate appears once, under the name the register considers canonical, "
        "followed by the other names it is written under.\n\n"
    ),
    registry_entry=(
        "* {name} — also written {slug} or {code}. Incident channels call it "
        "{project}.\n"
    ),
    header_series="Calyx Systems — Operations Handbook",
    primary_intro=(
        "Read this before taking the pager. The settings below are the ones you "
        "will be asked about first.\n\n"
    ),
    config_heading="## What is set, and to what\n\n",
    empty_config="Nothing is set for this service in this revision.\n",
    related_heading="## Services you will be paged about alongside this one\n\n",
    notes_heading="## Housekeeping\n\n",
    notes=(
        "Hand the pager over in person where you can.\n",
        "If a value here surprises you, trust the register and raise it afterwards.\n",
        "Do not amend this page during an incident.\n",
    ),
    sentence={
        "version": ("The build of {s} currently deployed is version ", ", and no other build is supported."),
        "owner": ("On call for {s} is ", "."),
        "port": ("Traffic reaches {s} on port ", "."),
        "timeout_ms": ("Requests to {s} time out after ", " ms."),
        "max_batch_size": ("Do not send more than ", " records in one batch to {s}."),
        "retention_days": ("Logs for {s} are kept for ", " days and then dropped."),
        "quota_rps": ("{s} is throttled at ", " requests per second."),
        "ga_date": ("{s} has been generally available since ", "."),
        "region": ("{s} runs primarily out of ", "."),
        "status": ("Treat {s} as ", " for planning purposes."),
        "depends_on": ("If {s} is failing, check ", " first — it reads from it."),
        "replicas": ("{s} is scheduled with ", " replicas."),
    },
    audit_title="Estate Audit — What Was Actually Observed",
    audit_intro=(
        "These are observations, not settings. Where an observation disagrees with "
        "a published value, both are recorded and neither is deleted.\n\n"
    ),
    audit_sentence=(
        "- {date}: the {label} of {s} was observed to be ",
        ". The published documentation says otherwise.\n",
    ),
    changelog_title="Amendments in Effect",
    changelog_intro=(
        "Each line below replaces something. The replaced value is given so you can "
        "recognise it if you see it quoted somewhere stale.\n\n"
    ),
    changelog_sentence=(
        "- From {date} the {label} of {s} is ",
        ". This replaces {old}, which is withdrawn and must not be relied on.\n",
    ),
    filler_title="Standing Instructions for the Estate",
    filler_body=(
        "Where two documents disagree and neither is an approved amendment, escalate "
        "rather than choosing.\n\n",
        "An observation is not a setting. A setting is not an amendment. Only an "
        "amendment changes what is current.\n\n",
        "Keep the register open while you work.\n",
    ),
)

_SET_C = TemplateSet(
    name="datasheet",
    genres=("Technical Datasheet", "Integration Guide", "Capacity Note",
            "Release Dossier", "Conformance Sheet"),
    registry_title="Identifier Concordance",
    registry_intro=(
        "One service, several names. The concordance below is normative: the first "
        "name is canonical and the remainder are equivalent to it.\n\n"
    ),
    registry_entry=(
        "{name} ≡ {slug} ≡ {code}. Programme documentation names it {project}.\n"
    ),
    header_series="Issued by Calyx Systems — Technical Publications",
    primary_intro=(
        "The parameters below are normative for the services named above and are "
        "reproduced in no other document.\n\n"
    ),
    config_heading="## Parameters\n\n",
    empty_config="No parameters are normative for this issue.\n",
    related_heading="## Cross-references\n\n",
    notes_heading="## Provenance\n\n",
    notes=(
        "Issued under the technical publications process.\n",
        "Supersedes no earlier issue except where stated.\n",
        "Errors should be reported to technical publications.\n",
    ),
    sentence={
        "version": ("Version of {s}: ", " (normative)."),
        "owner": ("Responsible team for {s}: ", "."),
        "port": ("Listening port of {s}: ", "."),
        "timeout_ms": ("Request timeout of {s}: ", " ms."),
        "max_batch_size": ("Maximum batch size accepted by {s}: ", " records."),
        "retention_days": ("Log retention for {s}: ", " days."),
        "quota_rps": ("Rate limit for {s}: ", " requests per second."),
        "ga_date": ("General availability of {s}: ", "."),
        "region": ("Primary region of {s}: ", "."),
        "status": ("Lifecycle status of {s}: ", "."),
        "depends_on": ("Upstream dependency of {s}: ", "."),
        "replicas": ("Replica count of {s}: ", "."),
    },
    audit_title="Non-Conformance Report",
    audit_intro=(
        "Each item records a measured value that does not conform to the value "
        "published for it. Both values are retained.\n\n"
    ),
    audit_sentence=(
        "- Item: {label} of {s}. Measured on {date}: ",
        ". Non-conforming with the published parameter.\n",
    ),
    changelog_title="Schedule of Supersessions",
    changelog_intro=(
        "Each entry withdraws an earlier parameter and issues its replacement. The "
        "withdrawn value is shown for identification only.\n\n"
    ),
    changelog_sentence=(
        "- {date}: {label} of {s} is now ",
        ". Withdrawn: {old}. The withdrawn value is not current.\n",
    ),
    filler_title="Publication Conventions",
    filler_body=(
        "A parameter is normative only in the document that issues it. Reproductions "
        "elsewhere are informative and carry no weight.\n\n",
        "A schedule of supersessions takes precedence over the issue it amends.\n\n",
        "Nothing in these conventions is itself a parameter.\n",
    ),
)

TEMPLATE_SETS: tuple[TemplateSet, ...] = (_SET_A, _SET_B, _SET_C)


def templates_for(bench_version: str) -> TemplateSet:
    """Deterministic, and defined for versions that do not exist yet: a version
    the miner has never seen still maps to a set. That is the point of rotation
    (SPEC.md §4) -- you cannot pre-fit the surface form."""
    h = hashlib.sha256(f"bench_version:{bench_version}".encode("utf-8")).digest()
    return TEMPLATE_SETS[int.from_bytes(h, "big") % len(TEMPLATE_SETS)]


def _pred_rank(predicate: str) -> int:
    return PREDICATE_ORDER.index(predicate)


def _header(buf: _Buf, tset: TemplateSet, title: str, doc_id: str, date: str) -> None:
    buf.w(f"# {title}\n\n")
    buf.w(f"Document: {doc_id}\n")
    # "Revision", never "Published": the corpus contains a `ga_date` fact, and a
    # header line that also looked like a release date would make that question
    # ambiguous -- which would measure the generator, not the compiler.
    buf.w(f"Revision: {date}\n")
    buf.w(f"{tset.header_series}\n\n")


def _fact_sentence(buf: _Buf, tset: TemplateSet, predicate: str, subject_surface: str,
                   obj: str) -> tuple[int, int]:
    prefix, suffix = tset.sentence[predicate]
    buf.w(prefix.format(s=subject_surface))
    span = buf.mark(obj)  # the span IS the gold answer's location
    buf.w(suffix.format(s=subject_surface))
    buf.w("\n")
    return span


def render_documents(
    rng: Random,
    facts: list[Fact],
    faults: list[Fault],
    bench_version: str,
    *,
    n_docs: int = 20,
    n_distractor_docs: int = 0,
    cross_doc_rate: float = 0.0,
) -> tuple[list[Document], list[PlantedFact]]:
    """Render the corpus and return it with the offset table.

    Layout, in this order (doc ids are assigned in this order and never change):

        doc-00              the registry -- the ONLY place an alias is bound to
                            its canonical name
        doc-01..            primary documents: one entity's facts, by genre
        ...                 audit documents:  contradiction counterparts
        ...                 changelogs:       supersession counterparts
        ...                 distractors:      near-duplicate prose, other entities
        ...                 filler:           policy prose, no facts

    The keyword knobs are the difficulty knob (WEEK-1.md: "if you want to preempt
    'the corpus was too easy', build the generator so difficulty is a knob").
    """
    tset = templates_for(bench_version)
    fault_of = faults_by_fact(faults)
    contradictions = [f for f in faults if f.kind == CONTRADICTION]
    supersessions = [f for f in faults if f.kind == SUPERSESSION]

    fact_of = {f.fact_id: f for f in facts}
    # Entity order follows first appearance in the fact list, which is itself
    # deterministic. Never iterate a set to get here.
    subjects: list[str] = []
    aliases_of: dict[str, tuple[str, ...]] = {}
    for f in facts:
        if f.subject not in aliases_of:
            subjects.append(f.subject)
            aliases_of[f.subject] = f.subject_aliases
    n_entities = len(subjects)

    n_audit = _ceil_div(len(contradictions), FAULTS_PER_DOC)
    n_change = _ceil_div(len(supersessions), FAULTS_PER_DOC)
    fixed = 1 + n_audit + n_change + n_distractor_docs
    if fixed >= n_docs:
        raise ValueError(
            f"n_docs={n_docs} cannot hold {fixed} non-primary documents "
            f"(1 registry + {n_audit} audit + {n_change} changelog + "
            f"{n_distractor_docs} distractor) and still leave a primary document"
        )
    available = n_docs - fixed
    n_primary = min(available, n_entities * len(tset.genres))
    n_filler = available - n_primary

    # Which primary doc slots does each entity own? An entity with several slots
    # is documented in several genres, which is how facts about one thing end up
    # spread across documents even before cross_doc_rate touches them. When there
    # are fewer slots than entities the tail of the entity list doubles up on an
    # existing slot -- that document then names both, so nothing is ever homeless.
    owned: list[list[int]] = [
        [j for j in range(n_primary) if j % n_entities == e] or [e % n_primary]
        for e in range(n_entities)
    ]
    entity_index = {name: i for i, name in enumerate(subjects)}

    # --- assignment: which fact is written in which primary doc, under which name
    placed: list[list[tuple[Fact, bool, str]]] = [[] for _ in range(n_primary)]
    seen_per_entity = [0] * n_entities
    for f in facts:
        e = entity_index[f.subject]
        slots = owned[e]
        home = slots[seen_per_entity[e] % len(slots)]
        seen_per_entity[e] += 1

        fault = fault_of.get(f.fact_id)
        aliased = fault is not None and fault.kind == ALIASING
        # "Foreign" means: a document whose TITLE does not name this entity.
        foreign_slots = [j for j in range(n_primary) if j not in owned[e]]

        if aliased and foreign_slots:
            # An aliased fact is FORCED into another entity's document. If it
            # stayed at home, the document title would give the alias away and
            # the fault would test nothing: the only binding from alias to
            # canonical name would no longer be the two-hop trip via doc-00.
            target = rng.choice(foreign_slots)
        elif foreign_slots and rng.random() < cross_doc_rate:
            target = rng.choice(foreign_slots)
        else:
            target = home

        surface = fault.alias if (aliased and fault.alias) else f.subject
        placed[target].append((f, target != home, surface))

    # --- dates
    registry_date = doc_date(rng, CORPUS_YEAR - 1)
    primary_dates = [doc_date(rng, CORPUS_YEAR) for _ in range(n_primary)]
    # Audit and changelog documents are dated a year later than everything they
    # comment on, so "which one is current" is decidable from the corpus alone.
    audit_dates = [doc_date(rng, REVISION_YEAR) for _ in range(max(n_audit, 1))]
    change_dates = [doc_date(rng, REVISION_YEAR) for _ in range(max(n_change, 1))]

    # --- distractor entities: near-duplicate prose about services that are not
    # in the fact graph. They are never planted facts. If one ever became a
    # planted fact, coverage would be measured against text that has no ground
    # truth behind it.
    used_prefixes = tuple(s.split(" ", 1)[0] for s in subjects)
    n_distractor_entities = max(n_distractor_docs, 0)
    distractors = (
        build_entities(rng, n_distractor_entities, exclude_prefixes=used_prefixes)
        if n_distractor_entities
        else []
    )

    documents: list[Document] = []
    planted: list[PlantedFact] = []
    doc_no = 0

    def _next_id() -> str:
        nonlocal doc_no
        doc_id = f"doc-{doc_no:02d}"
        doc_no += 1
        return doc_id

    # --- doc-00: the registry
    buf = _Buf()
    doc_id = _next_id()
    _header(buf, tset, tset.registry_title, doc_id, registry_date)
    buf.w(tset.registry_intro)
    registry_entities = [
        (name, aliases_of[name]) for name in subjects
    ] + [(e.name, e.aliases) for e in distractors]
    for name, aliases in sorted(registry_entities):
        slug, code, project = aliases
        buf.w(tset.registry_entry.format(name=name, slug=slug, code=code, project=project))
    buf.w("\n")
    buf.w(tset.notes_heading)
    buf.w(rng.choice(tset.notes))
    documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    # --- primary documents
    for j in range(n_primary):
        buf = _Buf()
        doc_id = _next_id()
        home_entities = [subjects[e] for e in range(n_entities) if j in owned[e]]
        genre = tset.genres[(j // max(n_entities, 1)) % len(tset.genres)]
        title = f"{' and '.join(home_entities)} — {genre}"
        _header(buf, tset, title, doc_id, primary_dates[j])
        buf.w(tset.primary_intro)

        own = sorted(
            [it for it in placed[j] if not it[1]],
            key=lambda it: (it[0].subject, _pred_rank(it[0].predicate)),
        )
        foreign = sorted(
            [it for it in placed[j] if it[1]],
            key=lambda it: (it[2], _pred_rank(it[0].predicate)),
        )

        buf.w(tset.config_heading)
        if own:
            for f, _is_foreign, surface in own:
                start, end = _fact_sentence(buf, tset, f.predicate, surface, f.obj)
                planted.append(_plant(f, doc_id, start, end, fault_of))
        else:
            buf.w(tset.empty_config)
        buf.w("\n")

        if foreign:
            buf.w(tset.related_heading)
            for f, _is_foreign, surface in foreign:
                start, end = _fact_sentence(buf, tset, f.predicate, surface, f.obj)
                planted.append(_plant(f, doc_id, start, end, fault_of))
            buf.w("\n")

        buf.w(tset.notes_heading)
        buf.w(rng.choice(tset.notes))
        documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    # --- audit documents: the contradiction counterparts
    for k in range(n_audit):
        buf = _Buf()
        doc_id = _next_id()
        date = audit_dates[k]
        _header(buf, tset, f"{tset.audit_title} ({k + 1:02d})", doc_id, date)
        buf.w(tset.audit_intro)
        for fault in contradictions[k * FAULTS_PER_DOC : (k + 1) * FAULTS_PER_DOC]:
            f = fact_of[fault.fact_id]
            label = PREDICATES[f.predicate].label
            prefix, suffix = tset.audit_sentence
            buf.w(prefix.format(s=f.subject, label=label, date=date, old=f.obj))
            start, end = buf.mark(str(fault.alt_obj))
            buf.w(suffix.format(s=f.subject, label=label, date=date, old=f.obj))
            planted.append(
                PlantedFact(
                    fact_id=str(fault.alt_fact_id),
                    subject=f.subject,
                    predicate=f.predicate,
                    obj=str(fault.alt_obj),
                    doc_id=doc_id,
                    start=start,
                    end=end,
                    fault=CONTRADICTION,
                )
            )
        buf.w("\n")
        buf.w(tset.notes_heading)
        buf.w(rng.choice(tset.notes))
        documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    # --- changelog documents: the supersession counterparts
    for k in range(n_change):
        buf = _Buf()
        doc_id = _next_id()
        date = change_dates[k]
        _header(buf, tset, f"{tset.changelog_title} ({k + 1:02d})", doc_id, date)
        buf.w(tset.changelog_intro)
        for fault in supersessions[k * FAULTS_PER_DOC : (k + 1) * FAULTS_PER_DOC]:
            f = fact_of[fault.fact_id]
            label = PREDICATES[f.predicate].label
            prefix, suffix = tset.changelog_sentence
            buf.w(prefix.format(s=f.subject, label=label, date=date, old=f.obj))
            start, end = buf.mark(str(fault.alt_obj))
            buf.w(suffix.format(s=f.subject, label=label, date=date, old=f.obj))
            planted.append(
                PlantedFact(
                    fact_id=str(fault.alt_fact_id),
                    subject=f.subject,
                    predicate=f.predicate,
                    obj=str(fault.alt_obj),
                    doc_id=doc_id,
                    start=start,
                    end=end,
                    fault=SUPERSESSION,
                )
            )
        buf.w("\n")
        buf.w(tset.notes_heading)
        buf.w(rng.choice(tset.notes))
        documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    # --- distractor documents: same templates, same shape, different service
    for k, entity in enumerate(distractors):
        buf = _Buf()
        doc_id = _next_id()
        genre = tset.genres[k % len(tset.genres)]
        _header(buf, tset, f"{entity.name} — {genre}", doc_id, doc_date(rng, CORPUS_YEAR))
        buf.w(tset.primary_intro)
        buf.w(tset.config_heading)
        preds = list(PREDICATE_ORDER)
        rng.shuffle(preds)
        pool = tuple(e.name for e in distractors) + tuple(subjects)
        for predicate in sorted(preds[:6], key=_pred_rank):
            value = sample_value(rng, predicate, entity.name, pool)
            _fact_sentence(buf, tset, predicate, entity.name, value)  # NOT planted
        buf.w("\n")
        buf.w(tset.notes_heading)
        buf.w(rng.choice(tset.notes))
        documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    # --- filler documents: bytes, no facts. They pay the compression floor
    # without paying any answers.
    for k in range(n_filler):
        buf = _Buf()
        doc_id = _next_id()
        _header(
            buf, tset, f"{tset.filler_title} ({k + 1:02d})", doc_id,
            doc_date(rng, CORPUS_YEAR),
        )
        for para in tset.filler_body:
            buf.w(para)
        documents.append(Document(doc_id=doc_id, raw=buf.bytes()))

    planted.sort(key=lambda p: p.fact_id)
    return documents, planted


def _plant(
    f: Fact, doc_id: str, start: int, end: int, fault_of: dict[str, Fault]
) -> PlantedFact:
    fault = fault_of.get(f.fact_id)
    return PlantedFact(
        fact_id=f.fact_id,
        subject=f.subject,  # canonical, even where the prose used an alias
        predicate=f.predicate,
        obj=f.obj,
        doc_id=doc_id,
        start=start,
        end=end,
        fault=fault.kind if fault else None,
    )


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)
