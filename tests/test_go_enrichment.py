"""Unit tests for the pure helpers in go_enrichment.py (synthetic data only; no
.tdReport, GO files or network needed)."""
import pandas as pd
import pytest

from go_enrichment import (discordant_fisher, membrane_summary, parse_topology,
                           protein_sets, propagate_to_term)


def test_protein_sets_split_multi_accession_proteoforms():
    long = pd.DataFrame({"Condition": ["MCW", "MCW", "Bead"],
                         "Accession": ["P1,P2", "P3", "P1"]})

    sets = protein_sets(long, "Condition")

    assert sets == {"MCW": {"P1", "P2", "P3"}, "Bead": {"P1"}}


def test_protein_sets_ignore_missing_accessions():
    long = pd.DataFrame({"Condition": ["MCW", "MCW"], "Accession": ["P1", None]})

    sets = protein_sets(long, "Condition")

    assert sets == {"MCW": {"P1"}}


def test_propagate_to_term_uses_ancestors():
    # P1 annotated directly to the target, P2 to a child of it, P3 elsewhere
    assoc = {"P1": {"GO:T"}, "P2": {"GO:CHILD"}, "P3": {"GO:OTHER"}}
    ancestors = {"GO:CHILD": {"GO:T"}, "GO:OTHER": set(), "GO:T": set()}

    members = propagate_to_term(assoc, ancestors, "GO:T")

    assert members == {"P1", "P2"}


def test_discordant_fisher_counts_only_method_specific_proteins():
    ref = {"A", "B", "C", "SHARED"}          # reference-only: A B C
    other = {"X", "Y", "SHARED"}              # other-only:     X Y
    annotated = {"X", "Y", "SHARED"}          # both other-only proteins annotated

    res = discordant_fisher(ref, other, annotated)

    assert res["other_only"] == 2 and res["other_only_annot"] == 2
    assert res["ref_only"] == 3 and res["ref_only_annot"] == 0
    assert res["fisher_p"] == pytest.approx(0.1)   # 1 / C(5,2)


def test_parse_topology_counts_transmembrane_segments_and_stamps_the_date():
    tsv = ("Entry\tTransmembrane\n"
           "P1\tTRANSMEM 5..25; /note=\"Helical\"; TRANSMEM 40..60; /note=\"Helical\"\n"
           "P2\t\n")

    out = parse_topology(tsv, fetched_on="2026-01-02")

    assert out["Accession"].tolist() == ["P1", "P2"]
    assert out["NumTransmembrane"].tolist() == [2, 0]
    assert out["FetchedOn"].tolist() == ["2026-01-02", "2026-01-02"]


def test_parse_topology_rejects_an_unexpected_response_schema():
    with pytest.raises(SystemExit, match="Transmembrane"):
        parse_topology("Entry\tSomethingElse\nP1\tx\n", fetched_on="2026-01-02")


def test_membrane_summary_reports_fractions_and_tests_only_bead_conditions():
    sets = {"MCW": {"A", "B", "C", "S"}, "Bead": {"X", "Y", "S"}}
    members = {"membrane": {"A", "X", "S"}, "transmembrane": {"X", "Y"}}

    out = membrane_summary(sets, ["MCW", "Bead"], members).set_index("Condition")

    assert out.loc["MCW", "pct_membrane"] == pytest.approx(50.0)
    assert out.loc["Bead", "pct_transmembrane"] == pytest.approx(66.67)
    assert out.loc["MCW", "transmembrane_fisher_p"] != out.loc["MCW", "transmembrane_fisher_p"]
    assert out.loc["Bead", "transmembrane_fisher_p"] == pytest.approx(0.1)
    assert out.loc["Bead", "transmembrane_fisher_p_BH"] == pytest.approx(0.1)
    assert out.loc["MCW", "transmembrane_fisher_p_BH"] != out.loc["MCW", "transmembrane_fisher_p_BH"]


def test_discordant_fisher_with_no_discordant_proteins_is_nan():
    same = {"A", "B"}

    res = discordant_fisher(same, same, {"A"})

    assert res["other_only"] == 0 and res["ref_only"] == 0
    assert res["fisher_p"] != res["fisher_p"]   # NaN


class FakeResponse:
    """Minimal stand-in for the urlopen context manager."""
    def __init__(self, text):
        self.text = text

    def read(self):
        return self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_topology_caches_accessions_uniprot_returns_no_entry_for(
        tmp_path, monkeypatch):
    """An obsolete / merged accession is never in the response, so unless it is
    cached too, every later run goes back to the network and fails offline."""
    import urllib.request

    import go_enrichment

    monkeypatch.setattr(go_enrichment, "GO_DIR", tmp_path)
    monkeypatch.setattr(go_enrichment, "TOPOLOGY_CACHE",
                        tmp_path / "uniprot_topology.tsv")
    requests = []

    def fake_urlopen(url, timeout=None):
        requests.append(url)
        return FakeResponse("Entry\tTransmembrane\nP11111\tTRANSMEM 5..25\n")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    first = go_enrichment.fetch_topology({"P11111", "Q99999"}).set_index("Accession")

    assert len(requests) == 1
    assert first.loc["P11111", "NumTransmembrane"] == 1
    assert first.loc["Q99999", "NumTransmembrane"] == 0   # cached, not transmembrane

    second = go_enrichment.fetch_topology({"P11111", "Q99999"}).set_index("Accession")

    assert len(requests) == 1                             # served from the cache
    assert sorted(second.index) == ["P11111", "Q99999"]
