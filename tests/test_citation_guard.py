# SPDX-License-Identifier: Apache-2.0
from grounded_compliance.citation_guard import REMOVED, check, extract_ids, mask, redact

RESULTS = ['{"matches":[{"id":"ASVS-5.0.0:V6.2.1"},{"id":"PCI-DSS-4.0.1:8.3.6"},{"id":"PRIVACY:US-CA:BREACH_NOTIFY"}]}']


def test_grounded_ids_pass():
    answer = ("Use ASVS-5.0.0:V6.2.1 and PCI-DSS-4.0.1:8.3.6. California: PRIVACY:US-CA:BREACH_NOTIFY.\n"
              "| ASVS-5.0.0:V6.2.1 | `PCI-DSS-4.0.1:8.3.6` |")
    r = check(answer, RESULTS)
    assert r["passed"] and r["cited"] == ["ASVS-5.0.0:V6.2.1", "PCI-DSS-4.0.1:8.3.6", "PRIVACY:US-CA:BREACH_NOTIFY"]


def test_altered_and_invented_ids_are_caught():
    for bad in ["ASVS-5.0.0:V6.2.10", "ASVS-5.0.0:V6.2", "PCI-DSS-4.0.1:8.3.6.1", "PCI-DSS-4.0.1:8.3",
                "PRIVACY:US-CA:DSAR", "PRIVACY:US-CA", "PCI-DSS-4.0.1:A3.2.1"]:
        r = check(f"See {bad}.", RESULTS)
        assert r["ungrounded"] == [bad], bad


def test_wrong_case_or_version_cannot_slip_past():
    for bad in ["asvs-5.0.0:v6.2.1", "ASVS-4.0.3:V2.1.1", "PCI-DSS-4.0:8.3.6", "pci-dss-4.0.1:8.3.6"]:
        assert check(f"Cite {bad} here", RESULTS)["ungrounded"] == [bad], bad


def test_errors_do_not_ground_ids():
    error = "Error executing tool get_asvs_requirement: No ASVS 5.0.0 requirement 'ASVS-5.0.0:V99.1.1'."
    assert not check("ASVS-5.0.0:V99.1.1 says...", [])["passed"]
    assert extract_ids(error) == ["ASVS-5.0.0:V99.1.1"]  # callers pass only successful results to check()


def test_sentence_punctuation_is_not_part_of_an_id():
    assert extract_ids("Covered by ASVS-5.0.0:V6.2.1. Also PCI-DSS-4.0.1:8.3.6, done") == [
        "ASVS-5.0.0:V6.2.1", "PCI-DSS-4.0.1:8.3.6"]
    assert extract_ids("privacy:english text") == []


def test_redact_removes_only_ungrounded_ids():
    answer = "ASVS-5.0.0:V6.2.1 and ASVS-5.0.0:V6.2 apply."
    r = check(answer, RESULTS)
    assert redact(answer, r["ungrounded"]) == f"ASVS-5.0.0:V6.2.1 and {REMOVED} apply."


def test_no_ids_means_nothing_to_block():
    assert check("The scan found no violation of the rules it checks.", [])["passed"]


def test_mask_hides_card_numbers_and_known_secret_formats():
    masked = mask('card = "4111111111111111"\ntoken = "ghp_' + "a" * 36 + '"\norder = "1234567890123"')
    assert "4111111111111111" not in masked and "411111******1111" in masked
    assert "a" * 36 not in masked
    assert "1234567890123" in masked  # not Luhn-valid: an order number, not a card
