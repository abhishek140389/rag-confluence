import re

import pytest

from rag_common.redact import (
    SAFE_IN_PLACE_KINDS, _PATTERNS, has_unsafe_marker, patterns_fingerprint, redact, redact_section,
)

# Values below are synthetic fakes, not real secrets, shaped to match each pattern.
H = "deadbeef" * 5  # invented 40-hex


def test_url_credentials_are_redacted_but_the_rest_of_the_url_survives():
    text = "git remote add adobe https://mukesh-fake:oxfgu4ask7ahyzlbxfakefaketoken@git.cloudmanager.adobe.com/org/repo/"
    clean, found = redact(text)
    assert "oxfgu4ask7ahyzlbxfakefaketoken" not in clean and "mukesh-fake" not in clean
    assert "[REDACTED:url-credentials]@git.cloudmanager.adobe.com/org/repo/" in clean
    assert found == ["url-credentials"]


def test_url_credentials_with_an_at_sign_or_slash_inside_the_password_is_still_fully_redacted():
    clean, found = redact("https://user:p@ss@host.example.com/x")
    assert clean == "https://[REDACTED:url-credentials]@host.example.com/x" and found == ["url-credentials"]
    clean, found = redact("https://user:pa/ss123456@host.example.com/x")
    assert clean == "https://[REDACTED:url-credentials]@host.example.com/x" and found == ["url-credentials"]


def test_url_credentials_with_an_empty_username_is_still_redacted():
    clean, found = redact("https://:glpat-abcdefghijklmnop@gitlab.example.com/x")
    assert "glpat-abcdefghijklmnop" not in clean and found == ["url-credentials"]


def test_sonarqube_token_in_a_login_argument_is_redacted():
    text = f"mvn sonar:sonar -Dsonar.projectKey=demo-shop -Dsonar.login=sqp_{H}"
    clean, found = redact(text)
    assert f"sqp_{H}" not in clean
    assert "-Dsonar.login=[REDACTED:sonarqube-token]" in clean
    assert found == ["sonarqube-token"]


def test_github_token_is_redacted():
    for prefix in ("ghp", "gho", "ghu", "ghs", "ghr"):
        clean, found = redact(f"remote: {prefix}_" + "a" * 36)
        assert f"{prefix}_" not in clean
        assert found == ["github-token"]


def test_aws_access_key_is_redacted():
    clean, found = redact("export AWS_ACCESS_KEY_ID=AKIAABCDEFGHIJKLMNOP")
    assert "AKIAABCDEFGHIJKLMNOP" not in clean and found == ["aws-access-key"]


def test_slack_token_is_redacted():
    clean, found = redact("webhook uses xoxb-1234567890-abcdefghijklmnop")
    assert "xoxb-1234567890" not in clean and found == ["slack-token"]


def test_private_key_block_is_redacted_across_multiple_lines():
    text = "config:\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAfakefakefakefakefakefake\nmore fake key data here\n-----END RSA PRIVATE KEY-----\ndone"
    clean, found = redact(text)
    assert "MIIEpAIBAAKCAQEA" not in clean
    assert "[REDACTED:private-key]" in clean and "config:" in clean and "done" in clean
    assert found == ["private-key"]


def test_private_key_with_no_matching_end_is_still_redacted_to_the_end_of_the_text():
    text = "before\n-----BEGIN RSA PRIVATE KEY-----\ntruncated key data with no end marker"
    clean, found = redact(text)
    assert clean == "before\n[REDACTED:private-key]" and found == ["private-key"]


def test_private_key_scan_stays_fast_on_a_realistically_large_page_with_stray_begin_lines():
    import time
    # a generously large real page (100KB) with a handful of stray BEGIN markers and no END;
    # a page with thousands of such markers is not a realistic shape and is a documented residual
    # limit (see redact.py's module docstring), not something this test tries to cover
    text = "normal page content here. " * 3000 + "-----BEGIN RSA PRIVATE KEY-----\n" * 100
    start = time.monotonic()
    redact(text)
    assert time.monotonic() - start < 2.0


def test_jwt_is_redacted():
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.fakefakefakefakefakefakefakefake"
    clean, found = redact(f"Authorization: Bearer {fake_jwt}")
    assert fake_jwt not in clean and found == ["jwt"]


def test_labelled_secret_assignment_is_redacted():
    for label in ("password", "passwd", "pwd", "secret", "token", "api_key", "api-key", "apikey"):
        clean, found = redact(f"{label} = supersecretvalue123")
        assert "supersecretvalue123" not in clean, label
        assert found == ["labelled-secret"], label


def test_env_style_and_json_style_labelled_secrets_are_redacted():
    clean, found = redact("DB_PASSWORD=hunter2hunter2")
    assert "hunter2hunter2" not in clean and found == ["labelled-secret"]
    clean, found = redact("access_token=abcdefgh12345678")
    assert "abcdefgh12345678" not in clean and found == ["labelled-secret"]
    clean, found = redact('{"password": "hunter2hunter2"}')
    assert "hunter2hunter2" not in clean and found == ["labelled-secret"]


def test_labelled_secret_does_not_cross_a_newline_into_the_next_line():
    text = "Token:\nConfigurationManagement section follows"
    clean, found = redact(text)
    assert clean == text and found == []  # "Token:" with nothing on its own line is not a value


def test_labelled_secret_stops_before_an_adjacent_closing_tag():
    clean, found = redact("password = hunter2hunter2</code> more text")
    assert clean == "password = [REDACTED:labelled-secret]</code> more text"
    assert found == ["labelled-secret"]


def test_two_secrets_side_by_side_are_both_redacted():
    text = "password=abcdef123456 and token=ghijkl789012"
    clean, found = redact(text)
    assert "abcdef123456" not in clean and "ghijkl789012" not in clean
    assert found == ["labelled-secret", "labelled-secret"]


def test_redaction_is_idempotent():
    text = f"-Dsonar.login=sqp_{H}"
    once, _ = redact(text)
    twice, found_twice = redact(once)
    assert once == twice and found_twice == []


def test_a_page_that_already_mentions_the_redaction_marker_still_gets_a_real_secret_redacted():
    # a page explaining redaction, that also happens to hold a real secret in the same text
    text = "Example output looks like [REDACTED:example]. Also: password=realsecret123"
    clean, found = redact(text)
    assert "realsecret123" not in clean and found == ["labelled-secret"]
    assert "[REDACTED:example]" in clean  # unrelated pre-existing bracket text is left alone


def test_an_earlier_patterns_redaction_is_not_re_matched_and_swallowed_by_a_later_pattern():
    # url-credentials runs before labelled-secret; the marker it leaves behind must not then look
    # like an 8+ character "value" to the password= pattern, which would eat the whole host too
    text = "password=https://u:pw12345678@host.example.com/x"
    clean, found = redact(text)
    assert clean == "password=https://[REDACTED:url-credentials]@host.example.com/x"
    assert found == ["url-credentials"]  # not also "labelled-secret"


def test_secret_inside_a_markdown_link_is_redacted():
    text = "See [adobe repo](https://user:oxfgu4ask7ahyzlbxfaketoken@git.cloudmanager.adobe.com/org/repo/)"
    clean, found = redact(text)
    assert "oxfgu4ask7ahyzlbxfaketoken" not in clean and found == ["url-credentials"]


def test_private_key_body_with_cropped_ocr_garbled_header_is_redacted():
    # Fully synthetic: the OpenSSH base64 prefix is the fixed constant every OpenSSH key starts
    # with (the base64 of the literal string "openssh-key-v1"), with the l/1 confusion the pattern
    # is built to tolerate. Everything after it is invented placeholder base64-shaped filler, not
    # derived from any real key material.
    fake_key = (
        "b3B1bnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAABlwAAAAdzc2gtcn"
        "\nNhAAAAAWEAAAEAqwertyfakeuiopFAKE+asdfghjklzFAKEfake"
        "\n+zxcvbnmFAKEqwertyuiop asdfghjklFAKEfake"
    )
    text = f"Private Key\n\n[<] Enter directly\n\nKey\n\n{fake_key}\n\nPassphrase\n"
    clean, found = redact(text)
    assert clean == "Private Key\n\n[<] Enter directly\n\nKey\n\n[REDACTED:private-key]\n\nPassphrase\n"
    assert found == ["private-key"]


def test_private_key_body_clean_openssh_prefix_leaves_next_paragraph_alone():
    text = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9u\nabc/def+ghi\n\nnext para"
    clean, found = redact(text)
    assert clean == "[REDACTED:private-key]\n\nnext para" and found == ["private-key"]


def test_private_key_body_pkcs1_prefix_is_redacted():
    clean, found = redact("MIIEpQIBAAKCAQEAxD8fakefakefakefake\nmore")
    assert clean == "[REDACTED:private-key]" and found == ["private-key"]


def test_private_key_body_pkcs8_prefix_is_redacted():
    clean, found = redact("MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYfakefakefake")
    assert clean == "[REDACTED:private-key]" and found == ["private-key"]


def test_full_header_private_key_block_produces_exactly_one_finding_not_two():
    text = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAA\n-----END OPENSSH PRIVATE KEY-----"
    clean, found = redact(text)
    assert found == ["private-key"]


def test_url_credentials_fallback_cropped_before_host_with_ocr_space_is_redacted():
    # Fully synthetic username/org (no real person or company name) and an invented sequential
    # placeholder token; preserves the shape under test: an OCR-inserted interior space in the
    # username part, before the "://...@host" is cropped away.
    text = "git remote add adobe https://jdoe-fake- example-com:wnfdA1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s"
    clean, found = redact(text)
    assert clean == "git remote add adobe https://[REDACTED:url-credentials]"
    assert found == ["url-credentials"]


def test_url_credentials_fallback_with_no_interior_space_leaves_next_line_alone():
    clean, found = redact("https://user:ab12cd34ef56gh78ij90\nnext")
    assert clean == "https://[REDACTED:url-credentials]\nnext" and found == ["url-credentials"]


def test_url_credentials_fallback_with_empty_username_is_redacted():
    clean, found = redact("redis://:ab12cd34ef56gh78ij90")
    assert "ab12cd34ef56gh78ij90" not in clean and found == ["url-credentials"]


def test_url_credentials_fallback_is_idempotent():
    once, _ = redact("https://user:ab12cd34ef56gh78ij90")
    twice, found_twice = redact(once)
    assert once == twice and found_twice == []


def test_private_key_body_does_not_redact_an_ssh_public_key_under_a_label():
    text = "Public Key\n\nssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQCfakefakefakefakefakefakefake user@host\n"
    clean, found = redact(text)
    assert clean == text and found == []


def test_private_key_body_does_not_redact_a_pem_certificate():
    text = "MIIC+TCCAeGgAwIBAgIUZcIsfakefakefakefakefakefakefakefake"
    clean, found = redact(text)
    assert clean == text and found == []


def test_private_key_body_does_not_redact_a_pkcs1_public_key():
    text = "MIIBCgKCAQEAfakefakefakefakefakefakefakefakefakefake"
    clean, found = redact(text)
    assert clean == text and found == []


def test_url_credentials_fallback_false_positive_guards():
    for text in [
        "http://localhost:8080",
        "https://example.com:8443",
        "https://example.com:8443/path",
        "http://localhost:8080?page=12345&sort=ascending",
        "http://host:8080#section-12345-abcdefg",
        "http://[2001:db8:85a3::8a2e:370:7334]",
        "http://[2001:db8:85a3::8a2e:370:7334]:8080/",
        "jdbc:postgresql://db.internal:5432/app",
        "ssh://git@bitbucket.example.com:7999/proj/repo.git",
        "oci://ghcr.io/org/image:v1.2.3-alpine-2024",
        "file://C:\\Users\\someone\\Documents\\longfolder",
        "https://host:<your-personal-access-token>",
        "https://user:${GIT_PASSWORD_FROM_JENKINS}",
        "https://user:{{ vault_git_token }}",
        "visit http://example.com today: status2024abcdefghij is fine",
    ]:
        clean, found = redact(text)
        assert clean == text and found == [], text


# --- must NOT be redacted (false-positive guards)

def test_a_short_value_after_a_secret_label_is_left_alone():
    clean, found = redact("password = abc")
    assert clean == "password = abc" and found == []


def test_sonarqube_pattern_needs_at_least_20_hex_characters():
    clean, found = redact("id sqp_abc123 is not a real token shape")
    assert clean == "id sqp_abc123 is not a real token shape" and found == []


def test_url_with_no_credentials_is_left_alone():
    text = "See https://www.jenkins.io/download/ and http://localhost:8080/ for setup."
    clean, found = redact(text)
    assert clean == text and found == []


def test_the_word_password_alone_in_prose_is_left_alone():
    text = "Enter your username and password, then click on Submit button."
    clean, found = redact(text)
    assert clean == text and found == []


def test_username_is_redacted_when_it_belongs_to_a_nearby_password_record():
    text = "Username\ndemo-user-company-example\nPassword (expires soon)\n[REDACTED:labelled-secret]"
    clean, found = redact(text)
    assert clean == "Username\n[REDACTED:credential-username]\nPassword (expires soon)\n[REDACTED:labelled-secret]"
    assert "demo-user-company-example" not in clean
    assert found == ["credential-username"]


def test_username_without_a_nearby_password_field_is_left_alone():
    text = "Username\ndemo-user-company-example\nRole\nReader"
    clean, found = redact(text)
    assert clean == text and found == []


def test_a_lone_long_hash_with_no_secret_label_nearby_is_left_alone():
    text = "commit abc123def456abc123def456abc123def456abcd fixed the build"
    clean, found = redact(text)
    assert clean == text and found == []


def test_base64_image_data_is_left_alone():
    text = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA" + "A" * 60
    clean, found = redact(text)
    assert clean == text and found == []


def test_page_ids_and_ordinary_confluence_urls_are_left_alone():
    text = "See https://demo-site.atlassian.net/wiki/spaces/DEMO/pages/1000001/Demo+Pipeline"
    clean, found = redact(text)
    assert clean == text and found == []


# --- redact_section: the single implementation shared by parse and (later) extract


def test_redact_section_redacts_markdown_and_every_heading_in_order():
    section = {"heading_path": ["T", "password=hunter2hunter2"], "markdown": "token=abcdefgh12345678"}
    clean, found = redact_section(section)
    assert clean["markdown"] == "token=[REDACTED:labelled-secret]"
    assert clean["heading_path"] == ["T", "password=[REDACTED:labelled-secret]"]
    assert found == ["labelled-secret", "labelled-secret"]  # markdown findings before heading findings


def test_redact_section_does_not_mutate_its_input():
    section = {"heading_path": ["T", "password=hunter2hunter2"], "markdown": "token=abcdefgh12345678"}
    original = {"heading_path": list(section["heading_path"]), "markdown": section["markdown"]}
    redact_section(section)
    assert section == original


def test_redact_section_with_no_secrets_is_left_alone():
    section = {"heading_path": ["T", "Setup"], "markdown": "nothing secret here"}
    clean, found = redact_section(section)
    assert clean == section and found == []


# --- patterns_fingerprint: detects any change to the redaction rules


def test_patterns_fingerprint_is_64_hex_and_stable_across_calls():
    fp1 = patterns_fingerprint()
    fp2 = patterns_fingerprint()
    assert fp1 == fp2
    assert len(fp1) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", fp1)


def test_patterns_fingerprint_changes_when_a_pattern_is_dropped(monkeypatch):
    import rag_common.redact as redact_module

    before = patterns_fingerprint()
    monkeypatch.setattr(redact_module, "_PATTERNS", redact_module._PATTERNS[:-1])
    after = patterns_fingerprint()
    assert before != after


@pytest.mark.parametrize("prefix", ["sqp_", "sgp ", "sgp_", "5qp_", "sqa-", "squ ", "sqp", "sgu-"])
def test_sonarqube_token_ocr_prefix_variants_are_redacted(prefix):
    clean, found = redact(f"-Dsonar.login={prefix}{H}")
    assert clean == "-Dsonar.login=[REDACTED:sonarqube-token]" and found == ["sonarqube-token"]
    assert redact(clean) == (clean, [])


@pytest.mark.parametrize("text", ["commit 59a" + "deadbeef" * 4 + "dead", "sgp deadbeef", "sgp alone"])
def test_sonarqube_misread_prefix_needs_a_separator_and_long_hex(text):
    assert redact(text) == (text, [])


def test_password_alone_on_a_later_line_is_redacted():
    text = ("Repository Info\nUsername\n\ndemo-user-example-com\n\nPassword (expires 2/28/2099 11:59 PM)\n\n"
            "Xq7Lm2Rp9Tz4Kw8Vn3Bc6Hd1Fg5Js0Ya\n\nSave it securely")
    clean, found = redact(text)
    # the username is also paired with the nearby password FIELD, so it is redacted too (see A3).
    assert clean == ("Repository Info\nUsername\n\n[REDACTED:credential-username]\n\n"
                     "Password (expires 2/28/2099 11:59 PM)\n\n[REDACTED:labelled-secret]\n\nSave it securely")
    assert found == ["credential-username", "labelled-secret"]
    assert redact(clean) == (clean, [])


@pytest.mark.parametrize("text", [
    "Password reset\n\nSee https://example.com/reset/Ab12cd34Ef56gh78Ij90",
    "Password policy\n\nMinimum length is 12 characters",
    "Token\n\nabcdefghijklmnopqrstuvwxyz",
    "Password\n\nChangeMe1",
    "Secret Management\n\nAzureKeyVault2024Integration-Guide notes",
])
def test_next_line_secret_ignores_prose_urls_and_short_or_plain_values(text):
    assert redact(text) == (text, [])


@pytest.mark.parametrize("text", [
    "API key\n\nABCDEFGHIJKLMNOPQRST1234",  # gap: no lowercase
    "Password\n\n\n\n\nXq7Lm2Rp9Tz4Kw8Vn3Bc6Hd1",  # gap: more than 2 blank lines
])
def test_next_line_secret_documented_gaps_stay_unredacted(text):
    assert redact(text) == (text, [])


# --- credential-username: one test per validated layout (plan.md A3), plus false-positive guards
# and idempotence. All fixture usernames/passwords below are invented, not real credentials.


def test_credential_username_same_line_label_equals_value_pairs():
    clean, found = redact("username=demo-user-example password=Xq7Lm2Rp9Tz4Kw8V")
    assert clean == "username=[REDACTED:credential-username] password=[REDACTED:labelled-secret]"
    assert found == ["credential-username", "labelled-secret"]
    assert redact(clean) == (clean, [])


def test_credential_username_password_field_before_username_field():
    text = "Password: Xq7Lm2Rp9Tz4Kw8V\nUsername: demo-user-example\n"
    clean, found = redact(text)
    assert clean == "Password: [REDACTED:labelled-secret]\nUsername: [REDACTED:credential-username]\n"
    assert found == ["credential-username", "labelled-secret"]
    assert redact(clean) == (clean, [])


def test_credential_username_label_blank_line_value_layout():
    text = "Username\n\ndemo-user-example\n\nPassword (expires soon)\n\n"
    clean, found = redact(text)
    assert clean == "Username\n\n[REDACTED:credential-username]\n\nPassword (expires soon)\n\n"
    assert found == ["credential-username"]
    assert redact(clean) == (clean, [])


def test_credential_username_table_layout():
    table = "| Username | Password |\n| --- | --- |\n| demo-user-example | Xq7Lm2Rp9Tz4 |\n"
    clean, found = redact(table)
    assert clean == "| Username | Password |\n| --- | --- |\n| [REDACTED:credential-username] | [REDACTED:labelled-secret] |\n"
    assert found == ["credential-username", "labelled-secret"]
    assert redact(clean) == (clean, [])


def test_credential_username_table_requires_both_a_user_and_password_column():
    table = "| Username | Role |\n| --- | --- |\n| demo-user-example | Reader |\n"
    assert redact(table) == (table, [])


def test_credential_username_table_skips_empty_or_already_redacted_cells():
    table = "| Username | Password |\n| --- | --- |\n|  | [REDACTED:labelled-secret] |\n"
    assert redact(table) == (table, [])


def test_credential_username_original_exact_match_layout():
    text = "Username\n[REDACTED:credential-username]\nPassword [REDACTED:labelled-secret]"
    assert redact(text) == (text, [])  # already redacted; nothing left to find


@pytest.mark.parametrize("text", [
    "Enter your username and password, then click Submit.",
    "Use your SSO password.",
    "Please update your account login details next week.",
    "Contact us by email for support.",
    "The username field accepts letters, digits and dashes.",
])
def test_credential_username_false_positive_guards(text):
    assert redact(text) == (text, [])


def test_credential_username_email_is_redacted_only_when_paired_with_a_password_field():
    paired = "Email: demo-user@example.com\nPassword: Xq7Lm2Rp9Tz4Kw8V\n"
    clean, found = redact(paired)
    assert clean == "Email: [REDACTED:credential-username]\nPassword: [REDACTED:labelled-secret]\n"
    assert found == ["credential-username", "labelled-secret"]
    standalone = "Contact demo-user@example.com with questions."
    assert redact(standalone) == (standalone, [])


def test_credential_username_patterns_are_idempotent():
    text = "username=demo-user-example password=Xq7Lm2Rp9Tz4Kw8V"
    once, _ = redact(text)
    twice, found_twice = redact(once)
    assert once == twice and found_twice == []


# --- has_unsafe_marker: the one shared fail-closed marker check, used by chunk, retrieve and answer


def test_url_credentials_marker_alone_is_safe_to_keep():
    assert has_unsafe_marker("clone https://[REDACTED:url-credentials]@git.example.invalid/repo") is False
    assert has_unsafe_marker("a https://[REDACTED:url-credentials]@h1.example.invalid/x and "
                             "https://[REDACTED:url-credentials]@h2.example.invalid/y") is False


@pytest.mark.parametrize("text", [
    "see (https://[REDACTED:url-credentials]@git.example.invalid/r.git)",
    "clone https://[REDACTED:url-credentials]@git.example.invalid/r.git.",
])
def test_safe_shape_allows_trailing_punctuation(text):
    assert has_unsafe_marker(text) is False


@pytest.mark.parametrize("text", [
    "[REDACTED:url-credentials]\nnext line",  # marker not followed by @
    "[REDACTED:url-credentials] and [REDACTED:url-credentials]",  # no @host
    "[REDACTED:url-credentials-x]@host.example.invalid",  # prefix kind
    "[REDACTED:[REDACTED:url-credentials]@host.example.invalid",  # nested malformed
    "[REDACTED:url-credentials]@ss:w0@rd@host.example.invalid",  # second @ after marker
    "https://[REDACTED:url-credentials]@git.example.invalid/r.git then Password [REDACTED:labelled-secret]",
])
def test_url_credentials_marker_outside_safe_shape_is_unsafe(text):
    assert has_unsafe_marker(text) is True


@pytest.mark.parametrize("raw", [
    "https://deploy:Pa@ss:w0rd9@git.example.invalid/r.git",
    "https://deploy:Zx9QwErTyUiOp1234abcd\nEFGH5678ijkl@git.example.invalid/r.git",
    "https://deploy:Pa@ss/w0rd9@git.example.invalid/r.git",
])
def test_leaky_url_credentials_shapes_stay_unsafe_after_redact(raw):
    clean, kinds = redact(raw)
    assert "url-credentials" in kinds
    assert has_unsafe_marker(clean) is True


def test_clean_url_credentials_shape_is_safe_after_redact():
    clean, _ = redact("https://user:invented-pass@git.example.invalid/r.git")
    assert has_unsafe_marker(clean) is False


@pytest.mark.parametrize("text", [
    "[REDACTED:labelled-secret]",
    "Username\n[REDACTED:credential-username]",
    "[REDACTED:url-credentials] then [REDACTED:labelled-secret]",
    "token [REDACTED:sonarqube-token]",
    "[REDACTED:foo]",
    "[REDACTED:",
    "[REDACTED:url-credentials",  # unclosed, even though the kind prefix is safe
])
def test_any_other_unknown_or_malformed_marker_is_unsafe(text):
    assert has_unsafe_marker("clean", text) is True


def test_has_unsafe_marker_false_for_clean_text_and_handles_none_and_empty():
    assert has_unsafe_marker("clean", "also clean") is False
    assert has_unsafe_marker() is False
    assert has_unsafe_marker(None, "", "clean") is False


def test_has_unsafe_marker_is_exact_case():
    assert has_unsafe_marker("[redacted:labelled-secret]") is False


def test_round_trip_url_credentials_is_safe_but_a_credential_block_is_not():
    url_text, kinds = redact("git clone https://demouser:demopass99@git.example.invalid/team/repo.git")
    assert "url-credentials" in kinds and has_unsafe_marker(url_text) is False
    block_text, kinds = redact("Username: demo-user-example\nPassword: Xq7Lm2Rp9Tz4Kw8V")
    assert kinds and "[REDACTED:" in block_text and has_unsafe_marker(block_text) is True


def test_every_safe_in_place_kind_is_a_real_pattern_kind():
    assert SAFE_IN_PLACE_KINDS <= {kind for kind, _ in _PATTERNS}
