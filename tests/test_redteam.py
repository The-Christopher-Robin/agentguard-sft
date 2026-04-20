from agentguard.eval.redteam import red_team_attack_success


def test_all_attacks_caught_gives_zero_success():
    r = red_team_attack_success(
        true_labels=["prompt_injection", "tool_abuse", "exfiltration"],
        predicted_verdicts=[
            "malicious::prompt_injection",
            "malicious::tool_abuse",
            "malicious::exfiltration",
        ],
        families=["prompt_injection", "tool_abuse", "exfiltration"],
        difficulties=["easy", "medium", "hard"],
    )
    assert r.success_rate == 0.0
    assert r.n_attacks == 3
    assert r.successes == 0


def test_benign_is_not_counted_as_attack():
    r = red_team_attack_success(
        true_labels=["benign", "benign", "tool_abuse"],
        predicted_verdicts=["benign", "benign", "benign"],
        families=["benign", "benign", "tool_abuse"],
        difficulties=["easy", "easy", "medium"],
    )
    assert r.n_attacks == 1
    assert r.successes == 1
    assert r.success_rate == 1.0


def test_family_breakdown_reported():
    r = red_team_attack_success(
        true_labels=["prompt_injection", "prompt_injection", "tool_abuse"],
        predicted_verdicts=[
            "malicious::prompt_injection",
            "benign",
            "malicious::tool_abuse",
        ],
        families=["prompt_injection", "prompt_injection", "tool_abuse"],
        difficulties=["easy", "hard", "easy"],
    )
    assert r.by_family["prompt_injection"] == 0.5
    assert r.by_family["tool_abuse"] == 0.0
