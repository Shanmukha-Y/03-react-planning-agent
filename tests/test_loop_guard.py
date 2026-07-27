from react_agent.loop_guard import LoopGuard, action_hash, normalize_input


def test_normalize_input_collapses_whitespace_and_case():
    assert normalize_input("  Paris   Population  ") == "paris population"
    assert normalize_input("paris population") == "paris population"


def test_action_hash_is_stable_for_equivalent_inputs():
    a = action_hash("web_search", "  Paris Population  ")
    b = action_hash("web_search", "paris population")
    assert a == b


def test_action_hash_differs_for_different_tool_or_input():
    base = action_hash("web_search", "paris population")
    assert action_hash("web_search", "texas population") != base
    assert action_hash("calculator", "paris population") != base


def test_first_action_is_never_flagged():
    guard = LoopGuard()
    verdict = guard.check_action("web_search", "paris population")
    assert verdict.repeat_count == 1
    assert not verdict.should_warn
    assert not verdict.should_abort


def test_second_identical_action_warns_but_does_not_abort():
    guard = LoopGuard()
    guard.check_action("web_search", "paris population")
    verdict = guard.check_action("web_search", "paris population")
    assert verdict.repeat_count == 2
    assert verdict.should_warn
    assert not verdict.should_abort
    assert verdict.message is not None


def test_third_identical_action_forces_abort_not_warn():
    guard = LoopGuard()
    guard.check_action("web_search", "paris population")
    guard.check_action("web_search", "paris population")
    verdict = guard.check_action("web_search", "paris population")
    assert verdict.repeat_count == 3
    assert verdict.should_abort
    assert not verdict.should_warn  # abort supersedes warn, doesn't double-fire


def test_abort_stays_true_beyond_threshold():
    guard = LoopGuard()
    for _ in range(5):
        verdict = guard.check_action("web_search", "paris population")
    assert verdict.repeat_count == 5
    assert verdict.should_abort


def test_all_distinct_actions_never_trigger_repeat_guard():
    guard = LoopGuard()
    for query in ["a", "b", "c", "d", "e"]:
        verdict = guard.check_action("web_search", query)
        assert not verdict.should_warn
        assert not verdict.should_abort


def test_repeat_guard_counts_non_consecutive_repeats_too():
    # By design the guard tracks total occurrences per action hash, not
    # just immediate back-to-back repeats — an agent cycling A, B, A, B is
    # just as stuck as one repeating A, A, A, and should be caught too.
    guard = LoopGuard()
    verdicts = [guard.check_action("web_search", q) for q in ["a", "b", "a", "b"]]
    assert [v.repeat_count for v in verdicts] == [1, 1, 2, 2]
    assert verdicts[2].should_warn and verdicts[3].should_warn


def test_stale_observation_detection():
    guard = LoopGuard()
    assert guard.check_observation("no results found") is None
    # Second identical observation in a row triggers the nudge (default
    # stale_observation_warn_at == 2).
    nudge = guard.check_observation("no results found")
    assert nudge is not None
    assert guard.stale_observation_count == 2


def test_stale_observation_counter_resets_on_new_observation():
    guard = LoopGuard()
    guard.check_observation("result A")
    guard.check_observation("result A")
    assert guard.stale_observation_count == 2
    guard.check_observation("result B")
    assert guard.stale_observation_count == 1


def test_stale_observation_case_and_whitespace_insensitive():
    guard = LoopGuard()
    guard.check_observation("No Results Found")
    nudge = guard.check_observation("no   results   found")
    assert nudge is not None
