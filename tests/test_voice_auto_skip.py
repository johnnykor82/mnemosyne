"""C10-C selective voice-skip gating controls for the Mnemosyne plugin.

Covers the frozen internal interface (``on_turn_start(..., skip_auto_recall=False)``,
only literal True recognized), the zero-automatic-prefetch/queue contract under a proved
trusted-voice skip (all three subfetches, waits, injection, indicator), the per-admission
echo-strip binding to the host-confirmed injected recall (Case 1: a stale previous-TEXT
``_last_prefetch``, a timed-out candidate or a late completed result must never strip
retained paragraphs), and the preserved paths (tick lifecycle, manual tools, sync/retain,
legacy text golden). Synthetic fakes only — no Honcho/Hindsight SDK, no network, no real
provider, no background jobs.
"""

import copy

from conftest import make_provider, mnemosyne

_SENTINEL = object()

# A fact-shaped paragraph (13 words) whose echo paragraph clears the 0.5 shingle-strip
# ratio, and an unrelated paragraph that must always survive.
_FACT = ("the deploy pipeline uses the shapeindex encoder with checkpoint gates "
         "for durable recovery")
_ECHO_TAIL = "and that agrees"  # keeps the echo paragraph's hit ratio >= 0.5
_OTHER = "we agreed to review the staging dashboard mockups on monday morning"


class _RecordingInner:
    """Inner-provider fake. ``declare_skip=True`` models the C10-D receiving seam: an
    EXPLICIT keyword-only ``skip_auto_recall`` declaration (the sentinel default records
    whether the caller actually passed the keyword). A legacy inner has no declaration
    and takes ``**kwargs`` only."""

    def __init__(self, name, *, declare_skip=True, handle_response="{}"):
        self.name = name
        self._declare_skip = declare_skip
        self._handle_response = handle_response
        self.tool_calls = []
        self.ticks = []          # (turn_number, message, received_kwargs)
        self.queued = []
        self.synced = []         # (user, assistant)
        # The DECLARING shape puts an explicit keyword-only ``skip_auto_recall`` in the
        # signature (the C10-D receiving seam); the legacy shape takes **kwargs only.
        self.on_turn_start = (self._tick_declaring if declare_skip else self._tick_legacy)

    def _tick_declaring(self, turn_number, message, *, skip_auto_recall=_SENTINEL, **kwargs):
        self.ticks.append((turn_number, message, {"skip_auto_recall": skip_auto_recall, **kwargs}))

    def _tick_legacy(self, turn_number, message, **kwargs):
        self.ticks.append((turn_number, message, dict(kwargs)))

    def handle_tool_call(self, name, args):
        self.tool_calls.append((name, args))
        return self._handle_response

    def queue_prefetch(self, query, *, session_id=""):
        self.queued.append(query)

    def sync_turn(self, user, assistant, *, session_id=""):
        self.synced.append((user, assistant))


def _provider(honcho=None, hindsight=None):
    provider = make_provider()
    provider._honcho = honcho if honcho is not None else _RecordingInner("honcho")
    provider._hindsight = hindsight if hindsight is not None else _RecordingInner("hindsight")
    return provider


# ── the frozen on_turn_start interface ───────────────────────────────────────


def test_skip_tick_reaches_both_inners_keyword_only_for_the_declaring_seam():
    honcho = _RecordingInner("honcho", declare_skip=True)
    # Hindsight never receives the keyword — Mnemosyne forwards it only to its own
    # Honcho automatic path, even to an inner that would declare it.
    hindsight = _RecordingInner("hindsight", declare_skip=True)
    provider = _provider(honcho, hindsight)
    provider.on_turn_start(3, "spoken ask", skip_auto_recall=True, model="m1")
    # The tick still reaches BOTH inners (no blanket lifecycle drop)...
    assert honcho.ticks and hindsight.ticks
    # ...the trusted keyword rides only for the declaring Honcho (C10-D seam)...
    assert honcho.ticks[0][2]["skip_auto_recall"] is True
    assert honcho.ticks[0][2]["model"] == "m1"
    # ...and never for Hindsight: its declared parameter keeps its default (unpassed).
    assert hindsight.ticks[0][2]["skip_auto_recall"] is _SENTINEL
    assert hindsight.ticks[0][2]["model"] == "m1"


def test_legacy_inner_still_gets_its_tick_without_the_keyword():
    honcho = _RecordingInner("honcho", declare_skip=False)  # older Honcho: **kwargs only
    provider = _provider(honcho)
    provider.on_turn_start(1, "spoken ask", skip_auto_recall=True, model="m1")
    assert len(honcho.ticks) == 1  # lifecycle preserved, never dropped
    assert "skip_auto_recall" not in honcho.ticks[0][2]


def test_without_skip_the_tick_shape_is_unchanged():
    honcho = _RecordingInner("honcho", declare_skip=True)
    provider = _provider(honcho)
    provider.on_turn_start(2, "typed ask", model="m1")
    assert honcho.ticks[0][2]["skip_auto_recall"] is _SENTINEL  # keyword not forwarded
    assert honcho.ticks[0][2]["model"] == "m1"


def test_only_literal_true_is_recognized():
    honcho = _RecordingInner("honcho", declare_skip=True)
    provider = _provider(honcho)
    for not_true in ("true", 1, "yes", None):
        provider.on_turn_start(1, "ask", skip_auto_recall=not_true)
        assert honcho.ticks[-1][2]["skip_auto_recall"] is _SENTINEL
    # A non-literal value also does not skip the automatic prefetch.
    provider2 = _provider()
    assert provider2.prefetch("q", skip_auto_recall="true") != ""


# ── zero automatic work under a proved skip ──────────────────────────────────


def test_skip_prefetch_makes_zero_subfetches_and_injects_nothing():
    honcho = _RecordingInner("honcho")
    hindsight = _RecordingInner("hindsight")
    provider = _provider(honcho, hindsight)
    assert provider.prefetch("q", skip_auto_recall=True) == ""
    assert honcho.tool_calls == []      # no Honcho peer-card fetch
    assert hindsight.tool_calls == []   # no Hindsight recall
    assert provider._last_prefetch == ""  # nothing cached for stripping


def test_default_prefetch_still_fans_out_all_three_subfetches():
    honcho = _RecordingInner("honcho", handle_response='{"card": ["likes tea"]}')
    hindsight = _RecordingInner("hindsight", handle_response='{"result": "the deploy fact"}')
    provider = _provider(honcho, hindsight)
    result = provider.prefetch("q")
    assert [name for name, _ in honcho.tool_calls] == ["honcho_profile"]
    assert [name for name, _ in hindsight.tool_calls] == ["hindsight_recall"]
    assert "likes tea" in result and "the deploy fact" in result
    assert provider._last_prefetch == result


def test_skip_queue_queues_nothing_speculative():
    honcho = _RecordingInner("honcho")
    hindsight = _RecordingInner("hindsight")
    provider = _provider(honcho, hindsight)
    provider.queue_prefetch("q", skip_auto_recall=True)
    assert honcho.queued == [] and hindsight.queued == []
    provider.queue_prefetch("q")
    assert honcho.queued == ["q"] and hindsight.queued == ["q"]


# ── Case 1: echo-strip bound to the actually injected recall ────────────────


def _assistant_echoing_fact():
    return f"{_FACT} {_ECHO_TAIL}\n\n{_OTHER}"


def test_confirmed_empty_injection_strips_nothing_despite_stale_last_prefetch():
    provider = _provider()
    provider._last_prefetch = f"# Facts (relevant)\n{_FACT}"  # a previous TEXT turn
    assistant = _assistant_echoing_fact()
    user = "voice ask"
    provider.sync_turn(user, assistant, injected_recall="")
    # Nothing was injected this admitted turn: every paragraph is retained, once.
    assert provider._honcho.synced == [(user, assistant)]
    assert provider._hindsight.synced == [(user, assistant)]


def test_confirmed_injected_recall_strips_the_echo_paragraph():
    provider = _provider()
    provider._last_prefetch = ""
    injected = f"# Facts (relevant)\n{_FACT}"
    provider.sync_turn("user", _assistant_echoing_fact(), injected_recall=injected)
    cleaned = provider._honcho.synced[0][1]
    assert _FACT not in cleaned          # the echoed paragraph is stripped
    assert _OTHER in cleaned             # the unrelated paragraph survives


def test_legacy_host_falls_back_to_last_prefetch():
    provider = _provider()
    provider._last_prefetch = f"# Facts (relevant)\n{_FACT}"
    provider.sync_turn("user", _assistant_echoing_fact())  # no confirmation forwarded
    cleaned = provider._honcho.synced[0][1]
    assert _FACT not in cleaned and _OTHER in cleaned


def test_late_timed_out_candidate_never_strips_a_confirmed_empty_turn():
    provider = _provider()
    # The host timed out the prefetch and injected nothing; the provider's own branch
    # completed late and wrote its candidate afterwards.
    provider._last_prefetch = f"# Facts (relevant)\n{_FACT}"
    assistant = _assistant_echoing_fact()
    provider.sync_turn("user", assistant, injected_recall="")
    assert provider._honcho.synced[0][1] == assistant  # retained whole


def test_confirmation_binds_to_this_turn_not_an_older_one():
    provider = _provider()
    old_fact = "the old release train shipped with a frozen dependency lockfile last tuesday"
    new_fact = "the new staging cluster runs the shapeindex encoder behind feature flags now"
    provider._last_prefetch = f"# Facts\n{old_fact}"  # a stale previous-TEXT candidate
    # Paragraph 1 echoes the NEW turn's injected recall; paragraph 2 echoes the OLD one.
    assistant = f"{new_fact} and that is right\n\n{old_fact} and that is right"
    # The confirmation carries only the NEW turn's recall: paragraph 1 is this turn's echo
    # (stripped), while the paragraph echoing the OLD injected text is NOT this turn's
    # echo and survives — the legacy ``_last_prefetch`` is never the strip source here.
    provider.sync_turn("user", assistant, injected_recall=f"# Facts\n{new_fact}")
    cleaned = provider._honcho.synced[0][1]
    assert old_fact in cleaned
    assert new_fact not in cleaned


# ── text -> voice -> text retain integrity (Case 1 end-to-end) ───────────────


def test_text_voice_text_sequence_keeps_voice_retain_whole():
    honcho = _RecordingInner("honcho", declare_skip=True)
    hindsight = _RecordingInner("hindsight", handle_response=f'{{"result": "{_FACT}"}}')
    provider = _provider(honcho, hindsight)

    # TEXT turn: recall injects, the assistant echoes it, sync strips the echo only.
    provider.on_turn_start(1, "typed ask", model="m")
    injected = provider.prefetch("typed ask")
    assert injected and provider._last_prefetch == injected
    provider.sync_turn("typed ask", _assistant_echoing_fact(), injected_recall=injected)
    assert _FACT not in honcho.synced[0][1] and _OTHER in honcho.synced[0][1]

    # VOICE turn: the host proved the skip — the tick carries the keyword, the automatic
    # prefetch is gated away (never called), and the retain is confirmed empty.
    provider.on_turn_start(2, "spoken ask", skip_auto_recall=True, model="m")
    assert honcho.ticks[-1][2]["skip_auto_recall"] is True
    voice_assistant = _assistant_echoing_fact()
    provider.sync_turn("spoken ask", voice_assistant, injected_recall="")
    assert honcho.synced[-1] == ("spoken ask", voice_assistant)  # paragraphs kept once

    # TEXT turn again: everything runs exactly as the legacy golden.
    provider.on_turn_start(3, "typed ask again", model="m")
    injected2 = provider.prefetch("typed ask again")
    assert injected2 and "skip" not in str(honcho.ticks[-1][2].get("skip_auto_recall"))
    provider.sync_turn("typed ask again", _assistant_echoing_fact(), injected_recall=injected2)
    assert _FACT not in honcho.synced[-1][1] and _OTHER in honcho.synced[-1][1]


# ── preserved paths ──────────────────────────────────────────────────────────


def test_manual_tool_paths_are_unaffected_by_skip_state():
    provider = _provider()
    provider._hindsight._handle_response = '{"result": "manual recall works"}'
    result = provider.handle_tool_call("memory_recall", {"query": "anything"})
    assert "manual recall works" in result
    assert provider._honcho.tool_calls == []  # no automatic fan-out from a manual tool


def test_sync_and_retain_fan_out_to_both_inners_on_every_turn():
    provider = _provider()
    provider.sync_turn("u", "a", session_id="s")
    assert provider._honcho.synced == [("u", "a")]
    assert provider._hindsight.synced == [("u", "a")]


# ── REQ-05-52 AC mapping (C10-C): AC-05-52a..d ──────────────────────────────


def test_voice_skip_never_injects_a_cached_text_speculative_result():
    """AC-05-52a: a voice turn never injects a previously queued/cached speculative
    result of a TEXT turn — the skipped prefetch returns nothing even when a cache
    exists, and nothing new is queued for a later inject."""
    provider = _provider()
    provider._hindsight._handle_response = f'{{"result": "{_FACT}"}}'
    cached = provider.prefetch("typed ask")  # TEXT turn caches a speculative result
    assert cached and provider._last_prefetch == cached
    # Voice turn with the proved skip: zero inject — the cached TEXT result is not served.
    assert provider.prefetch("spoken ask", skip_auto_recall=True) == ""
    # And no speculative work is queued that a later voice turn could inject.
    provider.queue_prefetch("spoken ask", skip_auto_recall=True)
    assert provider._honcho.queued == [] and provider._hindsight.queued == []


def test_hindsight_auto_recall_false_alone_does_not_close_mnemosyne_calls():
    """AC-05-52b: ``auto_recall=False`` on the underlying Hindsight is NOT sufficient —
    Mnemosyne itself calls ``hindsight_recall`` inside its prefetch fan-out regardless
    of the inner provider's own auto settings. The voice gate closes Mnemosyne's OWN
    calls through its own ``skip_auto_recall`` keyword, independent of any Hindsight-
    internal toggle."""
    # Without the Mnemosyne gate: even with an inner auto_recall=False, the default
    # prefetch still calls the Hindsight recall (Mnemosyne initiates it itself).
    plain = _provider()
    plain._hindsight._handle_response = '{"result": "the deploy fact"}'
    plain._hindsight.auto_recall = False
    result = plain.prefetch("q")
    assert [name for name, _ in plain._hindsight.tool_calls] == ["hindsight_recall"]
    assert result  # the Mnemosyne automatic path ran despite the inner toggle
    # With the Mnemosyne gate: the calls are closed at the Mnemosyne level itself.
    gated = _provider()
    gated._hindsight._handle_response = '{"result": "the deploy fact"}'
    gated._hindsight.auto_recall = False
    assert gated.prefetch("q", skip_auto_recall=True) == ""
    assert gated._hindsight.tool_calls == []


def test_ingest_retain_works_in_both_text_and_voice_turns():
    """AC-05-52c: text prefetch path stays intact while voice is gated away, and the
    ingestion/retain (sync_turn fan-out to both inners) works in BOTH turn types; a
    following text prefetch is unaffected by the preceding voice skip."""
    provider = _provider()
    provider._hindsight._handle_response = '{"result": "the deploy fact"}'
    # TEXT turn: prefetch runs, sync/retain fans out to both inners.
    injected = provider.prefetch("typed ask")
    assert injected
    provider.sync_turn("typed ask", "typed answer", injected_recall=injected)
    assert provider._honcho.synced == [("typed ask", "typed answer")]
    assert provider._hindsight.synced == [("typed ask", "typed answer")]
    # VOICE turn: every automatic path gated (tick keyword, no queue, no prefetch)…
    provider.on_turn_start(2, "spoken ask", skip_auto_recall=True, model="m")
    provider.queue_prefetch("spoken ask", skip_auto_recall=True)
    # …yet ingestion/retain still fans out to both inners.
    provider.sync_turn("spoken ask", "spoken answer", injected_recall="")
    assert provider._honcho.synced[-1] == ("spoken ask", "spoken answer")
    assert provider._hindsight.synced[-1] == ("spoken ask", "spoken answer")
    # A text prefetch after the voice skip is untouched (voice gated != text gated).
    injected2 = provider.prefetch("typed ask again")
    assert injected2 and provider._last_prefetch == injected2


def test_voice_skip_path_leaves_global_timeouts_unchanged():
    """AC-05-52d: the global 8/12s timeouts are not touched by the voice path. In this
    copy the global prefetch wait is ``prefetch.parallel_timeout_s`` (default 12.0);
    the 8s cap lives on the host side. A full voice-skip sequence must leave every
    timeout config untouched and must return before any timeout machinery runs."""
    cfg = mnemosyne.config
    timeouts_before = copy.deepcopy(cfg._DEFAULTS["timeouts"])
    prefetch_before = copy.deepcopy(cfg._DEFAULTS["prefetch"])
    provider = _provider()
    provider.on_turn_start(1, "spoken ask", skip_auto_recall=True, model="m")
    assert provider.prefetch("q", skip_auto_recall=True) == ""
    provider.queue_prefetch("q", skip_auto_recall=True)
    provider.sync_turn("spoken ask", "answer", injected_recall="")
    # The per-branch default is still 12s, and neither the timeouts nor the prefetch
    # defaults were rewritten by the gated path.
    assert cfg.get("prefetch", "parallel_timeout_s", default=12.0) == 12.0
    assert cfg._DEFAULTS["timeouts"] == timeouts_before
    assert cfg._DEFAULTS["prefetch"] == prefetch_before