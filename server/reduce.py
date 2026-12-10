"""Stages 5-6 - map, group reduce, final reduce (CLAUDE.md section 10).

Two tiers when the chunk count is at or below `group_reduce_threshold`, three
(or more) when it is above. The extra tier is not optional: with 11 chunks a
straight reduce feeds ~16.5k tokens of notes plus 8k of output plus thinking
into a 32k context, and it does not fail cleanly -- it silently drops material
from the middle of the meeting, which is the failure least likely to be noticed.
"""

from __future__ import annotations

import time

from . import calibration, chunker, config, jobs, llm, merge, speakers
from .chunker import Chunk
from .jobs import Cancelled, Job, JobError

PLACEHOLDER = "_(This section of the recording could not be summarised.)_"

# Thinking and the document come out of this same allowance, so it has to hold
# both. Section 11.2 specified 8000, which measurement showed is too tight at
# the top of the supported range: on a real 3h51m recording the reduce used
# ~3440 thinking tokens and then wrote a 4158-token document -- 7598 of 8000,
# 95% of the cap. At 5 hours it would bind, and what gets truncated is the
# document, which is worse than the empty-completion failure the thinking
# budget exists to prevent.
#
# 12000 left the 4000-token thinking budget intact and gave Qwen3.8's document
# 8000 against a measured worst case of 4158 (BUILD_NOTES section 9x).
#
# Qwen4 writes about twice as much. On a 2h12m meeting with 15.8k tokens of
# notes, both documents used the whole 4000 of thinking and then hit 12000:
# the summary at 7977 document tokens, the minutes at 7150, each ending
# mid-sentence (9az). 24000 gives the document 20000, 2.5x that. It needs the
# 65536 context: 5 hours of notes (~25k) + 24000 + 2000 is ~51k.
# The *reservation* for the final call -- see _final_max_tokens, which then
# grants it everything left in the window.
REDUCE_MAX_TOKENS = 24000

# Appended to a final document that ran into the limit, so the reader is told
# rather than left to notice that the last section stops mid-sentence.
TRUNCATED_NOTE = (
    "---\n\n*This document reached the length limit and ends early. Nothing "
    "is missing from the transcript.*"
)

# The ceiling for a server we did not start. Our own cap is only safe because
# we pass --reasoning-budget 4000 to our own, so thinking cannot eat more than
# a sixth of it. On an external server we cannot set that flag and there is no
# per-request equivalent (section 11.2), so a model left on its default
# unlimited budget can spend the entire allowance reasoning and return
# finish_reason=length with empty content. The retry degrades to thinking-off
# and still produces a document, but only after throwing a full generation
# away -- seven minutes at a measured 28 tok/s.
#
# So where the attached server has the context to spare, give the reduce room
# for a long think *and* a whole document rather than making them compete. The
# cap is not the context: an unbounded think against an 80k window would
# generate for an hour before anyone found out.
REDUCE_MAX_TOKENS_EXTERNAL = 32000


def _final_max_tokens(server: llm.LlamaServer, prompt_tokens: int) -> int:
    """The final reduce's output allowance, which thinking shares.

    Two numbers, deliberately different. REDUCE_MAX_TOKENS is the
    *reservation*: _fit_for_final holds the notes to whatever leaves that much
    room, so it decides whether another consolidation tier is needed. What the
    call is actually allowed is **everything left in the window**. A
    reservation sized to the longest document anyone might write would force
    extra tiers -- and lose detail -- on every long meeting for room that is
    rarely used; an allowance no bigger than the reservation cuts documents
    off while the window still has space. On 64k that is ~47k for a 2h12m
    meeting's notes and ~38k at five hours (BUILD_NOTES 9az).

    The cost is a model stuck repeating itself, which now runs to the end of
    the window -- ~15 minutes at 46 tok/s -- before the truncation marker
    catches it. Thinking stays capped by --reasoning-budget either way.

    On an external server thinking is not capped by us, so the allowance stays
    bounded at REDUCE_MAX_TOKENS_EXTERNAL.
    """
    room = server.ctx_size - prompt_tokens - 2000      # what chunker.fits allows
    if not server.external:
        return max(REDUCE_MAX_TOKENS, room)
    return max(REDUCE_MAX_TOKENS, min(REDUCE_MAX_TOKENS_EXTERNAL, room))


def _guard(job: Job, server: llm.LlamaServer, prompt: str, max_out: int, cfg: dict,
           n: int | None = None) -> int:
    """Return the prompt's token count, refusing to send one that will not fit."""
    # The server's context, not ours: with the Port option it was started by
    # somebody else and may be smaller (see llm.LlamaServer.ctx_size).
    ctx = server.ctx_size
    if n is None:
        n = server.token_count(prompt)
    if not chunker.fits(n, max_out, ctx):
        # Name the real cause. On our own server this genuinely is a recording
        # too large to consolidate; on a server somebody else started with a
        # small context it is not, and telling the user to shorten the meeting
        # would send them to fix the wrong thing.
        if server.external and ctx < int(cfg["llm"].get("ctx_size", 65536)):
            message = (
                "The language model on port %d was started with too small a "
                "context window for a recording this long. Restart it with a "
                "larger one, or choose the built-in model instead. "
                "The full transcript was still saved." % server.port
            )
        else:
            message = ("That recording produced more material than the model can "
                       "work with in one pass. The full transcript was still saved.")
        raise JobError(
            message,
            "prompt %d + output %d + 2000 exceeds ctx_size %d%s"
            % (n, max_out, ctx, " (external server)" if server.external else ""),
        )
    return n


def run_map(job: Job, server: llm.LlamaServer, chunks: list[Chunk], cfg: dict) -> list[str]:
    """One call per chunk. Thinking off: this is mechanical extraction."""
    template = llm.load_prompt("map")
    max_out = int(cfg["chunking"].get("max_map_output_tokens", 8000))
    think = bool(cfg["thinking"].get("map", False))
    # How long one map call is expected to take here, so the bar can move
    # inside it rather than only between chunks.
    # Bar and ETA are priced from the same measurement, so they agree.
    exp_tokens, tok_s = calibration.call_profile("map", job.model_key,
                                            job.duration_s / 3600.0)
    per_call = exp_tokens / max(tok_s, 0.05)
    notes: list[str] = []

    # The ETA is priced off these counts. Group reduce is included up front,
    # unknown though its group count is at this point, because otherwise the
    # estimate would step upward the moment the map loop ended.
    ccfg = cfg["chunking"]
    threshold = int(ccfg.get("group_reduce_threshold", 8))
    size = max(2, int(ccfg.get("group_size", 5)))
    groups = -(-len(chunks) // size) if len(chunks) > threshold else 0
    job.pending_calls = {
        "map": len(chunks),
        "group_reduce": groups,
        "reduce": 2 if job.mode == "both" else 1,
    }

    for chunk in chunks:
        job.check_cancelled()
        job.pending_calls["map"] = len(chunks) - chunk.index + 1
        job.set_progress(
            "map",
            (chunk.index - 1) / max(len(chunks), 1),
            "Reading the meeting (part %d of %d)" % (chunk.index, len(chunks)),
        )
        prompt = llm.fill(
            template,
            transcript=chunk.text,
            chunk_index=chunk.index,
            chunk_total=chunk.total,
            time_start=chunk.time_start,
            time_end=chunk.time_end,
        )
        _guard(job, server, prompt, max_out, cfg)
        done = chunk.index - 1
        total = max(len(chunks), 1)

        def within(frac: float, _d=done, _t=total) -> None:
            job.set_progress("map", (_d + frac) / _t)

        try:
            job.pending_calls["map"] = len(chunks) - chunk.index
            text = server.chat(prompt, max_out, thinking=think, progress=within,
                               expect_seconds=per_call, expect_tokens=exp_tokens,
                               stage="map")
            if server.last_finish == "length":
                job.log("map: the notes for part %d hit the %d-token cap and lose "
                        "their last headings (chunking.max_map_output_tokens)"
                        % (chunk.index, max_out))
        except Cancelled:
            raise
        except JobError as exc:
            # One bad chunk out of eleven must not destroy a job that has
            # already consumed 40 minutes (section 11.3).
            jobs.log_exception(exc)
            job.log("map: chunk %d failed, inserting a placeholder" % chunk.index)
            text = "## Themes\n%s\n" % PLACEHOLDER
        # The span, and deliberately not "Section 3 of 4".
        #
        # The ordinal is ours -- nothing downstream reads it -- and the
        # final reduce cited it back at the reader: "reconfirmed at
        # 01:40:02 in Section 4", "in the fourth segment". Whoever reads
        # the summary has never seen a section and does not know the
        # recording was processed in pieces. Removing the label removes
        # the affordance, which is cheaper and more reliable than asking
        # the model not to use it (BUILD_NOTES 9ax). The span stays --
        # that is what it should be citing.
        notes.append(
            "### %s - %s\n\n%s"
            % (chunk.time_start, chunk.time_end, text)
        )
        job.set_progress("map", chunk.index / max(len(chunks), 1))

    job.set_progress("map", 1.0)
    return notes


def run_group_reduce(
    job: Job,
    server: llm.LlamaServer,
    notes: list[str],
    spans: list[tuple[str, str]],
    cfg: dict,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Consolidate consecutive groups of notes into section summaries.

    Applied repeatedly until the count fits under the threshold. Section 10.3
    requires this to generalise rather than assume exactly three tiers -- it
    should not trigger below 40 hours of audio, but the code must not care.
    """
    ccfg = cfg["chunking"]
    threshold = int(ccfg.get("group_reduce_threshold", 8))
    size = max(2, int(ccfg.get("group_size", 5)))
    max_out = int(ccfg.get("max_group_output_tokens", 2500))
    think = bool(cfg["thinking"].get("group_reduce", False))
    template = llm.load_prompt("group_reduce")

    tier = 0
    while len(notes) > threshold:
        tier += 1
        groups = [notes[i:i + size] for i in range(0, len(notes), size)]
        group_spans = [spans[i:i + size] for i in range(0, len(spans), size)]
        job.log(
            "group reduce: tier %d, %d notes -> %d groups of up to %d"
            % (tier, len(notes), len(groups), size)
        )

        out_notes: list[str] = []
        out_spans: list[tuple[str, str]] = []
        exp_tokens, tok_s = calibration.call_profile(
            "group_reduce", job.model_key, job.duration_s / 3600.0)
        per_call = exp_tokens / max(tok_s, 0.05)
        for i, (group, gspan) in enumerate(zip(groups, group_spans), 1):
            job.check_cancelled()
            job.set_progress(
                "group_reduce",
                (i - 1) / max(len(groups), 1),
                "Consolidating section %d of %d" % (i, len(groups)),
            )
            start, end = gspan[0][0], gspan[-1][1]
            prompt = llm.fill(
                template, notes="\n\n".join(group), time_start=start, time_end=end
            )
            _guard(job, server, prompt, max_out, cfg)

            def within(frac: float, _d=i - 1, _t=max(len(groups), 1)) -> None:
                job.set_progress("group_reduce", (_d + frac) / _t)

            job.pending_calls["group_reduce"] = len(groups) - i
            try:
                text = server.chat(prompt, max_out, thinking=think, progress=within,
                                   expect_seconds=per_call, expect_tokens=exp_tokens,
                                   stage="group_reduce")
                if server.last_finish == "length":
                    job.log("group reduce: section %d hit the %d-token cap and "
                            "lost its end (chunking.max_group_output_tokens)"
                            % (i, max_out))
            except Cancelled:
                raise
            except JobError as exc:
                jobs.log_exception(exc)
                job.log("group reduce: group %d failed, passing its notes through" % i)
                text = "\n\n".join(group)
            out_notes.append("### %s - %s\n\n%s" % (start, end, text))
            out_spans.append((start, end))
        notes, spans = out_notes, out_spans
        job.set_progress("group_reduce", 1.0)

    return notes, spans


def run_final_reduce(
    job: Job,
    server: llm.LlamaServer,
    notes: list[str],
    cfg: dict,
    mode: str,
    meeting_name: str,
    duration_s: float,
    index: int = 0,
    total: int = 1,
) -> str:
    """The one call where thinking earns its cost (section 11.2)."""
    name = "reduce_minutes" if mode == "minutes" else "reduce_summary"
    template = llm.load_prompt(name)
    think = bool(cfg["thinking"].get("reduce", True))
    effort = str(cfg["thinking"].get("reduce_effort", "high"))
    max_out = REDUCE_MAX_TOKENS

    label = "minutes" if mode == "minutes" else "summary"
    if total > 1:
        label += " (%d of %d)" % (index + 1, total)
    job.set_stage("reduce", "Writing the %s" % label)
    # In "both" mode the reduce stage covers two calls, so the bar must not
    # reach 100% after the first one.
    job.set_progress("reduce", index / total)
    prompt = llm.fill(
        template,
        notes="\n\n".join(notes),
        meeting_name=meeting_name,
        duration=merge.hms(duration_s),
    )
    n = server.token_count(prompt)
    max_out = _final_max_tokens(server, n)
    _guard(job, server, prompt, max_out, cfg, n=n)
    job.log("reduce: %d prompt tokens, max_tokens=%d, thinking=%s effort=%s"
            % (n, max_out, think, server.effort(effort) if think else "-"))
    def within(frac: float) -> None:
        job.set_progress("reduce", (index + frac) / total)

    job.pending_calls = {"reduce": total - index - 1}
    exp_tokens, tok_s = calibration.call_profile("reduce", job.model_key,
                                               duration_s / 3600.0)
    text = server.chat(
        prompt, max_out, thinking=think, effort=effort, progress=within,
        expect_seconds=exp_tokens / max(tok_s, 0.05), expect_tokens=exp_tokens,
        stage="reduce",
    )
    if server.last_finish == "length":
        # Saved anyway -- the first 20,000 tokens of a document are worth
        # keeping -- but never again in silence: a 2h12m summary once ended
        # mid-sentence at the old 12,000 cap with nothing to say so.
        job.log("reduce: WARNING the %s reached the %d-token limit and is cut "
                "off at the end" % (label, max_out))
        text = text.rstrip() + "\n\n" + TRUNCATED_NOTE
    job.set_progress("reduce", (index + 1) / total)
    return text


def _fit_for_final(
    job: Job,
    server: llm.LlamaServer,
    notes: list[str],
    spans: list[tuple[str, str]],
    cfg: dict,
    meeting_name: str,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Force extra group-reduce tiers until the final prompt actually fits.

    The chunk-count threshold is a proxy for size, and a good one, but notes
    can run long individually. This measures the real assembled prompt.
    """
    ctx = server.ctx_size
    template = llm.load_prompt("reduce_minutes" if job.mode == "minutes" else "reduce_summary")
    max_out = REDUCE_MAX_TOKENS

    for attempt in range(4):
        prompt = llm.fill(
            template,
            notes="\n\n".join(notes),
            meeting_name=meeting_name,
            duration=merge.hms(job.duration_s),
        )
        n = server.token_count(prompt)
        if chunker.fits(n, max_out, ctx):
            return notes, spans
        if len(notes) < 2:
            break
        job.log(
            "reduce: final prompt is %d tokens against a %d context; "
            "consolidating one more tier" % (n, ctx)
        )
        forced = dict(cfg)
        forced["chunking"] = dict(cfg["chunking"])
        # Force one more pass by pretending the threshold is just under the
        # current count, rather than duplicating run_group_reduce's body.
        forced["chunking"]["group_reduce_threshold"] = max(1, len(notes) - 1)
        notes, spans = run_group_reduce(job, server, notes, spans, forced)

    return notes, spans


def produce_document(
    job: Job,
    server: llm.LlamaServer,
    chunks: list[Chunk],
    cfg: dict,
    meeting_name: str,
) -> list:
    """Full map -> (group reduce) -> reduce. Returns the written documents."""
    started = time.time()

    t_map = time.time()
    notes = run_map(job, server, chunks, cfg)
    job.stage_seconds["map"] = time.time() - t_map
    spans = [(c.time_start, c.time_end) for c in chunks]

    threshold = int(cfg["chunking"].get("group_reduce_threshold", 8))
    t_gr = time.time()
    if len(notes) > threshold:
        notes, spans = run_group_reduce(job, server, notes, spans, cfg)
        job.stage_seconds["group_reduce"] = time.time() - t_gr
    else:
        job.stage_seconds["group_reduce"] = 0.1
        job.log("group reduce: skipped, %d notes is within the threshold of %d"
                % (len(notes), threshold))
        job.set_progress("group_reduce", 1.0)

    # Section 10.3: the count check above is necessary but not sufficient --
    # notes can individually run long. If the assembled final prompt still will
    # not fit, log the overflow and split further rather than sending it.
    notes, spans = _fit_for_final(job, server, notes, spans, cfg, meeting_name)

    # "both" runs the final reduce twice over the SAME notes. Everything before
    # this point -- transcription, diarization, chunking, map, group reduce --
    # is identical for the two modes and is by far the expensive part, so the
    # second document costs one extra call rather than a second pipeline.
    modes = ["summary", "minutes"] if job.mode == "both" else [job.mode]
    t_red = time.time()
    paths = []
    pristine: dict[str, str] = {}
    for i, mode in enumerate(modes):
        if len(modes) > 1:
            job.log("reduce: document %d of %d (%s)" % (i + 1, len(modes), mode))
        document = run_final_reduce(
            job, server, notes, cfg, mode, meeting_name, job.duration_s,
            index=i, total=len(modes),
        )
        if job.attribution_note:
            document = document.rstrip() + "\n\n---\n\n*%s*\n" % job.attribution_note
        # Keep the model's own text, labels and all, so renaming later can
        # rewrite from it instead of editing the file in place.
        pristine[mode] = document
        path = config.meeting_dir(meeting_name) / ("%s_%s.md" % (meeting_name, mode))
        config.write_atomic(path, document.rstrip() + "\n")
        job.log("reduce: wrote %s" % path.name)
        paths.append(path)

    # Cache the consolidated notes with the samples. Applying speaker names
    # later then costs one final-reduce call instead of the whole map loop.
    try:
        speakers.save(meeting_name, job.samples, notes, job.mode, job.duration_s,
                      documents=pristine)
    except Exception as exc:  # noqa: BLE001 - a cache failure must not fail the job
        jobs.log_exception(exc)
    job.stage_seconds["reduce"] = (time.time() - t_red) / max(len(modes), 1)
    job.log("reduce: %d document(s) in %.0fs" % (len(paths), time.time() - started))
    return paths
