import { useRef, useState } from "react";
import { RequestDetail as Detail, Health, artifactUrl } from "../api";
import { Playhead } from "../playback";
import {
  Explain,
  isListedMetric,
  metricInfo,
  successSentence,
} from "../explain";
import { MODE_MODEL, bodyLabel, modeLabel, modelLabel } from "../modes";
import { candidateName, candidateState, isScored } from "../stages";
import { QueuePlace, RenderReply, TrainEdit, YOUR_EDIT, runAnchor } from "../thread";
import CandidateCard from "./CandidateCard";
import ExportPolicy from "./ExportPolicy";
import CoachFeed from "./CoachFeed";
import Critique, { inline } from "./Critique";
import SuccessCheck from "./SuccessCheck";
import DiffView from "./DiffView";
import FlagControl from "./FlagControl";
import RewardTerms from "./RewardTerms";
import RewardXray from "./RewardXray";
import RewardEditor from "./RewardEditor";
import SceneMap from "./SceneMap";
import RolloutView from "./RolloutView";
import RoundGallery from "./RoundGallery";
import RoundTimeline, { formatDelta, roundScore } from "./RoundTimeline";
import RunControls from "./RunControls";
import RunStatus from "./RunStatus";
import TrainingProgress, { RewardCurve, liveState } from "./TrainingProgress";

const EVENT_KINDS: Record<string, string> = {
  queued: "queued",
  scene: "scene",
  check: "pass/fail",
  round: "round",
  gate: "code check",
  train: "training",
  done: "finished",
  error: "error",
  followup: "follow-up",
  mode: "mode",
  coach: "coach",
  coach_fix: "coach's fix",
};

// The gutter number: a conversation's turns count 01, 02, … rather than sharing the page counter.
export const turnLabel = (turn: number | null | undefined) =>
  String(turn ?? 1).padStart(2, "0");

// One turn of a conversation: the user's message and the run it started.
export default function RequestDetail({
  detail,
  health,
  onRetry,
  queue,
  renderReply,
  onTrainEdit,
  now,
}: {
  detail: Detail;
  health: Health | null;
  // Puts the prompt back in the composer so it can be edited and run again.
  onRetry?: (text: string) => void;
  // Where a queued run stands, from the request list.
  queue?: QueuePlace | null;
  // The reply control for the run and each candidate. Unset until follow-ups exist.
  renderReply?: RenderReply;
  // Queues a follow-up that trains the user's edit of a candidate's reward.
  onTrainEdit?: TrainEdit;
  now?: number;
}) {
  const [round, setRound] = useState<number | null>(null);
  const [candidateId, setCandidateId] = useState<number | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [playhead, setPlayhead] = useState<Playhead | null>(null);
  // Rounds and candidates are picked below the result; bring it back into view when it has scrolled away.
  const stageRef = useRef<HTMLElement>(null);
  const show = (n: number | null, id: number | null) => {
    setRound(n);
    setCandidateId(id);
    const stage = stageRef.current;
    if (id != null && stage && stage.getBoundingClientRect().top < 0) {
      const still = window.matchMedia?.(
        "(prefers-reduced-motion: reduce)",
      ).matches;
      stage.scrollIntoView({
        behavior: still ? "auto" : "smooth",
        block: "start",
      });
    }
  };
  const scoredAll = detail.rounds.flatMap((r) =>
    r.candidates
      .filter(isScored)
      .map((c) => ({ round: r, c, score: c.score as number })),
  );
  const top =
    scoredAll.find(({ c }) => c.id === detail.best_candidate_id) ??
    scoredAll.reduce<(typeof scoredAll)[number] | null>((a, b) => {
      if (!a) return b;
      const aPass = a.c.check_result?.pass !== false;
      const bPass = b.c.check_result?.pass !== false;
      return bPass !== aPass ? (bPass ? b : a) : b.score > a.score ? b : a;
    }, null);
  const running = detail.status === "running" || detail.status === "queued";
  const lastRound = detail.rounds.at(-1);
  // Mid-round with nothing scored yet, show a candidate still training (the furthest along).
  const liveCandidate = lastRound?.candidates
    .filter((c) => liveState(c)?.fraction != null)
    .sort(
      (a, b) =>
        Number(b.status === "training") - Number(a.status === "training") ||
        liveState(b)!.fraction! - liveState(a)!.fraction!,
    )[0];
  const picked = detail.rounds
    .flatMap((r) => r.candidates.map((c) => ({ round: r, c })))
    .find(({ c }) => c.id === candidateId);
  const shown =
    picked ??
    (top ? { round: top.round, c: top.c } : null) ??
    (lastRound && liveCandidate
      ? { round: lastRound, c: liveCandidate }
      : null) ??
    (lastRound?.candidates.length
      ? { round: lastRound, c: lastRound.candidates.at(-1)! }
      : null);
  const candidate = shown?.c;
  const yours = candidate?.idea === YOUR_EDIT; // a reward the user wrote (RewardEditor), not Claude
  const viewingBest = Boolean(top && candidate?.id === top.c.id);
  const explored =
    detail.rounds.find((r) => r.n === round) ?? shown?.round ?? lastRound;
  const live = candidate ? liveState(candidate) : null;
  const firstScore =
    detail.rounds.map(roundScore).find((s): s is number => s != null) ?? null;
  const candidatesTotal = detail.rounds.reduce(
    (n, r) => n + r.candidates.length,
    0,
  );
  const statusText =
    detail.status === "queued"
      ? "Waiting"
      : running
        ? "In progress"
        : detail.status === "paused"
          ? "Paused"
          : detail.status === "cancelled"
            ? "Cancelled"
            : detail.status === "failed"
              ? "Failed"
              : scoredAll.length
                ? "Finished"
                : "Finished · no result";
  // Nothing to show and nothing coming: say so instead of an empty stage.
  // (A paused or cancelled run with no result yet just shows its status.)
  const nothingWorked =
    (detail.status === "done" || detail.status === "failed") &&
    scoredAll.length === 0;
  const metrics = Object.entries(candidate?.metrics ?? {}).filter(
    (entry): entry is [string, number] =>
      typeof entry[1] === "number" && Number.isFinite(entry[1]),
  );
  const sentence = successSentence(detail.success_spec);
  const check = candidate?.check_result;
  const name = shown ? candidateName(shown.round.n, shown.c.idx) : null;
  const robustness = candidate?.robustness;
  // Before any candidate exists there is nothing to show but the status: give it the width.
  const showResult = Boolean(candidate) || nothingWorked;

  return (
    <article
      className="cmd turn collapsible-turn"
      id={runAnchor(detail.id)}
      aria-labelledby={`exp-${detail.id}`}
      data-n={turnLabel(detail.turn)}
    >
        <button
          type="button"
          className="turn-collapse"
          aria-label={collapsed ? "Expand run" : "Collapse run"}
          title={collapsed ? "Expand run" : "Collapse run"}
          aria-expanded={!collapsed}
          aria-controls={`run-body-${detail.id}`}
          onClick={(event) => {
            if (!collapsed) {
              event.currentTarget.closest("article")?.querySelectorAll("video").forEach((video) => video.pause());
            }
            setCollapsed(!collapsed);
          }}
        >
          <span className="turn-chevron" aria-hidden="true">{collapsed ? "▸" : "▾"}</span>
          <span aria-hidden="true">{turnLabel(detail.turn)}</span>
        </button>
      <div className="exp-head">
        <span className="who">You</span>
        <h2 className="exp-title" id={`exp-${detail.id}`}>
          {detail.text}
        </h2>
        <span
          className={`badge ${detail.status} ${nothingWorked ? "empty" : ""}`}
        >
          {statusText}
        </span>
        <span className="tag body-tag" title={detail.body_reason ?? undefined}>
          {bodyLabel(detail.body, health)}
        </span>
        {detail.recorded && (
          <span className="tag rollout" title={detail.recorded}>
            Recorded run
          </span>
        )}
        <span className="exp-id num">
          Run #{detail.id}
          {Number.isFinite(detail.created_at) && (
            <>
              {" · "}
              <time dateTime={new Date(detail.created_at * 1000).toISOString()}>
                {new Date(detail.created_at * 1000).toLocaleTimeString([], {
                  hour: "numeric",
                  minute: "2-digit",
                })}
              </time>
            </>
          )}
        </span>

      </div>
      <div id={`run-body-${detail.id}`} hidden={collapsed}>
      <TurnMeta detail={detail} health={health} />
      <div className="run-card">
        {/* A finished run gives the video the width; the status card moves under it. */}
        <div
          className={["run-grid", !showResult && "status-only", !running && "settled"]
            .filter(Boolean)
            .join(" ")}
        >
          <div className="run-side">
            <RunStatus
              detail={detail}
              candidatesPerRound={
                detail.mode === "instant" ? 1 : health?.candidates_per_round
              }
              queue={queue}
              now={now}
            />
            <RunControls run={detail} />
            <CoachFeed events={detail.events} />
            {/* A verified pass is already in the check table under the video; keep
                this box for a run still going, a miss or a checker failure. */}
            {!(check && !running && !detail.success_check_error && detail.succeeded) && (
            <div className="success-spec">
              <span className="label">
                <Explain term="successCheck">Success check</Explain>
              </span>
              <div>
                <p hidden={Boolean(check && !running)}>
                  {sentence ??
                    (running
                      ? "Claude writes a pass/fail test from your prompt before training starts."
                      : "This run has no pass/fail test.")}
                </p>
                {detail.success_check_error ? (
                  <p className="success-check" role="status">
                    Success could not be verified: the checker failed, so the
                    test fell back to “don't fall over”.
                  </p>
                ) : detail.status === "done" && detail.succeeded != null ? (
                  <p
                    className={`success-check ${detail.succeeded ? "pass" : ""}`}
                    role="status"
                  >
                    {detail.succeeded
                      ? "Success verified: the best robot passed the test with a high critic score."
                      : "Success criteria not met: no robot both passed the test and scored high enough."}
                  </p>
                ) : null}
              </div>
            </div>
            )}
          </div>

          {showResult && (
            <section
              className="result"
              aria-label="Robot rollout"
              ref={stageRef}
              data-candidate-id={candidate?.id}
            >
              <h3 className="cmd-title">
                <span>
                  {nothingWorked
                    ? "No result"
                    : viewingBest
                      ? running
                        ? "Best so far"
                        : "Best result"
                      : picked
                        ? "Selected candidate"
                        : "Live view"}
                </span>
                {name && !nothingWorked && (
                  <span className="result-who">
                    <span className="stage-title">{name}</span>
                    {candidate?.score != null && (
                      <span className="who-score num">
                        {candidate.score.toFixed(1)}
                        <small> / 10</small>
                      </span>
                    )}
                    {viewingBest && (
                      <span className="winner-tag">Best overall</span>
                    )}
                    {/* The video speaks for itself; only say LIVE, or that there is none. */}
                    {!candidate?.video_path && (
                      <span className={`tag ${live ? "live" : ""}`}>
                        {live ? "LIVE" : "NO VIDEO"}
                      </span>
                    )}
                  </span>
                )}
              </h3>
              {picked && top && !viewingBest && (
                <p className="viewing-note">
                  You picked this candidate below.{" "}
                  <button className="link" onClick={() => show(null, null)}>
                    Back to the best result
                  </button>
                </p>
              )}
              {nothingWorked ? (
                <RunProblem detail={detail} onRetry={onRetry} />
              ) : (
                <div className="result-grid">
                  <div className="verdict-row summary-best">
                    <p
                      className={`score ${candidate?.score == null ? "none" : ""}`}
                    >
                      <span className="num">
                        {candidate?.score?.toFixed(1) ?? "—"}
                      </span>
                      <span className="score-of num">/ 10</span>
                    </p>
                    <div className="verdict-facts">
                      <p className="score-label label">
                        <Explain term="critic">Critic score</Explain>
                        {candidate && candidate.score == null && (
                          <> · {candidateState(candidate, live?.label).text}</>
                        )}
                      </p>
                      {check && (
                        <p
                          className={`verdict-check ${check.pass && check.verified !== false ? "pass" : ""}`}
                        >
                          {check.verified === false
                            ? "Success check unavailable"
                            : check.pass
                              ? "✓ Passed the success check"
                              : "✕ Failed the success check"}
                        </p>
                      )}
                      {candidate && (
                        <ExportPolicy c={candidate} primary={viewingBest} />
                      )}
                      {viewingBest &&
                        top &&
                        firstScore != null &&
                        top.round.n > 1 && (
                          <p className="improvement">
                            Since round 1{" "}
                            <span
                              className={`num delta ${top.score - firstScore > 0.05 ? "up" : ""}`}
                            >
                              {formatDelta(top.score - firstScore)}
                            </span>{" "}
                            <span className="subtle num">
                              ({firstScore.toFixed(1)} → {top.score.toFixed(1)})
                            </span>
                          </p>
                        )}
                    </div>
                  </div>
                  <div className="stage">
                    <div className="well">
                      {candidate?.video_path ? (
                        <RolloutView
                          key={candidate.id}
                          src={artifactUrl(candidate.video_path)}
                          replayPath={candidate.replay_path}
                          onPlayhead={setPlayhead}
                        />
                      ) : candidate && live ? (
                        <TrainingProgress c={candidate} large />
                      ) : (
                        <div className="well-empty">
                          <strong>
                            {candidate?.status === "gate_failed" ||
                            candidate?.status === "failed" ||
                            candidate?.status === "stopped"
                              ? candidateState(candidate).text
                              : health?.fake_sim
                                ? "Fake simulator · no video generated"
                                : "No video for this candidate"}
                          </strong>
                          <span>
                            {(candidate && candidateState(candidate).why) ??
                              (running ? "This page updates by itself." : "")}
                          </span>
                        </div>
                      )}
                    </div>
                    <p className="stage-foot">
                      <span>
                        {candidate?.video_path
                          ? "A 10 s test run of the trained robot"
                          : live
                            ? "Training live · updates by itself"
                            : ""}
                      </span>
                      <span>MuJoCo Playground · Unitree Go1</span>
                    </p>
                    {candidate?.xray_path && (
                      <RewardXray
                        key={candidate.id}
                        path={candidate.xray_path}
                        video={candidate.video_path ? playhead : null}
                      />
                    )}
                  </div>
                </div>
              )}
            </section>
          )}
        </div>

        {showResult && !nothingWorked && candidate && (
          // Full width under the video and status: the table and Claude's notes need
          // room to read, not a sliver beside the score.
          <div className="evaluation" data-candidate-id={candidate.id}>
            {check && <SuccessCheck check={check} />}
            {candidate.critique ? (
              <Critique text={candidate.critique} />
            ) : (
              <p className="critic-waiting subtle">
                {running && candidate.score == null
                  ? "Claude's notes appear here after it watches the video."
                  : "Claude left no notes for this candidate."}
              </p>
            )}
            {renderReply && shown && (
              <div className="reply-slot">
                {renderReply({
                  kind: "candidate",
                  requestId: detail.id,
                  round: shown.round.n,
                  candidateId: shown.c.id,
                  idx: shown.c.idx,
                  scored: isScored(shown.c),
                })}
              </div>
            )}
          </div>
        )}

        <div className="technical" aria-labelledby={`explore-${detail.id}`}>
          <h3 className="details-title" id={`explore-${detail.id}`}>
            Explore the run
            <span className="subtle">
              Optional detail · click a row to open it
            </span>
          </h3>
          {detail.scene && detail.scene.objects.length > 0 && (
            // Open until something has trained: the first thing there is to look at.
            <details open={!detail.rounds.some((r) => r.candidates.some((c) => c.metrics))}>
              <summary>
                Scene <span>where each object can start, from above</span>
              </summary>
              <SceneMap scene={detail.scene} />
            </details>
          )}
          {detail.rounds.length > 0 && (
            <details>
              <summary>
                All candidates{" "}
                <span>
                  {candidatesTotal}{" "}
                  {candidatesTotal === 1 ? "reward" : "rewards"} in{" "}
                  {detail.rounds.length}{" "}
                  {detail.rounds.length === 1 ? "round" : "rounds"}
                  {top
                    ? ` · best: ${candidateName(top.round.n, top.c.idx)}`
                    : ""}
                </span>
              </summary>
              <div>
                <p className="subtle">
                  Each round, Claude writes several{" "}
                  <Explain term="candidate">candidates</Explain> and trains them
                  side by side. Pick a round, then a candidate to show it above.
                </p>
                <RoundTimeline
                  rounds={detail.rounds}
                  current={explored?.n}
                  bestScore={top?.score ?? null}
                  bestRound={
                    detail.status === "done" ? top?.round.n : undefined
                  }
                  pending={null}
                  onSelect={(n) => show(n, null)}
                />
                {explored && (
                  <div
                    className="candidate-list"
                    aria-label={`Candidates in round ${explored.n}`}
                  >
                    {explored.candidates.length === 0 && (
                      <p className="subtle">
                        Claude is still writing this round's rewards.
                      </p>
                    )}
                    {explored.candidates.map((c) => (
                      <CandidateCard
                        key={c.id}
                        c={c}
                        round={explored.n}
                        best={c.id === explored.best_candidate_id}
                        overall={c.id === top?.c.id}
                        selected={candidate?.id === c.id}
                        onSelect={() => show(explored.n, c.id)}
                        reply={renderReply?.({
                          kind: "candidate",
                          requestId: detail.id,
                          round: explored.n,
                          candidateId: c.id,
                          idx: c.idx,
                          scored: isScored(c),
                        })}
                      />
                    ))}
                  </div>
                )}
              </div>
            </details>
          )}
          {candidate && (
            <details>
              <summary>
                {name}, in depth{" "}
                <span>
                  {candidate.idea ? "the idea · " : ""}learning curve · reward
                  breakdown · measurements · flag
                </span>
              </summary>
              <div>
                {candidate.idea && (
                  <div className="idea">
                    <h3 className="sub-title">What this reward tries</h3>
                    <p>{inline(candidate.idea)}</p>
                  </div>
                )}
                {/* Here rather than next to Refine this, so it is never clicked by mistake. */}
                {(candidate.status === "trained" ||
                  candidate.status === "scored") && (
                  <FlagControl key={`flag-${candidate.id}`} candidate={candidate} />
                )}
                {candidate.error && (
                  <pre className="error" role="alert">
                    {candidate.error}
                  </pre>
                )}
                <RewardCurve
                  key={`curve-${candidate.id}`}
                  curve={candidate.progress?.curve}
                  live={Boolean(live)}
                />
                <RewardTerms metrics={candidate.metrics} />
                <h3 className="sub-title">Measured in the test run</h3>
                {metrics.length ? (
                  <dl className="metrics">
                    {metrics
                      .filter(([key]) => isListedMetric(key))
                      .map(([key, value]) => {
                        const info = metricInfo(key);
                        return (
                          <div className="metric" key={key}>
                            <dt>
                              {info.label}
                              {info.help && (
                                <span className="subtle"> ({info.help})</span>
                              )}
                            </dt>
                            <dd className="num">{info.format(value)}</dd>
                          </div>
                        );
                      })}
                    {robustness &&
                      Object.entries(robustness).map(([group, r]) => (
                        <div className="metric" key={group}>
                          <dt>
                            Robustness: {group}
                            <span className="subtle"> (passed the check)</span>
                          </dt>
                          <dd className="num">
                            {r.passed} / {r.total}
                          </dd>
                        </div>
                      ))}
                  </dl>
                ) : (
                  <p className="subtle">
                    {running
                      ? "Measurements appear once it finishes training."
                      : "No measurements were recorded."}
                  </p>
                )}
              </div>
            </details>
          )}
          {candidate && (
            <details>
              <summary>
                Reward function <span>{yours ? "the Python you wrote" : "the Python Claude wrote"}</span>
              </summary>
              {onTrainEdit && candidate.status === "scored" ? (
                <RewardEditor
                  key={candidate.id}
                  source={candidate.reward_src}
                  onTrain={(src) => onTrainEdit(candidate.id, src)}
                />
              ) : (
                <pre className="code">{candidate.reward_src}</pre>
              )}
            </details>
          )}
          {candidate?.diff && (
            <details>
              <summary>
                What changed{" "}
                <span>{yours ? "your edit" : "Claude's edit"} to the reward it started from</span>
              </summary>
              <DiffView diff={candidate.diff} />
            </details>
          )}
          <RoundGallery
            rounds={detail.rounds}
            onPick={(n, id) => show(n, id)}
          />
          <details>
            <summary>
              Activity log{" "}
              <span>
                {detail.events.length}{" "}
                {detail.events.length === 1 ? "event" : "events"}, including{" "}
                code-check errors
              </span>
            </summary>
            {detail.events.length ? (
              <ol className="log">
                {detail.events.map((event) => (
                  <li key={event.id}>
                    <time
                      dateTime={new Date(event.created_at * 1000).toISOString()}
                    >
                      {new Date(event.created_at * 1000).toLocaleTimeString()}
                    </time>
                    <span className="log-kind">
                      {EVENT_KINDS[event.kind] ?? event.kind}
                    </span>
                    <span>{event.message}</span>
                  </li>
                ))}
              </ol>
            ) : (
              <p>No events yet.</p>
            )}
          </details>
        </div>
      </div>
      {renderReply && (
        <div className="reply-slot">
          {renderReply({ kind: "run", requestId: detail.id })}
        </div>
      )}
      </div>
    </article>
  );
}

// A finished run with nothing to show: what happened, and what to do next.
function RunProblem({
  detail,
  onRetry,
}: {
  detail: Detail;
  onRetry?: (text: string) => void;
}) {
  const all = detail.rounds.flatMap((r) => r.candidates);
  const counts = new Map<string, number>();
  for (const c of all) {
    const text = candidateState(c).text;
    counts.set(text, (counts.get(text) ?? 0) + 1);
  }
  const firstError = all.find((c) => c.error)?.error?.split("\n")[0];
  const failedRun = detail.status === "failed";
  const reason = [...detail.events]
    .reverse()
    .find((e) => e.kind === "error")?.message;
  return (
    <div className="run-problem">
      <p className="problem-title">
        {failedRun
          ? "The run stopped before it produced a robot."
          : `None of the ${all.length} rewards produced a robot Claude could judge.`}
      </p>
      {(failedRun ? reason : null) && <p>Reason: {reason}</p>}
      {all.length > 0 && (
        <p>
          What happened:{" "}
          {[...counts]
            .map(([text, n]) => `${n} × ${text.toLowerCase()}`)
            .join(", ")}
          .
          {firstError && (
            <>
              {" "}
              First error: <code>{firstError}</code>
            </>
          )}
        </p>
      )}
      <p>
        What to try: run it again (Claude writes different rewards each time),
        or describe the behavior more concretely. The candidates and the full
        errors are under “Explore the run”.
      </p>
      {onRetry && (
        <button className="primary" onClick={() => onRetry(detail.text)}>
          Edit and run again
        </button>
      )}
    </div>
  );
}

// Under the message: the turn's mode and model, and for a follow-up what it refines.
function TurnMeta({ detail, health }: { detail: Detail; health: Health | null }) {
  const followUp = (detail.turn ?? 1) > 1;
  // Why Claude picked this robot (Auto), on the task's first turn.
  const why = !followUp && detail.body && detail.body_reason;
  if (!detail.mode && !followUp && !why && !detail.recorded) return null; // a run from before modes
  const mode = detail.mode ?? "effort";
  const t = detail.target;
  return (
    <p className="turn-meta">
      {followUp && <span className="tag">Follow-up</span>}
      {(detail.mode || !detail.recorded) && (
        <span>
          {modeLabel(mode)} · {modelLabel(detail.model ?? MODE_MODEL[mode])}
          {detail.training_steps != null && ` · ${detail.training_steps / 1_000_000}M steps per candidate`}
        </span>
      )}
      {detail.recorded && <span>{detail.recorded}: real training, video and critique</span>}
      {why && (
        <span className="body-why">
          Using the {bodyLabel(detail.body, health)}: {detail.body_reason}
        </span>
      )}
      {!followUp && detail.body === null && detail.status === "queued" && (
        <span>Claude picks the robot when it starts</span>
      )}
      {t && (
        <span>
          refines{" "}
          <button
            type="button"
            className="link"
            onClick={() =>
              document
                .getElementById(runAnchor(t.request_id))
                ?.scrollIntoView({ block: "start" })
            }
          >
            Turn {t.turn} · {candidateName(t.round_n, t.idx)}
          </button>
          {t.score != null && <> ({t.score.toFixed(1)}/10)</>}
        </span>
      )}
      {followUp && !t && detail.status === "queued" && (
        <span>refines the best candidate when it starts</span>
      )}
      {detail.scene_changed ? <span>new scene, so it trains from scratch</span> : null}
    </p>
  );
}
