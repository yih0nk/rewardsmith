import { PointerEvent, useEffect, useMemo, useState } from "react";
import { artifactUrl } from "../api";
import { Playhead } from "../playback";
import { Explain } from "../explain";
import {
  Xray,
  XrayRow,
  flooredSteps,
  formatValue,
  largest,
  polyline,
  rows as orderRows,
  secondsAt,
  stepAt,
} from "../xray";

const W = 600;
const H = 28;

// Under the video: every reward term at every step of it, with a cursor that follows
// playback (the video or the 3D replay). Click or drag a strip to jump there.
export default function RewardXray({
  path,
  video,
}: {
  path: string;
  video: Playhead | null;
}) {
  const [data, setData] = useState<Xray | null>(null);
  const [failed, setFailed] = useState(false);
  const [step, setStep] = useState(0);

  useEffect(() => {
    let live = true;
    setData(null);
    setFailed(false);
    fetch(artifactUrl(path))
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((x: Xray) => live && setData(x))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [path]);

  // Follow the video: every frame while it plays, and on any seek while paused.
  useEffect(() => {
    if (!video || !data) return;
    let frame = 0;
    const sync = () => setStep(stepAt(data, video.currentTime));
    const loop = () => {
      sync();
      frame = requestAnimationFrame(loop);
    };
    const start = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(loop);
    };
    const stop = () => cancelAnimationFrame(frame);
    video.addEventListener("play", start);
    video.addEventListener("pause", stop);
    video.addEventListener("seeked", sync);
    if (!video.paused) start();
    sync();
    return () => {
      stop();
      video.removeEventListener("play", start);
      video.removeEventListener("pause", stop);
      video.removeEventListener("seeked", sync);
    };
  }, [video, data]);

  const terms = useMemo(() => (data ? orderRows(data) : []), [data]);
  const floored = useMemo(() => (data ? flooredSteps(data) : []), [data]);

  if (failed) return null;
  if (!data) return <p className="xray-wait subtle">Loading the reward x-ray…</p>;
  const n = data.paid.length;
  if (n === 0) return null;

  const seek = (e: PointerEvent<SVGSVGElement>) => {
    if (e.type === "pointermove" && e.buttons !== 1) return;
    const box = e.currentTarget.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    const target = Math.round(frac * (n - 1));
    setStep(target);
    if (video) video.currentTime = secondsAt(data, target);
  };

  const own = terms.filter((r) => !r.stock);
  const stock = terms.filter((r) => r.stock);
  const freeShare = floored.filter(Boolean).length / n;
  const strip = (row: XrayRow, shade = false) => (
    <Strip key={row.key} row={row} step={step} n={n} shade={shade ? floored : null} onSeek={seek} />
  );

  return (
    <section className="xray" aria-label="Reward x-ray">
      <header className="xray-head">
        <h4 className="xray-title">
          <Explain term="xray">Reward x-ray</Explain>
        </h4>
        <span className="xray-time num">
          {secondsAt(data, step).toFixed(2)} s · step {step + 1} of {n}
        </span>
      </header>
      <div className="xray-rows">
        {strip({ key: "paid", label: "paid to PPO", values: data.paid, stock: false }, data.floor)}
        {own.map((r) => strip(r))}
      </div>
      {stock.length > 0 && (
        <details className="xray-stock">
          <summary>
            Stock gait terms <span className="subtle">({stock.length}, added by the trainer)</span>
          </summary>
          <div className="xray-rows">{stock.map((r) => strip(r))}</div>
        </details>
      )}
      {!video && (
        <input
          className="xray-scrub"
          type="range"
          min={0}
          max={n - 1}
          value={step}
          onChange={(e) => setStep(Number(e.target.value))}
          aria-label="Step"
        />
      )}
      <p className="xray-note subtle">
        Each strip is scaled to its own largest value; the line through the middle is zero.
        {data.floor && freeShare > 0 && (
          <>
            {" "}
            In the shaded {Math.round(freeShare * 100)}% of the clip the terms summed below zero, so
            the reward floor paid nothing: whatever the robot did there cost it nothing.
          </>
        )}
      </p>
    </section>
  );
}

function Strip({
  row,
  step,
  n,
  shade,
  onSeek,
}: {
  row: XrayRow;
  step: number;
  n: number;
  shade: boolean[] | null;
  onSeek: (e: PointerEvent<SVGSVGElement>) => void;
}) {
  const scale = largest(row.values);
  const x = n === 1 ? 0 : (step / (n - 1)) * W;
  const bands: [number, number][] = [];
  if (shade) {
    let start = -1;
    shade.forEach((on, i) => {
      if (on && start < 0) start = i;
      if ((!on || i === n - 1) && start >= 0) {
        bands.push([start, on ? i : i - 1]);
        start = -1;
      }
    });
  }
  const at = (i: number) => (n === 1 ? 0 : (i / (n - 1)) * W);
  return (
    <div className={`xray-row ${row.key === "paid" ? "paid" : ""}`}>
      <span className="xray-name" title={row.key}>
        {row.label}
      </span>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        onPointerDown={onSeek}
        onPointerMove={onSeek}
        role="presentation"
      >
        {bands.map(([a, b]) => (
          <rect key={a} className="xray-free" x={at(a)} y={0} width={Math.max(1, at(b) - at(a))} height={H} />
        ))}
        <line className="xray-zero" x1={0} x2={W} y1={H / 2} y2={H / 2} />
        <polyline className="xray-line" points={polyline(row.values, scale, W, H)} />
        <line className="xray-cursor" x1={x} x2={x} y1={0} y2={H} />
      </svg>
      <span className={`xray-value num ${row.values[step] < 0 ? "negative" : ""}`}>
        {formatValue(row.values[step] ?? 0)}
      </span>
    </div>
  );
}
