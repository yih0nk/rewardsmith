import { ComponentType, useEffect, useMemo, useState } from "react";
import { Clock, Playhead } from "../playback";
import RolloutVideo from "./RolloutVideo";
import type { Replay } from "./Replay3D";

type Loaded = {
  replay: Replay;
  meshes: Record<string, { v: number[]; f: number[] }>;
  View: ComponentType<{ replay: Replay; meshes: Loaded["meshes"]; clock: Clock }>;
};

const SPEEDS = [0.25, 0.5, 1];

// The stage's two views of one rollout: the rendered video, and (when the run saved one) a
// 3D replay you can orbit. Both stay on the same moment when you switch, and onPlayhead
// tells the reward x-ray which one to follow.
export default function RolloutView({
  src,
  replayPath,
  onPlayhead,
}: {
  src: string;
  replayPath?: string | null;
  onPlayhead: (p: Playhead | null) => void;
}) {
  const [view, setView] = useState<"video" | "3d">("video");
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [failed, setFailed] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState(1);
  const clock = useMemo(() => {
    if (!loaded) return null;
    const c = new Clock(loaded.replay.frames.length * loaded.replay.dt);
    if (video) c.currentTime = video.currentTime; // before the replay mounts, so its camera starts on the robot
    return c;
  }, [loaded]); // the video only matters when the clock is made

  useEffect(() => {
    onPlayhead(view === "3d" ? clock : video);
  }, [view, clock, video, onPlayhead]);

  useEffect(() => {
    if (!clock) return;
    const sync = () => setPaused(clock.paused);
    clock.addEventListener("play", sync);
    clock.addEventListener("pause", sync);
    return () => {
      clock.removeEventListener("play", sync);
      clock.removeEventListener("pause", sync);
    };
  }, [clock]);

  // Hand the moment over when the view changes, so both show the same step.
  useEffect(() => {
    if (view !== "3d" || !clock) return;
    if (video) {
      clock.currentTime = video.currentTime;
      video.pause();
    }
    clock.play();
    return () => {
      const running = !clock.paused;
      if (video) video.currentTime = clock.currentTime;
      clock.pause();
      if (running) void video?.play().catch(() => undefined);
    };
  }, [view, clock, video]);

  const open3d = () => {
    setView("3d");
    if (loaded || !replayPath) return;
    import("./Replay3D")
      .then(async (mod) => {
        const data = await mod.loadReplay(replayPath);
        setLoaded({ ...data, View: mod.default });
      })
      .catch(() => setFailed(true));
  };

  return (
    <>
      <div className={view === "3d" ? "view-hidden" : "view-video"}>
        <RolloutVideo src={src} onVideo={setVideo} />
      </div>
      {view === "3d" &&
        (loaded && clock ? (
          <loaded.View replay={loaded.replay} meshes={loaded.meshes} clock={clock} />
        ) : (
          <div className="well-empty" role="status">
            <strong>{failed ? "The 3D replay didn't load" : "Loading the 3D replay…"}</strong>
            {failed && <span>The video still shows the run.</span>}
          </div>
        ))}
      {replayPath && (
        <div className="view-switch" role="group" aria-label="How to show the run">
          <button aria-pressed={view === "video"} onClick={() => setView("video")}>
            Video
          </button>
          <button aria-pressed={view === "3d"} onClick={open3d}>
            3D
          </button>
        </div>
      )}
      {view === "3d" && clock && (
        <div className="replay-controls">
          <button onClick={() => (clock.paused ? clock.play() : clock.pause())}>
            {paused ? "Play" : "Pause"}
          </button>
          {SPEEDS.map((s) => (
            <button
              key={s}
              aria-pressed={speed === s}
              onClick={() => {
                clock.rate = s;
                setSpeed(s);
              }}
            >
              {s}×
            </button>
          ))}
        </div>
      )}
    </>
  );
}
