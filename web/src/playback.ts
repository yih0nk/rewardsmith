// What the reward x-ray follows: the rollout video, or the 3D replay's clock. Both have a
// currentTime you can set and fire "play", "pause" and "seeked".
export interface Playhead {
  currentTime: number;
  readonly paused: boolean;
  addEventListener(type: "play" | "pause" | "seeked", listener: () => void): void;
  removeEventListener(type: "play" | "pause" | "seeked", listener: () => void): void;
}

// A looping clock for the 3D replay, driven by the browser's clock instead of a media file.
export class Clock extends EventTarget implements Playhead {
  private offset = 0; // seconds into the clip when the clock last started or was set
  private since = 0; // performance.now() at that moment
  private running = false;
  private speed = 1;

  constructor(
    readonly duration: number,
    private readonly now: () => number = () => performance.now(),
  ) {
    super();
  }

  get paused(): boolean {
    return !this.running;
  }

  get rate(): number {
    return this.speed;
  }

  set rate(value: number) {
    this.offset = this.currentTime;
    this.since = this.now();
    this.speed = value;
  }

  get currentTime(): number {
    if (!this.running || this.duration <= 0) return this.offset;
    const t = this.offset + ((this.now() - this.since) / 1000) * this.speed;
    return t % this.duration;
  }

  set currentTime(seconds: number) {
    this.offset = Math.min(Math.max(0, seconds), this.duration);
    this.since = this.now();
    this.dispatchEvent(new Event("seeked"));
  }

  play(): void {
    if (this.running) return;
    this.since = this.now();
    this.running = true;
    this.dispatchEvent(new Event("play"));
  }

  pause(): void {
    if (!this.running) return;
    this.offset = this.currentTime;
    this.running = false;
    this.dispatchEvent(new Event("pause"));
  }
}
