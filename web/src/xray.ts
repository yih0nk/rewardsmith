// The reward x-ray's data (rewardsmith/sim/xray.py): every reward term at every step of
// the filmed rollout. These helpers are kept free of React so the tests can check them.

export type Xray = {
  dt: number;
  terms: Record<string, number[]>;
  paid: number[];
  floor: boolean;
};

export type XrayRow = {
  key: string;
  label: string;
  values: number[];
  stock: boolean;
};

const STOCK_PREFIX = "stock_";

// Video frame 0 is the reset pose; frame i + 1 shows the robot after step i.
export function stepAt(x: Xray, seconds: number): number {
  const last = x.paid.length - 1;
  if (last < 0) return 0;
  return Math.min(last, Math.max(0, Math.round(seconds / x.dt) - 1));
}

export function secondsAt(x: Xray, step: number): number {
  return (step + 1) * x.dt;
}

// The terms the reward writer wrote, biggest share of the episode first, then the stock gait
// terms the trainer adds underneath.
export function rows(x: Xray): XrayRow[] {
  const size = (v: number[]) => v.reduce((sum, n) => sum + Math.abs(n), 0);
  return Object.entries(x.terms)
    .map(([key, values]) => ({
      key,
      label: (key.startsWith(STOCK_PREFIX) ? key.slice(STOCK_PREFIX.length) : key).replaceAll("_", " "),
      values,
      stock: key.startsWith(STOCK_PREFIX),
    }))
    .sort((a, b) => Number(a.stock) - Number(b.stock) || size(b.values) - size(a.values));
}

// Steps where the terms summed below zero: with the floor on, PPO was paid 0 there,
// so whatever the robot did in them cost it nothing.
export function flooredSteps(x: Xray): boolean[] {
  const names = Object.keys(x.terms);
  return x.paid.map((_, i) => names.reduce((sum, k) => sum + (x.terms[k][i] ?? 0), 0) < 0);
}

// One polyline's points for values scaled to ±scale, in a width × height box with zero
// in the middle.
export function polyline(values: number[], scale: number, width: number, height: number): string {
  const n = values.length;
  if (n === 0) return "";
  const mid = height / 2;
  const half = height / 2 - 1;
  return values
    .map((v, i) => {
      const x = n === 1 ? 0 : (i / (n - 1)) * width;
      const y = mid - (scale > 0 ? (v / scale) * half : 0);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function largest(values: number[]): number {
  return values.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
}

export function formatValue(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  const text = a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : v.toPrecision(2);
  return v > 0 ? `+${text}` : text;
}
