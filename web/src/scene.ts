// The scene a run trains in (rewardsmith/sim/scene.py), as the board draws it from above.

export type SceneObject = {
  name: string;
  kind: "ball" | "box" | "zone";
  color: string;
  size: number[];
  distance: [number, number]; // metres from the robot's start, drawn fresh every episode
  bearing: [number, number]; // degrees from its starting heading, positive = to its left
  yaw: [number, number];
  movable: boolean;
  mass: number;
};

export type Scene = {
  terrain: "flat" | "rough";
  objects: SceneObject[];
  target?: string | null;
  goal?: string | null;
};

// scene.py COLORS, as CSS.
export const COLORS: Record<string, string> = {
  red: "#db2929",
  green: "#2eb340",
  blue: "#295cdb",
  yellow: "#f2cc1a",
  orange: "#f5801a",
  purple: "#8c40bf",
  pink: "#f273b3",
  cyan: "#1abfd9",
  brown: "#80522e",
  white: "#ebebeb",
  gray: "#808080",
  black: "#141414",
};

// Map coordinates: the robot at (0, 0) facing up the page, so its left is the page's left.
export function point(distance: number, bearing: number): [number, number] {
  const a = (bearing * Math.PI) / 180;
  return [-distance * Math.sin(a), -distance * Math.cos(a)];
}

// The band an object can appear in: distance between its two values, bearing between its two.
// A fixed bearing still gets a thin band, so the distance range shows.
export function band(o: Pick<SceneObject, "distance" | "bearing">): string {
  const [r0, r1] = o.distance;
  let [b0, b1] = o.bearing;
  if (b1 - b0 < 2) [b0, b1] = [b0 - 1, b1 + 1];
  const [x0, y0] = point(r1, b0);
  const [x1, y1] = point(r1, b1);
  const [x2, y2] = point(r0, b1);
  const [x3, y3] = point(r0, b0);
  const large = b1 - b0 > 180 ? 1 : 0;
  // Bearing grows to the left, which is counter-clockwise on the page: SVG sweep flag 0.
  return [
    `M${f(x0)} ${f(y0)}`,
    `A${f(r1)} ${f(r1)} 0 ${large} 0 ${f(x1)} ${f(y1)}`,
    `L${f(x2)} ${f(y2)}`,
    r0 > 0 ? `A${f(r0)} ${f(r0)} 0 ${large} 1 ${f(x3)} ${f(y3)}` : "",
    "Z",
  ].join(" ");
}

// Half the width of the square the map shows: the farthest object plus room for its label.
export function reach(scene: Scene): number {
  const far = Math.max(1, ...scene.objects.map((o) => o.distance[1] + (o.size[0] ?? 0)));
  return Math.ceil(far + 0.5);
}

// What each object is for, in the words the board uses.
export function role(scene: Scene, o: SceneObject): string {
  if (o.name === scene.target && scene.goal) return `target: get it to ${scene.goal}`;
  if (o.name === scene.target) return "target";
  if (o.name === scene.goal) return "goal";
  return o.movable ? "can be pushed" : "fixed";
}

const f = (v: number) => (Math.round(v * 1000) / 1000).toString();

// "1.0–1.5 m away, 30° right to 30° left", or "2 m away, straight ahead" when fixed.
export function where(o: Pick<SceneObject, "distance" | "bearing">): string {
  const [d0, d1] = o.distance;
  const [b0, b1] = o.bearing;
  const side = (b: number) => (b === 0 ? "straight ahead" : `${Math.abs(b)}° ${b < 0 ? "right" : "left"}`);
  const far = d0 === d1 ? `${d0} m away` : `${d0}–${d1} m away`;
  return `${far}, ${b0 === b1 ? side(b0) : `${side(b0)} to ${side(b1)}`}`;
}
