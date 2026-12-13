import { COLORS, Scene, band, point, reach, role, where } from "../scene";

// The scene from above, ready as soon as the scene writer is done, before anything trains.
// Each object is drawn as the band it can appear in: a new spot is drawn every episode.
export default function SceneMap({ scene }: { scene: Scene }) {
  const r = reach(scene);
  const rings = Array.from({ length: r }, (_, i) => i + 1);
  return (
    <figure className="scene-map">
      <svg
        viewBox={`${-r} ${-r} ${2 * r} ${2 * r}`}
        style={{ fontSize: r * 0.09 }} // labels stay one size, however far the map reaches
        role="img"
        aria-label={`Top-down map: ${scene.objects.map((o) => `${o.name}, ${o.distance[0]} to ${o.distance[1]} m away`).join("; ")}`}
      >
        {rings.map((m) => (
          <circle key={m} className="ring" r={m} />
        ))}
        <line className="ring" x1={0} y1={-r} x2={0} y2={r} />
        <line className="ring" x1={-r} y1={0} x2={r} y2={0} />
        {rings.map((m) => (
          <text key={m} className="ring-label" x={r * 0.015} y={-m + r * 0.08}>
            {m} m
          </text>
        ))}
        {scene.objects.map((o) => {
          const color = COLORS[o.color] ?? COLORS.gray;
          const mid = point((o.distance[0] + o.distance[1]) / 2, (o.bearing[0] + o.bearing[1]) / 2);
          const size = o.size[0] ?? 0.2;
          return (
            <g key={o.name}>
              <path className="spawn" d={band(o)} fill={color} stroke={color} />
              {o.kind === "box" ? (
                <rect
                  className="obj"
                  x={mid[0] - (o.size[0] ?? 0.2) / 2}
                  y={mid[1] - (o.size[1] ?? 0.2) / 2}
                  width={o.size[0] ?? 0.2}
                  height={o.size[1] ?? 0.2}
                  fill={color}
                />
              ) : (
                <circle
                  className={o.kind === "zone" ? "obj zone" : "obj"}
                  cx={mid[0]}
                  cy={mid[1]}
                  r={size}
                  fill={color}
                />
              )}
              <text className="obj-label" x={mid[0] + size + 0.1} y={mid[1] + 0.08}>
                {o.name}
              </text>
            </g>
          );
        })}
        {/* The robot at its start, nose up the page. */}
        <path className="robot" d="M0 -0.32 L0.17 0.22 L-0.17 0.22 Z" />
      </svg>
      <figcaption>
        <ul>
          {scene.objects.map((o) => (
            <li key={o.name}>
              <span className="swatch" style={{ background: COLORS[o.color] ?? COLORS.gray }} aria-hidden="true" />
              <strong>{o.name}</strong> {o.color} {o.kind}, {where(o)}; {role(scene, o)}
            </li>
          ))}
        </ul>
        <span className="subtle">
          The triangle is the robot at its start, facing up. Shaded bands are where each object can appear:
          every episode draws a new spot, so the policy has to learn the skill rather than one position.
          {scene.terrain === "rough" ? " The ground is rough (bumps up to 5 cm)." : ""}
        </span>
      </figcaption>
    </figure>
  );
}
