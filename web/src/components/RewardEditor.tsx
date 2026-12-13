import { KeyboardEvent, useState } from "react";

// The candidate's reward, and a way to edit it. "Train my edit" queues a follow-up turn whose
// first round trains exactly this reward, so you can test your own idea against Claude's.
export default function RewardEditor({
  source,
  onTrain,
}: {
  source: string;
  onTrain: (source: string) => Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState(source);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  if (!open) {
    return (
      <>
        <pre className="code">{source}</pre>
        <button type="button" className="refine edit-reward" onClick={() => setOpen(true)}>
          Edit and train
        </button>
      </>
    );
  }

  // Tab indents, as in an editor; Shift+Tab still moves focus out.
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Tab" || e.shiftKey) return;
    e.preventDefault();
    const el = e.currentTarget;
    const { selectionStart: a, selectionEnd: b } = el;
    const next = code.slice(0, a) + "    " + code.slice(b);
    setCode(next);
    requestAnimationFrame(() => el.setSelectionRange(a + 4, a + 4));
  };

  const train = async () => {
    if (code.trim() === source.trim()) {
      setMessage("Change the reward first: this is the same code that already trained.");
      return;
    }
    setBusy(true);
    setMessage("");
    try {
      await onTrain(code);
      setOpen(false);
    } catch (error) {
      setMessage(String(error).replace(/^Error: /, ""));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="reward-editor">
      <label className="subtle" htmlFor="reward-edit">
        Your version. It trains as a new turn, on from this candidate's policy, and the critic scores it like
        Claude's.
      </label>
      <textarea
        id="reward-edit"
        className="code"
        value={code}
        spellCheck={false}
        rows={Math.min(30, code.split("\n").length + 1)}
        onChange={(e) => {
          setCode(e.target.value);
          setMessage("");
        }}
        onKeyDown={onKey}
      />
      {message && (
        <p className="error" role="alert">
          {message}
        </p>
      )}
      <div className="reward-editor-actions">
        <button type="button" className="primary" onClick={train} aria-busy={busy}>
          {busy ? "Queuing…" : "Train my edit"}
        </button>
        <button
          type="button"
          className="refine plain"
          onClick={() => {
            setOpen(false);
            setCode(source);
            setMessage("");
          }}
        >
          Cancel
        </button>
      </div>
    </div>
  );
}
