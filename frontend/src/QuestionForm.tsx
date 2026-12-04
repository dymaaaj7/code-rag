import { useState } from "react";
import type { SubmitEvent } from "react";

import type { SearchMode } from "./types";

/** Properties of {@link QuestionForm}. */
interface QuestionFormProps {
  /** Called with the question and the search mode when the form is sent. */
  onSubmit: (question: string, mode: SearchMode) => void;

  /** Whether an answer is still being generated, so the form must wait. */
  busy: boolean;
}

/** Form with the question and the search mode. */
export function QuestionForm({ onSubmit, busy }: QuestionFormProps) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");

  function handleSubmit(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit(question, mode);
  }

  return (
    <form onSubmit={handleSubmit}>
      <textarea
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        placeholder="How are passwords checked?"
        rows={3}
        aria-label="Question"
      />
      <div className="controls">
        <label>
          Search
          <select
            value={mode}
            onChange={(event) => setMode(event.target.value as SearchMode)}
          >
            <option value="hybrid">hybrid</option>
            <option value="bm25">bm25 (keywords)</option>
            <option value="embeddings">embeddings (meaning)</option>
          </select>
        </label>
        <button type="submit" disabled={busy || !question.trim()}>
          {busy ? "Answering…" : "Ask"}
        </button>
      </div>
    </form>
  );
}
