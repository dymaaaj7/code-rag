import type { ReactNode } from "react";

import type { SearchResult } from "./types";

/** A citation the LLM puts after each claim, e.g. `shop/auth.py:10-24`. */
const CITATION = /([\w./-]+\.py):(\d+)-(\d+)/g;

/** Properties of {@link Answer}. */
interface AnswerProps {
  /** The answer so far, growing while it is streamed. */
  text: string;

  /** The chunks the LLM got, which the citations point to. */
  results: SearchResult[];
}

/** The LLM's answer, with each citation linked to the chunk it cites. */
export function Answer({ text, results }: AnswerProps) {
  const parts: ReactNode[] = [];
  let end = 0;
  for (const match of text.matchAll(CITATION)) {
    const [citation, path, first, last] = match;
    const index = results.findIndex(
      ({ chunk }) =>
        chunk.file_path === path &&
        chunk.start_line <= Number(last) &&
        Number(first) <= chunk.end_line,
    );
    parts.push(text.slice(end, match.index));
    parts.push(
      index === -1 ? (
        citation
      ) : (
        <a key={match.index} href={`#chunk-${index}`}>
          {citation}
        </a>
      ),
    );
    end = match.index + citation.length;
  }
  parts.push(text.slice(end));

  return (
    <section>
      <h2>Answer</h2>
      <p className="answer">{parts}</p>
    </section>
  );
}
