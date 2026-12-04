import type { SearchResult } from "./types";

/** Properties of {@link ChunkList}. */
interface ChunkListProps {
  /** The chunks the LLM got, best first. */
  results: SearchResult[];
}

/** The code the LLM got, one block per chunk, each a target of citations. */
export function ChunkList({ results }: ChunkListProps) {
  return (
    <section>
      <h2>Code given to the LLM</h2>
      {results.map(({ chunk }, index) => (
        <article
          key={`${chunk.file_path}:${chunk.start_line}`}
          id={`chunk-${index}`}
          className="chunk"
        >
          <h3>
            <code>
              {chunk.file_path}:{chunk.start_line}-{chunk.end_line}
            </code>{" "}
            {chunk.kind} {chunk.qualified_name}
          </h3>
          <pre>
            <code>{chunk.code}</code>
          </pre>
        </article>
      ))}
    </section>
  );
}
