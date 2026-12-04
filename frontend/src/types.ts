/** How chunks are ranked for a query. */
export type SearchMode = "bm25" | "embeddings" | "hybrid";

/** A function, method or class extracted from a Python file. */
export interface Chunk {
  file_path: string;
  kind: "function" | "method" | "class";
  qualified_name: string;
  docstring: string | null;
  start_line: number;
  end_line: number;
  code: string;
}

/** A chunk together with its score for the query. */
export interface SearchResult {
  chunk: Chunk;
  score: number;
}

/** Search results that fit in a token budget, as `/api/context` returns them. */
export interface RetrievedContext {
  text: string;
  results: SearchResult[];
  tokens: number;
}
