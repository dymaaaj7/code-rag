import { useState } from "react";

import { Answer } from "./Answer";
import { ChunkList } from "./ChunkList";
import { QuestionForm } from "./QuestionForm";
import type { RetrievedContext, SearchMode, SearchResult } from "./types";

/** The page: a question, the streamed answer, and the code it is based on. */
export function App() {
  const [results, setResults] = useState<SearchResult[]>([]);
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function askQuestion(question: string, mode: SearchMode) {
    setResults([]);
    setAnswer("");
    setError(null);
    setBusy(true);
    const request = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode }),
    };
    try {
      const contextResponse = await fetch("/api/context", request);
      if (!contextResponse.ok) {
        throw new Error(await getErrorMessage(contextResponse));
      }
      const context: RetrievedContext = await contextResponse.json();
      if (context.results.length === 0) {
        throw new Error("No code matches the question.");
      }
      setResults(context.results);

      const answerResponse = await fetch("/api/ask", request);
      if (!answerResponse.ok || answerResponse.body === null) {
        throw new Error(await getErrorMessage(answerResponse));
      }
      const stream = answerResponse.body.pipeThrough(new TextDecoderStream());
      for await (const part of stream) {
        setAnswer((previous) => previous + part);
      }
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main>
      <h1>code-rag</h1>
      <p>Ask a question about the repository.</p>
      <QuestionForm onSubmit={askQuestion} busy={busy} />
      {error !== null && <p className="error">{error}</p>}
      {busy && answer === "" && <p className="status">Searching the code…</p>}
      {answer !== "" && <Answer text={answer} results={results} />}
      {results.length > 0 && <ChunkList results={results} />}
    </main>
  );
}

async function getErrorMessage(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  const detail = body?.detail;

  return typeof detail === "string" ? detail : `Request failed: ${response.status}`;
}
