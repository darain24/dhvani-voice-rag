"use client";

import {FormEvent, useRef, useState} from "react";

type Chunk = {id: string; text: string; language: string; source_passage_id: string; rerank_score: number; fused_score: number};
type Result = {run_id: string; transcript: string; language: string; answer: string; provider: string; chunks: Chunk[]; guardrail: string; guardrail_reason?: string; timings_ms: Record<string, number>};

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function Home() {
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [status, setStatus] = useState<"idle" | "recording" | "transcribing" | "retrieving" | "done" | "error">("idle");
  const [error, setError] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const parts = useRef<Blob[]>([]);

  async function toggleRecording() {
    if (status === "recording") { recorder.current?.stop(); return; }
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const mediaRecorder = new MediaRecorder(stream, {mimeType: MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : undefined});
      parts.current = [];
      mediaRecorder.ondataavailable = event => parts.current.push(event.data);
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop());
        setStatus("transcribing");
        const body = new FormData();
        body.append("file", new Blob(parts.current, {type: mediaRecorder.mimeType}), "voice.webm");
        try {
          const response = await fetch(`${API}/api/voice/stream`, {method: "POST", body});
          await consumeStream(response);
        } catch (cause) { fail(cause); }
      };
      recorder.current = mediaRecorder; mediaRecorder.start(); setStatus("recording");
    } catch (cause) { fail(cause); }
  }

  async function submit(event: FormEvent) { event.preventDefault(); if (query.trim()) await runQuery(query); }

  async function runQuery(text: string, language?: string) {
    setStatus("retrieving"); setAnswer(""); setResult(null); setError("");
    try {
      const response = await fetch(`${API}/api/query/stream`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({query: text, language})});
      await consumeStream(response);
    } catch (cause) { fail(cause); }
  }

  async function consumeStream(response: Response) {
      if (!response.ok || !response.body) throw new Error("Pipeline request failed");
      const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = "";
      while (true) {
        const {value, done} = await reader.read(); if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const messages = buffer.split("\n\n"); buffer = messages.pop() ?? "";
        for (const message of messages) {
          const event = message.match(/^event: (.+)$/m)?.[1]; const dataLine = message.match(/^data: (.+)$/m)?.[1];
          if (!dataLine) continue; const data = JSON.parse(dataLine);
          if (event === "transcript") {setQuery(data.text); setStatus("retrieving");}
          if (event === "token") setAnswer(current => current + data.text);
          if (event === "result") {setResult(data); setAnswer(data.answer); setStatus("done");}
        }
      }
  }

  function fail(cause: unknown) { setError(cause instanceof Error ? cause.message : "Something went wrong"); setStatus("error"); }

  const total = result ? Object.values(result.timings_ms).reduce((sum, value) => sum + value, 0) : 0;
  return (
    <main>
      <nav><div className="brand"><span className="brandMark">ध्व</span><span>Dhvani</span></div><div className="live"><i /> multilingual RAG</div></nav>
      <section className="hero">
        <p className="eyebrow">SPEAK IN YOUR LANGUAGE · ANSWERS WITH EVIDENCE</p>
        <h1>Ask naturally.<br/><em>Verify everything.</em></h1>
        <p className="lede">Voice-first answers grounded in multilingual Indian-language sources. Every response shows exactly what the system retrieved.</p>
        <form onSubmit={submit} className="askBox">
          <button type="button" className={`mic ${status === "recording" ? "active" : ""}`} onClick={toggleRecording} aria-label={status === "recording" ? "Stop recording" : "Start recording"}>
            <span>{status === "recording" ? "■" : "●"}</span>
          </button>
          <input value={query} onChange={event => setQuery(event.target.value)} placeholder="Ask in English, हिन्दी, or தமிழ்…" aria-label="Question"/>
          <button className="send" disabled={!query.trim() || status === "retrieving"}>Ask <span>↗</span></button>
        </form>
        <div className="stateLine"><StatusDot status={status}/><span>{statusText(status)}</span><span className="languages">EN · HI · TA</span></div>
        {error && <div className="error">{error}</div>}
      </section>

      {(answer || result) && <section className="workspace">
        <article className="answerPanel">
          <header><span className="sectionLabel">GROUNDED ANSWER</span>{result && <span className={`badge ${result.guardrail}`}>{result.guardrail === "passed" ? "✓ checks passed" : "⚠ guardrail fired"}</span>}</header>
          <div className="answer">{answer}<span className={status === "retrieving" ? "cursor" : ""}/></div>
          {result && <footer><span>{result.provider}</span><span>{result.language.toUpperCase()}</span><span>{total.toFixed(0)} ms orchestration</span><a href={`${API}/api/runs/${result.run_id}`} target="_blank">view trace ↗</a></footer>}
        </article>
        <aside className="sources">
          <header><span className="sectionLabel">RETRIEVED EVIDENCE</span><span>{result?.chunks.length ?? 0} passages</span></header>
          {result?.chunks.map((chunk, index) => <div className="source" key={chunk.id}>
            <div className="sourceTop"><b>0{index + 1}</b><span>{chunk.language.toUpperCase()}</span><strong>{Math.round(chunk.rerank_score * 100)}%</strong></div>
            <p>{chunk.text}</p><small>passage {chunk.source_passage_id} · RRF {chunk.fused_score.toFixed(3)}</small>
          </div>)}
        </aside>
      </section>}
      <section className="proof"><div><b>4</b><span>chunking strategies</span></div><div><b>3</b><span>languages, end to end</span></div><div><b>6</b><span>traced graph nodes</span></div><div><b>P50—P100</b><span>measured, never guessed</span></div></section>
    </main>
  );
}

function StatusDot({status}: {status: string}) {return <span className={`statusDot ${status}`}/>;}
function statusText(status: string) {return ({idle: "Ready to listen", recording: "Listening — tap to stop", transcribing: "Saaras is transcribing", retrieving: "Retrieving and checking evidence", done: "Answer grounded", error: "Needs attention"} as Record<string,string>)[status];}
