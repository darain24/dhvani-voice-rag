"use client";

import {FormEvent, useRef, useState} from "react";

type Chunk = {id: string; text: string; language: string; source_passage_id: string; rerank_score: number; fused_score: number};
type Result = {run_id: string; transcript: string; language: string; answer: string; provider: string; transcription_provider?: string; retrieval_tier?: string; chunks: Chunk[]; guardrail: string; guardrail_reason?: string; timings_ms: Record<string, number>};

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8001";
const LANGUAGES = [
  ["", "Auto language"], ["en", "English"], ["hi", "हिन्दी"], ["ta", "தமிழ்"],
  ["te", "తెలుగు"], ["bn", "বাংলা"], ["gu", "ગુજરાતી"], ["mr", "मराठी"],
  ["kn", "ಕನ್ನಡ"], ["ml", "മലയാളം"], ["pa", "ਪੰਜਾਬੀ"],
] as const;

const SUGGESTIONS: Record<string, string[]> = {
  en: ["What is a corporation?", "What is the definition of honesty or integrity?", "Why did Rachel Carson write An Obligation to Endure?"],
  hi: ["कॉर्पोरेशन क्या है?", "ईमानदारी या सच्चाई की परिभाषा क्या है?", "रेचल कार्सन ने सहने का दायित्व क्यों लिखा?"],
  ta: ["ஒரு நிறுவனம் என்பது என்ன?", "நேர்மை என்பதன் வரையறை என்ன?", "ரேச்சல் கார்சன் ஏன் தாங்க வேண்டிய கடமை என்பதை எழுதினார்?"],
  te: ["కార్పొరేషన్ అంటే ఏమిటి?", "నిజాయితీ లేదా సమగ్రత నిర్వచనం ఏమిటి?", "రాచెల్ కార్సన్ సహించాల్సిన బాధ్యతను ఎందుకు వ్రాశారు?"],
  bn: ["কর্পোরেশন কী?", "সততা বা ন্যায়পরায়ণতার সংজ্ঞা কী?", "র‍্যাচেল কারসন কেন সহ্য করার বাধ্যবাধকতা লিখেছিলেন?"],
  gu: ["કોર્પોરેશન શું છે?", "પ્રામાણિકતા અથવા સત્યનિષ્ઠાની વ્યાખ્યા શું છે?", "રશેલ કાર્સને સહન કરવાની જવાબદારી શા માટે લખી?"],
  mr: ["कॉर्पोरेशन म्हणजे काय?", "प्रामाणिकपणा किंवा सचोटीची व्याख्या काय आहे?", "रॅचेल कार्सनने सहन करण्याचे दायित्व का लिहिले?"],
  kn: ["ಕಾರ್ಪೊರೇಷನ್ ಎಂದರೇನು?", "ಪ್ರಾಮಾಣಿಕತೆ ಅಥವಾ ಸಮಗ್ರತೆಯ ವ್ಯಾಖ್ಯಾನವೇನು?", "ರಾಚೆಲ್ ಕಾರ್ಸನ್ ಸಹಿಸಿಕೊಳ್ಳುವ ಬಾಧ್ಯತೆಯನ್ನು ಏಕೆ ಬರೆದರು?"],
  ml: ["ഒരു കോർപ്പറേഷൻ എന്താണ്?", "സത്യസന്ധതയുടെ നിർവചനം എന്താണ്?", "റേച്ചൽ കാർസൺ സഹിക്കാനുള്ള ബാധ്യത എഴുതിയത് എന്തുകൊണ്ട്?"],
  pa: ["ਕਾਰਪੋਰੇਸ਼ਨ ਕੀ ਹੈ?", "ਇਮਾਨਦਾਰੀ ਜਾਂ ਸੱਚਾਈ ਦੀ ਪਰਿਭਾਸ਼ਾ ਕੀ ਹੈ?", "ਰੇਚਲ ਕਾਰਸਨ ਨੇ ਸਹਿਣ ਦੀ ਜ਼ਿੰਮੇਵਾਰੀ ਕਿਉਂ ਲਿਖੀ?"],
};

const AUTO_SUGGESTIONS = [
  ["en", SUGGESTIONS.en[0]],
  ["hi", SUGGESTIONS.hi[1]],
  ["ta", SUGGESTIONS.ta[2]],
  ["bn", SUGGESTIONS.bn[0]],
] as const;

// Published from backend/artifacts/retrieval_quality_10lang.json (50 labelled queries).
const RETRIEVAL_METRICS = [
  {value: "96%", label: "Hit@5", detail: "48 / 50 queries", tone: "sun"},
  {value: "100%", label: "Language precision", detail: "top-result match", tone: "sea"},
  {value: "87.9", unit: "ms", label: "Retrieval P50", detail: "median latency", tone: "coral"},
  {value: "117.3", unit: "ms", label: "Retrieval P90", detail: "90th percentile", tone: "palmTone"},
] as const;

export default function Home() {
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [status, setStatus] = useState<"idle" | "recording" | "transcribing" | "retrieving" | "done" | "error">("idle");
  const [error, setError] = useState("");
  const [selectedLanguage, setSelectedLanguage] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const parts = useRef<Blob[]>([]);
  const queryInput = useRef<HTMLInputElement | null>(null);
  const requestInFlight = useRef(false);
  const recordingStarting = useRef(false);

  async function toggleRecording() {
    if (status === "recording") { recorder.current?.stop(); return; }
    if (requestInFlight.current || recordingStarting.current) return;
    recordingStarting.current = true;
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const mediaRecorder = new MediaRecorder(stream, {mimeType: MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : undefined});
      parts.current = [];
      mediaRecorder.ondataavailable = event => parts.current.push(event.data);
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach(track => track.stop());
        if (requestInFlight.current) return;
        const body = new FormData();
        const mimeType = mediaRecorder.mimeType || parts.current[0]?.type || "audio/webm";
        const audio = new Blob(parts.current.filter(part => part.size > 0), {type: mimeType});
        if (!audio.size) { fail(new Error("No audio was recorded. Please try again.")); return; }
        requestInFlight.current = true;
        setStatus("transcribing");
        body.append("file", audio, `voice.${audioExtension(mimeType)}`);
        try {
          const response = await fetch(`${API}/api/voice/stream`, {method: "POST", body});
          await consumeStream(response);
        } catch (cause) { fail(cause); }
        finally { requestInFlight.current = false; }
      };
      recorder.current = mediaRecorder; mediaRecorder.start(); setStatus("recording");
    } catch (cause) { fail(cause); }
    finally { recordingStarting.current = false; }
  }

  async function submit(event: FormEvent) { event.preventDefault(); if (query.trim() && !requestInFlight.current) await runQuery(query, selectedLanguage || undefined); }

  async function runQuery(text: string, language?: string) {
    if (requestInFlight.current) return;
    requestInFlight.current = true;
    setStatus("retrieving"); setAnswer(""); setResult(null); setError("");
    try {
      const response = await fetch(`${API}/api/query/stream`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({query: text, language})});
      await consumeStream(response);
    } catch (cause) { fail(cause); }
    finally { requestInFlight.current = false; }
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
          if (event === "error") throw new Error(data.message ?? "Pipeline failed");
          if (event === "transcript") {setQuery(data.text); setSelectedLanguage(data.language); setStatus("retrieving");}
          if (event === "token") setAnswer(current => current + data.text);
          if (event === "result") {setResult(data); setAnswer(data.answer); setStatus("done");}
        }
      }
  }

  function fail(cause: unknown) { setError(cause instanceof Error ? cause.message : "Something went wrong"); setStatus("error"); }

  function chooseSuggestion(text: string, language: string) {
    setQuery(text);
    setSelectedLanguage(language);
    setError("");
    requestAnimationFrame(() => queryInput.current?.focus());
  }

  const total = result ? Object.values(result.timings_ms).reduce((sum, value) => sum + value, 0) : 0;
  const suggestions = selectedLanguage
    ? SUGGESTIONS[selectedLanguage].map(text => [selectedLanguage, text] as const)
    : AUTO_SUGGESTIONS;
  return (
    <main>
      <div className="aurora" aria-hidden="true"><i className="orb orbOne"/><i className="orb orbTwo"/><i className="orb orbThree"/></div>
      <nav>
        <div className="brand"><span className="brandMark"><i/><b>ध्व</b></span><span>Dhvani<small>Multilingual RAG</small></span></div>
        <div className="navCenter"><span>Voice-first RAG</span><i/><span>10 Indian languages</span><i/><span>Evidence included</span></div>
        <div className="live"><i /> system online</div>
      </nav>
      <section className="appShell">
        <section className="questionPane">
          <div className="heroIntro">
          <div className="heroCopy">
            <p className="eyebrow"><span/>Voice-first · Multilingual intelligence</p>
            <h1>Ask India.<br/><em>Find clarity.</em></h1>
            <p className="lede">Speak or type naturally. Dhvani searches multilingual sources, checks what it finds, and shows the evidence behind every answer.</p>
            <div className="trustRow"><span>Grounded answers</span><span>Source-level citations</span><span>Voice first</span></div>
          </div>
          </div>
          <form onSubmit={submit} className="askBox">
            <div className="composerMain">
              <button type="button" className={`mic ${status === "recording" ? "active" : ""}`} onClick={toggleRecording} disabled={status === "transcribing" || status === "retrieving"} aria-label={status === "recording" ? "Stop recording" : "Start recording"}>
                <span className="micGlyph"><i/></span>
              </button>
              <input ref={queryInput} value={query} onChange={event => setQuery(event.target.value)} placeholder="Ask in your own language…" aria-label="Question"/>
              <button className="send" disabled={!query.trim() || status === "retrieving" || status === "transcribing"}><span>Ask</span><i>↗</i></button>
            </div>
            <div className="composerMeta">
              <label><span>Language</span><select value={selectedLanguage} onChange={event => setSelectedLanguage(event.target.value)} aria-label="Question language">
                {LANGUAGES.map(([code, name]) => <option key={code || "auto"} value={code}>{name}</option>)}
              </select></label>
              <div className="stateLine"><StatusDot status={status}/><span>{statusText(status)}</span></div>
              <span className="privacy">Secure processing</span>
            </div>
          </form>
          <div className="suggestions">
            <div className="suggestionLabel"><span>Try asking</span><i/></div>
            <div className="suggestionRail">
              {suggestions.map(([language, text]) => <button type="button" key={`${language}-${text}`} onClick={() => chooseSuggestion(text, language)}><span>{text}</span><small>{language.toUpperCase()}</small></button>)}
            </div>
          </div>
          {error && <div className="error">{error}</div>}
          <section className="analytics" aria-label="Measured retrieval analytics">
            <header>
              <span><i/>Retrieval analytics</span>
              <small>50-query labelled evaluation</small>
            </header>
            <div className="metricGrid">
              {RETRIEVAL_METRICS.map(metric => <article className={`metric ${metric.tone}`} key={metric.label}>
                <div><strong>{metric.value}</strong>{"unit" in metric && <b>{metric.unit}</b>}</div>
                <span>{metric.label}</span>
                <small>{metric.detail}</small>
              </article>)}
            </div>
            <footer><span>100,170 indexed chunks</span><i/><span>10 languages</span><i/><span>Measured offline</span></footer>
          </section>
        </section>

        <section className={`responsePane ${answer || result ? "hasAnswer" : ""}`} aria-live="polite">
          {answer || result ? <section className="workspace">
            <article className="answerPanel">
              <header><span className="sectionLabel"><i/>Grounded answer</span>{result && <span className={`badge ${result.guardrail}`}>{result.guardrail === "passed" ? "✓ checks passed" : "⚠ guardrail fired"}</span>}</header>
              <div className="answer">{answer}<span className={status === "retrieving" ? "cursor" : ""}/></div>
              {result && <footer><span>LLM {result.provider}</span>{result.transcription_provider && <span>STT {result.transcription_provider}</span>}<span>INDEX {result.retrieval_tier ?? "primary"}</span><span>{result.language.toUpperCase()}</span><span>{total.toFixed(0)} ms</span></footer>}
            </article>
            <aside className="sources">
              <header><span className="sectionLabel"><i/>Retrieved evidence</span><span>{result?.chunks.length ?? 0} passages</span></header>
              <div className="sourceList">{result?.chunks.map((chunk, index) => <div className="source" key={chunk.id}>
                <div className="sourceTop"><b>0{index + 1}</b><span>{chunk.language.toUpperCase()}</span><strong>{Math.round(chunk.rerank_score * 100)}%</strong></div>
                <p>{chunk.text}</p><small>passage {chunk.source_passage_id} · RRF {chunk.fused_score.toFixed(3)}</small>
              </div>)}</div>
            </aside>
          </section> : <div className={`responseEmpty ${status === "retrieving" || status === "transcribing" ? "working" : ""}`}>
            <div className="goaScene" aria-hidden="true">
              <div className="sunDisc"><span>ध्व</span></div>
              <i className="palm palmLeft"/><i className="palm palmRight"/>
              <div className="seaLines"><i/><i/><i/></div>
            </div>
            <div className="waveform" aria-hidden="true">{[18,34,50,28,62,42,70,38,54,24,46,18].map((height, index) => <i key={index} style={{"--wave-height": `${height}px`, "--delay": `${index * -0.09}s`} as React.CSSProperties}/>)}</div>
            <p>{status === "retrieving" ? "Finding the strongest evidence…" : status === "transcribing" ? "Understanding your voice…" : "Your grounded answer lands here"}</p>
            <small>{status === "idle" ? "Speak or type a question to begin" : statusText(status)}</small>
            <div className="qualityPill"><b>96%</b><span>measured Hit@5</span><i/><b>10</b><span>languages</span></div>
            <div className="languageLine">EN · HI · TA · TE · BN · GU · MR · KN · ML · PA</div>
          </div>
          }
        </section>
      </section>
    </main>
  );
}

function StatusDot({status}: {status: string}) {return <span className={`statusDot ${status}`}/>;}
function statusText(status: string) {return ({idle: "Ready to listen", recording: "Listening — tap to stop", transcribing: "Saaras is transcribing", retrieving: "Retrieving and checking evidence", done: "Answer grounded", error: "Needs attention"} as Record<string,string>)[status];}
function audioExtension(mimeType: string) {
  if (mimeType.includes("mp4")) return "m4a";
  if (mimeType.includes("ogg")) return "ogg";
  if (mimeType.includes("wav")) return "wav";
  return "webm";
}
