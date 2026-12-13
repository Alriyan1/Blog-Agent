import { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUpRight, BookOpen, Check, ChevronDown, Clock3, Download,
  FileText, Globe2, Image as ImageIcon, LoaderCircle, PenLine,
  Sparkles, WandSparkles
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const examples = [
  "How retrieval-augmented generation works",
  "Building a computer vision pipeline with YOLO",
  "The latest developments in AI agents"
];

export default function App() {
  const [topic, setTopic] = useState("");
  const [audience, setAudience] = useState("Developers and technology enthusiasts");
  const [tone, setTone] = useState("Professional and engaging");
  const [kind, setKind] = useState("explainer");
  const [asOf, setAsOf] = useState(new Date().toISOString().slice(0, 10));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState("article");

  const wordCount = useMemo(() => {
    if (!result?.final) return 0;
    return result.final.trim().split(/\s+/).filter(Boolean).length;
  }, [result]);

  async function generateBlog(e) {
    e.preventDefault();
    if (!topic.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/api/generate-blog`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: topic.trim(), audience, tone, blog_kind: kind, as_of: asOf })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The blog could not be generated.");
      setResult(data);
      setActiveTab("article");
    } catch (err) {
      setError(err.message || "Unable to connect to the backend. Check that the API server is running.");
    } finally {
      setLoading(false);
    }
  }

  function downloadMarkdown() {
    if (!result?.final) return;
    const blob = new Blob([result.final], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(result.blog_title || topic || "blog").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><PenLine size={19} /></div>
          <div><strong>draftly</strong><span>AI BLOG STUDIO</span></div>
        </div>
        <div className="side-label">WORKSPACE</div>
        <button className="nav-item active"><WandSparkles size={17} /> Blog generator</button>
        <div className="side-card">
          <div className="side-card-icon"><Sparkles size={16} /></div>
          <strong>Your writing, accelerated.</strong>
          <p>Research, structure and create thoughtful technical content in one workflow.</p>
        </div>
        <div className="sidebar-bottom">
          <div className="status-dot" /> <span>AI writing engine</span><span className="online">Ready</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> <b>Blog generator</b></div>
          <div className="top-right"><span className="secure"><span /> Connected workspace</span><div className="avatar">DW</div></div>
        </header>

        <div className="content">
          <section className="intro">
            <div className="eyebrow"><Sparkles size={14} /> YOUR AI CONTENT WORKSPACE</div>
            <h1>Turn ideas into <em>great writing.</em></h1>
            <p>Build well-structured, research-aware technical blogs with an intelligent writing workflow.</p>
          </section>

          <div className="workspace-grid">
            <section className="panel form-panel">
              <div className="panel-heading">
                <div><div className="step">STEP 01</div><h2>Set up your article</h2><p>Tell us what you want to write about.</p></div>
                <div className="heading-icon"><FileText size={19} /></div>
              </div>
              <form onSubmit={generateBlog}>
                <label htmlFor="topic">Article topic <span className="required">*</span></label>
                <textarea id="topic" className="topic-input" value={topic} onChange={e => setTopic(e.target.value)}
                  placeholder="e.g. A practical guide to building RAG applications..." required rows={4} />
                <div className="examples"><span>Try:</span>{examples.map(x => <button type="button" key={x} onClick={() => setTopic(x)}>{x}</button>)}</div>

                <div className="field-row">
                  <div className="field">
                    <label htmlFor="kind">Article format</label>
                    <div className="select-wrap"><select id="kind" value={kind} onChange={e => setKind(e.target.value)}>
                      <option value="explainer">Explainer</option>
                      <option value="tutorial">Tutorial</option>
                      <option value="news_roundup">News roundup</option>
                      <option value="comparison">Comparison</option>
                      <option value="system_design">System design</option>
                    </select><ChevronDown size={16} /></div>
                  </div>
                  <div className="field">
                    <label htmlFor="date">Research as of</label>
                    <input id="date" type="date" value={asOf} onChange={e => setAsOf(e.target.value)} />
                  </div>
                </div>
                <div className="field">
                  <label htmlFor="audience">Target audience</label>
                  <input id="audience" value={audience} onChange={e => setAudience(e.target.value)} placeholder="Who is this article for?" />
                </div>
                <div className="field">
                  <label htmlFor="tone">Writing tone</label>
                  <div className="select-wrap"><select id="tone" value={tone} onChange={e => setTone(e.target.value)}>
                    <option>Professional and engaging</option>
                    <option>Friendly and conversational</option>
                    <option>Technical and detailed</option>
                    <option>Simple and beginner-friendly</option>
                    <option>Academic and formal</option>
                  </select><ChevronDown size={16} /></div>
                </div>
                {error && <div className="error-box">{error}</div>}
                <button className="generate-btn" type="submit" disabled={loading || !topic.trim()}>
                  {loading ? <><LoaderCircle className="spin" size={18} /> Creating your article...</> : <><Sparkles size={17} /> Generate blog <ArrowUpRight size={17} /></>}
                </button>
                <div className="form-foot"><Clock3 size={14} /> Generation may take a few minutes depending on research and image generation.</div>
              </form>
            </section>

            <section className="panel output-panel">
              <div className="output-head">
                <div><div className="step">STEP 02</div><h2>Your article</h2><p>Your generated content will appear here.</p></div>
                {result && <button className="download-btn" onClick={downloadMarkdown}><Download size={15} /> Export .md</button>}
              </div>
              {!result && !loading && <div className="empty-state">
                <div className="empty-illustration"><div className="paper paper-back"></div><div className="paper"><div className="paper-line wide"></div><div className="paper-line"></div><div className="paper-line short"></div><div className="paper-image"><ImageIcon size={23} /></div><div className="paper-line wide"></div></div><div className="sparkle s1">✦</div><div className="sparkle s2">✧</div></div>
                <h3>Your next great article starts here</h3>
                <p>Enter a topic and generate a complete article with a clear structure, useful research and relevant visuals.</p>
                <div className="feature-pills"><span><Globe2 size={13}/> Smart research</span><span><BookOpen size={13}/> Structured sections</span><span><ImageIcon size={13}/> Visual planning</span></div>
              </div>}
              {loading && <div className="loading-state"><div className="loader-orbit"><Sparkles size={27}/></div><h3>Crafting your article</h3><p>Your AI workflow is planning, writing and preparing the content. This can take a little while.</p><div className="loading-track"><span /></div><small>Keep this page open while generation is running.</small></div>}
              {result && <div className="result-wrap">
                <div className="result-meta"><span className="success-pill"><Check size={13}/> Generated</span><span>{wordCount.toLocaleString()} words</span>{result.mode && <span className="mode-pill">{result.mode.replace("_", " ")}</span>}</div>
                <div className="tabs"><button className={activeTab === "article" ? "selected" : ""} onClick={() => setActiveTab("article")}>Article</button><button className={activeTab === "plan" ? "selected" : ""} onClick={() => setActiveTab("plan")}>Outline & research</button></div>
                {activeTab === "article" ? <article className="markdown-body"><ReactMarkdown remarkPlugins={[remarkGfm]} components={{ img: ({src, ...props}) => <img src={src?.startsWith("images/") ? `${API_URL}/${src}` : src} {...props} /> }}>{result.final || "No article content was returned."}</ReactMarkdown></article> :
                  <div className="details-view">
                    {result.plan ? <><h3>{result.plan.blog_title}</h3><p className="muted">{result.plan.audience} · {result.plan.tone}</p><ol>{(result.plan.tasks || []).map(task => <li key={task.id}><strong>{task.title}</strong><p>{task.goal}</p><small>{task.target_words} target words</small></li>)}</ol></> : <p>Outline details were not included in the API response.</p>}
                    <h3>Research sources</h3>
                    {(result.evidence || []).length ? (result.evidence || []).map((item, i) => <a className="source-item" href={item.url} target="_blank" rel="noreferrer" key={item.url}><span>{i+1}. {item.title || item.source || item.url}</span><ArrowUpRight size={14}/></a>) : <p className="muted">No external research sources were returned for this article.</p>}
                  </div>}
              </div>}
            </section>
          </div>
          <footer>Draftly <span>·</span> Powered by your LangGraph writing workflow</footer>
        </div>
      </main>
    </div>
  );
}
