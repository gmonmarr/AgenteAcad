import React, {useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';

const API = '/api';
const paperStages = {
  queued: 'Waiting for worker', preparing: 'Preparing indexes', extracting: 'Reading PDF, OCR and layout',
  describing: 'Describing figures and collecting text', indexing: 'Embedding and indexing evidence',
};

function CitationList({citations, openPaper}) {
  if (!citations?.length) return null;
  return <div className="citations"><strong>Sources</strong>{citations.map((cite, index) =>
    <div className="citation-entry" key={cite.evidence_id}>
      <button className="citation" onClick={() => openPaper(cite.paper_id, cite.page_no)}>
        {cite.paper_title} · p. {cite.page_no} · {cite.section && cite.section !== 'Unknown' ? `${cite.section} · ` : ''}{cite.kind}
      </button>
      {cite.quote && <details className="quote-details" open={index === 0}>
        <summary>{cite.kind === 'figure' ? 'Figure description' : cite.kind === 'table' ? 'Table excerpt' : 'Extracted quote'}</summary>
        {cite.kind === 'figure' ? <p>{cite.quote}</p> : <blockquote>“{cite.quote}”</blockquote>}
      </details>}
    </div>
  )}</div>;
}

function VolumeChart({rows}) {
  if (!rows?.length) return <p>No answers in this range.</p>;
  const maximum = Math.max(1, ...rows.map(row => row.answers));
  const width = 600, height = 210, left = 42, bottom = 28, top = 12;
  const barWidth = Math.min(48, Math.max(3, (width - left - 12) / rows.length - 5));
  return <svg className="metric-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Daily answers, divided into generated and cached answers">
    <line x1={left} y1={height-bottom} x2={width-5} y2={height-bottom} stroke="#9db5aa"/>
    {rows.map((row, index) => {
      const x = left + index * (width-left-12) / rows.length + 2;
      const scale = (height-bottom-top) / maximum;
      const cached = row.cache_hits * scale;
      const generated = (row.answers-row.cache_hits) * scale;
      return <g key={row.day}><title>{row.day}: {row.answers} answers, {row.cache_hits} cached</title>
        <rect x={x} y={height-bottom-cached} width={barWidth} height={cached} fill="#7fb5a2"/>
        <rect x={x} y={height-bottom-cached-generated} width={barWidth} height={generated} fill="#1e625d"/>
        {(index === 0 || index === rows.length-1 || index % Math.max(1, Math.ceil(rows.length/5)) === 0) &&
          <text x={x} y={height-7} fontSize="10" fill="#5b6c68">{row.day.slice(5)}</text>}
      </g>;
    })}
    <text x="4" y="18" fontSize="10" fill="#5b6c68">{maximum}</text>
  </svg>;
}

function LatencyChart({rows}) {
  const data = (rows || []).filter(row => row.avg_latency_ms != null);
  if (!data.length) return <p>No latency data in this range.</p>;
  const width = 600, height = 210, left = 42, bottom = 28, top = 12;
  const maximum = Math.max(1, ...data.map(row => row.p95_latency_ms || row.avg_latency_ms));
  const point = (row, index, key) => {
    const x = left + (data.length === 1 ? (width-left-12)/2 : index * (width-left-12)/(data.length-1));
    const y = height-bottom-(row[key] || 0)*(height-bottom-top)/maximum;
    return [x,y];
  };
  const path = key => data.map((row,index) => `${index ? 'L' : 'M'}${point(row,index,key).join(',')}`).join(' ');
  return <svg className="metric-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Daily average and 95th percentile response latency in milliseconds">
    <line x1={left} y1={height-bottom} x2={width-5} y2={height-bottom} stroke="#9db5aa"/>
    <path d={path('p95_latency_ms')} fill="none" stroke="#b76b36" strokeWidth="2.5"/>
    <path d={path('avg_latency_ms')} fill="none" stroke="#1e625d" strokeWidth="2.5"/>
    {data.map((row,index) => <g key={row.day}>
      <title>{row.day}: average {row.avg_latency_ms} ms, p95 {row.p95_latency_ms} ms</title>
      <circle cx={point(row,index,'avg_latency_ms')[0]} cy={point(row,index,'avg_latency_ms')[1]} r="3" fill="#1e625d"/>
      <circle cx={point(row,index,'p95_latency_ms')[0]} cy={point(row,index,'p95_latency_ms')[1]} r="3" fill="#b76b36"/>
      {(index === 0 || index === data.length-1 || index % Math.max(1, Math.ceil(data.length/5)) === 0) &&
        <text x={point(row,index,'avg_latency_ms')[0]} y={height-7} fontSize="10" fill="#5b6c68">{row.day.slice(5)}</text>}
    </g>)}
    <text x="2" y="18" fontSize="10" fill="#5b6c68">{maximum} ms</text>
  </svg>;
}

function App() {
  const [token, setToken] = useState(sessionStorage.getItem('paper_token') || '');
  const [user, setUser] = useState(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState(window.location.pathname === '/admin' ? 'answers' : 'ask');
  const [papers, setPapers] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const messagesRef = useRef(null);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [answers, setAnswers] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [metricDays, setMetricDays] = useState('30');
  const [metricUser, setMetricUser] = useState('');
  const [metricPaper, setMetricPaper] = useState('');
  const [metricCache, setMetricCache] = useState('');
  const [dashboardTick, setDashboardTick] = useState(0);
  const [adminConversations, setAdminConversations] = useState([]);
  const [users, setUsers] = useState([]);
  const [selectedPaperId, setSelectedPaperId] = useState(null);
  const [paperView, setPaperView] = useState('chunks');
  const [chunkData, setChunkData] = useState(null);
  const [chunkLoading, setChunkLoading] = useState(false);
  const [chunkKind, setChunkKind] = useState('');
  const [chunkSection, setChunkSection] = useState('');
  const [chunkPage, setChunkPage] = useState(1);
  const [chunkSearch, setChunkSearch] = useState('');
  const [chunkSearchInput, setChunkSearchInput] = useState('');
  const [indexData, setIndexData] = useState(null);
  const [indexLoading, setIndexLoading] = useState(false);
  const [indexPage, setIndexPage] = useState(1);
  const [indexKind, setIndexKind] = useState('');

  const currentConversationKey = user ? `paper_conversation_${user.id}` : null;

  async function request(path, options = {}) {
    const headers = {...(options.headers || {})};
    if (token) headers.Authorization = `Bearer ${token}`;
    if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
    const response = await fetch(`${API}${path}`, {...options, headers});
    if (!response.ok) {
      let message = `Request failed (${response.status})`;
      try { const body = await response.json(); message = body.detail || message; } catch {}
      throw new Error(typeof message === 'string' ? message : JSON.stringify(message));
    }
    return response.json();
  }

  async function refresh() {
    try {
      const [paperList, chats] = await Promise.all([request(user?.role === 'admin' ? '/admin/papers' : '/papers'), request('/conversations')]);
      setPapers(paperList); setConversations(chats);
      if (user?.role === 'admin') {
        const [userList, conversationList] = await Promise.all([
          request('/admin/users'), request('/admin/conversations'),
        ]);
        setUsers(userList); setAdminConversations(conversationList);
        setDashboardTick(value => value + 1);
      }
      return chats;
    } catch (e) { setError(e.message); }
  }

  useEffect(() => {
    if (!token) return;
    request('/auth/me').then(setUser).catch(() => { sessionStorage.removeItem('paper_token'); setToken(''); });
  }, [token]);
  useEffect(() => {
    if (!user) return;
    refresh().then(async chats => {
      if (!chats) return;
      const stored = sessionStorage.getItem(`paper_conversation_${user.id}`);
      if (stored === 'new') return;
      const selected = chats.find(chat => chat.id === stored)?.id || chats[0]?.id;
      if (selected) await openConversation(selected, false);
    });
  }, [user]);
  useEffect(() => {
    if (user && user.role !== 'admin' && tab !== 'ask') changeTab('ask');
  }, [user, tab]);
  useEffect(() => {
    if (!user || user.role !== 'admin') return;
    const timer = setInterval(refresh, 10000);
    return () => clearInterval(timer);
  }, [user, token]);
  useEffect(() => {
    if (messagesRef.current) messagesRef.current.scrollTop = messagesRef.current.scrollHeight;
  }, [messages.length, conversationId]);
  useEffect(() => {
    if (!selectedPaperId || paperView !== 'chunks' || user?.role !== 'admin') return;
    let cancelled = false;
    const params = new URLSearchParams({page: String(chunkPage)});
    if (chunkKind) params.set('kind', chunkKind);
    if (chunkSection) params.set('section', chunkSection);
    if (chunkSearch) params.set('q', chunkSearch);
    setChunkLoading(true);
    request(`/admin/papers/${selectedPaperId}/chunks?${params}`).then(data => {
      if (!cancelled) setChunkData(data);
    }).catch(e => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setChunkLoading(false); });
    return () => { cancelled = true; };
  }, [selectedPaperId, paperView, chunkKind, chunkSection, chunkPage, chunkSearch, token, user?.role]);
  useEffect(() => {
    if (!selectedPaperId || paperView !== 'index' || user?.role !== 'admin') return;
    let cancelled = false;
    const params = new URLSearchParams({page: String(indexPage)});
    if (indexKind) params.set('kind', indexKind);
    setIndexLoading(true);
    request(`/admin/papers/${selectedPaperId}/opensearch?${params}`).then(data => {
      if (!cancelled) setIndexData(data);
    }).catch(e => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setIndexLoading(false); });
    return () => { cancelled = true; };
  }, [selectedPaperId, paperView, indexPage, indexKind, token, user?.role]);
  useEffect(() => {
    if (user?.role !== 'admin' || tab !== 'answers') return;
    let cancelled = false;
    const params = new URLSearchParams({days: metricDays});
    if (metricUser) params.set('user_id', metricUser);
    if (metricPaper) params.set('paper_id', metricPaper);
    if (metricCache) params.set('cache_type', metricCache);
    Promise.all([request(`/admin/metrics?${params}`), request('/admin/models'), request(`/admin/answers?${params}`)]).then(([data, models, answerList]) => {
      if (!cancelled) { setMetrics(data); setModelStatus(models); setAnswers(answerList); }
    }).catch(e => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [user?.role, tab, token, metricDays, metricUser, metricPaper, metricCache, dashboardTick]);

  function changeTab(next) {
    setTab(next);
    window.history.pushState({}, '', next === 'ask' ? '/' : '/admin');
  }
  useEffect(() => {
    const onPopState = () => setTab(window.location.pathname === '/admin' ? 'answers' : 'ask');
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  async function login(event) {
    event.preventDefault(); setError('');
    const data = new FormData(event.currentTarget);
    try {
      const response = await fetch(`${API}/auth/login`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({email: data.get('email'), password: data.get('password')})});
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || 'Login failed');
      sessionStorage.setItem('paper_token', body.token);
      setToken(body.token); setUser(body.user);
    } catch (e) { setError(e.message); }
  }

  async function logout() {
    try { await request('/auth/logout', {method: 'POST'}); } catch {}
    sessionStorage.removeItem('paper_token'); setToken(''); setUser(null);
    setConversationId(null); setMessages([]);
  }

  async function openConversation(id, switchToChat = true) {
    setError('');
    try {
      setMessages(await request(`/conversations/${id}`));
      setConversationId(id); if (switchToChat) setTab('ask');
      sessionStorage.setItem(currentConversationKey, id);
    }
    catch (e) { setError(e.message); }
  }

  function newConversation() {
    setConversationId(null); setMessages([]); setTab('ask');
    sessionStorage.setItem(currentConversationKey, 'new');
  }

  function questionKeyDown(event) {
    if (event.key !== 'Enter' || event.nativeEvent.isComposing) return;
    if (event.altKey) {
      event.preventDefault();
      const field = event.currentTarget;
      const cursor = field.selectionStart + 1;
      setQuestion(field.value.slice(0, field.selectionStart) + '\n' + field.value.slice(field.selectionEnd));
      requestAnimationFrame(() => field.setSelectionRange(cursor, cursor));
      return;
    }
    event.preventDefault();
    if (!busy && question.trim()) event.currentTarget.form.requestSubmit();
  }

  async function ask(event) {
    event.preventDefault(); if (!question.trim() || busy) return;
    setBusy(true); setError('');
    try {
      const answer = await request('/ask', {method: 'POST', body: JSON.stringify({question, conversation_id: conversationId})});
      setMessages(previous => [...previous, {...answer, question}]);
      setConversationId(answer.conversation_id); setQuestion('');
      sessionStorage.setItem(currentConversationKey, answer.conversation_id);
      refresh();
    } catch (e) {
      if (e.message === 'Conversation not found') newConversation();
      setError(e.message);
    }
    finally { setBusy(false); }
  }

  async function feedback(id, rating) {
    try {
      await request(`/answers/${id}/feedback`, {method: 'POST', body: JSON.stringify({rating})});
      setMessages(previous => previous.map(item => item.id === id ? {...item, feedback: rating} : item));
    } catch (e) { setError(e.message); }
  }

  async function openPaper(paperId, pageNo) {
    try {
      const response = await fetch(`${API}/papers/${paperId}/file`, {headers: {Authorization: `Bearer ${token}`}});
      if (!response.ok) throw new Error('Cannot open paper');
      const url = URL.createObjectURL(await response.blob());
      window.open(`${url}#page=${pageNo}`, '_blank', 'noopener');
      setTimeout(() => URL.revokeObjectURL(url), 120000);
    } catch (e) { setError(e.message); }
  }

  async function upload(event) {
    event.preventDefault(); setError('');
    const form = event.currentTarget;
    const data = new FormData(form);
    try { await request('/admin/papers', {method: 'POST', body: data}); form.reset(); refresh(); }
    catch (e) { setError(e.message); }
  }

  async function togglePaper(paper) {
    try {
      await request(`/admin/papers/${paper.id}/active`, {method: 'POST', body: JSON.stringify({active: !paper.active})});
      refresh();
    } catch (e) { setError(e.message); }
  }

  async function retryPaper(id) {
    try { await request(`/admin/papers/${id}/retry`, {method: 'POST'}); refresh(); }
    catch (e) { setError(e.message); }
  }

  async function deletePaper(paper) {
    if (!window.confirm(`Permanently delete “${paper.title}” and its indexed evidence?`)) return;
    try { await request(`/admin/papers/${paper.id}`, {method: 'DELETE'}); if (selectedPaperId === paper.id) setSelectedPaperId(null); refresh(); }
    catch (e) { setError(e.message); }
  }

  function inspectPaper(paper, view = 'chunks') {
    setSelectedPaperId(paper.id); setChunkData(null); setChunkKind(''); setChunkSection('');
    setChunkPage(1); setChunkSearch(''); setChunkSearchInput('');
    setIndexData(null); setIndexPage(1); setIndexKind(''); setPaperView(view);
  }

  async function openFigure(paperId, chunkId) {
    const viewer = window.open('', '_blank');
    try {
      const response = await fetch(`${API}/admin/papers/${paperId}/chunks/${chunkId}/image`,
        {headers: {Authorization: `Bearer ${token}`}});
      if (!response.ok) throw new Error('Cannot open figure image');
      const url = URL.createObjectURL(await response.blob());
      if (viewer) viewer.location.href = url;
      else setError('Allow popups to open figure images.');
      setTimeout(() => URL.revokeObjectURL(url), 120000);
    } catch (e) { viewer?.close(); setError(e.message); }
  }

  async function deleteAnswer(answer) {
    if (!window.confirm(`Permanently delete this answer to “${answer.question}”?`)) return;
    try {
      const result = await request(`/admin/answers/${answer.id}`, {method: 'DELETE'});
      setMessages(previous => previous.filter(item => item.id !== answer.id));
      if (result.conversation_deleted && conversationId === answer.conversation_id) newConversation();
      refresh();
    } catch (e) { setError(e.message); }
  }

  async function deleteConversation(item) {
    if (!window.confirm(`Permanently delete this conversation and its ${item.answer_count} answers?`)) return;
    try {
      await request(`/admin/conversations/${item.id}`, {method: 'DELETE'});
      if (conversationId === item.id) newConversation();
      refresh();
    } catch (e) { setError(e.message); }
  }

  async function createUser(event) {
    event.preventDefault(); setError('');
    const form = event.currentTarget; const data = new FormData(form);
    try {
      await request('/admin/users', {method: 'POST', body: JSON.stringify({email: data.get('email'), password: data.get('password'), role: data.get('role')})});
      form.reset(); refresh();
    } catch (e) { setError(e.message); }
  }

  if (!user) return <main className="login"><div className="login-card"><div className="brand">Paper Analysis</div><h1>Sign in</h1><p>Ask questions across the active paper library.</p><form onSubmit={login}><label>Email<input name="email" type="email" required autoFocus/></label><label>Password<input name="password" type="password" required/></label><button>Sign in</button></form>{error && <div className="error">{error}</div>}</div></main>;

  const chunkGroups = chunkData?.groups || [];
  const chunkSections = [...new Set(chunkGroups.map(group => group.section))];
  const chunkCount = kind => chunkGroups.filter(group => !kind || group.kind === kind).reduce((sum, group) => sum + group.count, 0);
  const chunkPages = Math.ceil((chunkData?.total || 0) / 30);

  return <div className="layout">
    <aside>
      <div className="brand">Paper Analysis</div>
      <button className={tab === 'ask' ? 'nav active' : 'nav'} onClick={() => changeTab('ask')}>Ask papers</button>
      {user.role === 'admin' && <>
        <button className={tab === 'papers' ? 'nav active' : 'nav'} onClick={() => changeTab('papers')}>Manage papers</button>
        <button className={tab === 'answers' ? 'nav active' : 'nav'} onClick={() => changeTab('answers')}>Answer dashboard</button>
        <button className={tab === 'adminConversations' ? 'nav active' : 'nav'} onClick={() => changeTab('adminConversations')}>All conversations</button>
        <button className={tab === 'users' ? 'nav active' : 'nav'} onClick={() => changeTab('users')}>Users</button>
      </>}
      <div className="side-heading">Conversations</div>
      <button className="nav" onClick={newConversation}>+ New conversation</button>
      <div className="conversation-list">{conversations.map(item => <button key={item.id} className="nav conversation" onClick={() => openConversation(item.id)}>{item.title || 'Empty conversation'}</button>)}</div>
      <div className="side-footer"><small>{user.email}</small><button className="quiet" onClick={logout}>Sign out</button></div>
    </aside>
    <main className="content">
      {error && <div className="error" role="alert">{error}<button className="dismiss" onClick={() => setError('')}>×</button></div>}
      {tab === 'ask' && <section className="chat-page">
        <header><h1>Ask the papers</h1><p>{papers.filter(p => p.active).length} active papers available</p></header>
        <div className="messages" ref={messagesRef}>
          {messages.length === 0 && <div className="empty">Ask about a method, result, figure, or table in the active papers. Answers include page citations.</div>}
          {messages.map(item => <article className="answer-card" key={item.id}>
            <div className="question">{item.question}</div>
            <div className="answer">{item.answer}</div>
            <CitationList citations={item.citations} openPaper={openPaper}/>
            <div className="answer-meta">
              <span>{item.cache_type === 'none' ? 'Generated' : `${item.cache_type} cache`}</span>
              <span>{item.latency_ms} ms</span><span>{item.input_tokens}/{item.output_tokens} tokens</span>
              <button onClick={() => feedback(item.id, 1)} aria-label="Like answer" className={item.feedback === 1 ? 'selected' : ''}>👍</button>
              <button onClick={() => feedback(item.id, -1)} aria-label="Dislike answer" className={item.feedback === -1 ? 'selected' : ''}>👎</button>
            </div>
          </article>)}
        </div>
        <form className="ask-form" onSubmit={ask}>
          <div className="question-input"><textarea value={question} onChange={e => setQuestion(e.target.value)} onKeyDown={questionKeyDown}
            placeholder="Ask a question about the active papers…" rows="3" required/>
            <small>Enter to send · Alt+Enter for a new line</small>
          </div>
          <button disabled={busy}>{busy ? 'Analyzing…' : 'Ask'}</button>
        </form>
      </section>}
      {tab === 'papers' && user.role === 'admin' && <section>
        {selectedPaperId ? <>
          <button className="quiet" onClick={() => setSelectedPaperId(null)}>← Manage papers</button>
          <header><h1>{chunkData?.paper.title || papers.find(paper => paper.id === selectedPaperId)?.title || 'Paper evidence'}</h1>
            <p>Inspect extracted evidence and the matching OpenSearch vector index.</p></header>
          <div className="view-tabs">
            <button className={paperView === 'chunks' ? 'selected' : ''} onClick={() => setPaperView('chunks')}>Docling evidence</button>
            <button className={paperView === 'index' ? 'selected' : ''} onClick={() => setPaperView('index')}>OpenSearch embeddings</button>
          </div>
          {paperView === 'chunks' ? <>
          <div className="stats-grid chunk-stats">
            {[['', 'All chunks'], ['text', 'Text'], ['table', 'Tables'], ['figure', 'Figures']].map(([kind, label]) =>
              <button key={kind} className={chunkKind === kind ? 'chunk-filter selected' : 'chunk-filter'}
                onClick={() => { setChunkKind(kind); setChunkPage(1); }}>
                <strong>{chunkCount(kind)}</strong><span>{label}</span>
              </button>)}
            <div><strong>{chunkSections.length}</strong><span>Sections</span></div>
          </div>
          <div className="chunk-controls">
            <label>Section<select value={chunkSection} onChange={e => { setChunkSection(e.target.value); setChunkPage(1); }}>
              <option value="">All sections</option>
              {chunkSections.map(section => <option key={section} value={section}>{section}</option>)}
            </select></label>
            <form onSubmit={e => { e.preventDefault(); setChunkSearch(chunkSearchInput.trim()); setChunkPage(1); }}>
              <label>Search content<input value={chunkSearchInput} onChange={e => setChunkSearchInput(e.target.value)} maxLength="200" placeholder="Find text or table data"/></label>
              <button>Search</button>
              {chunkSearch && <button type="button" className="quiet" onClick={() => { setChunkSearch(''); setChunkSearchInput(''); setChunkPage(1); }}>Clear</button>}
            </form>
          </div>
          <p className="chunk-count">{chunkLoading ? 'Loading…' : `${chunkData?.total ?? 0} matching chunks`}</p>
          {chunkData && chunkData.chunks.length === 0 && !chunkLoading && <div className="empty chunk-empty">No extracted chunks match these filters.</div>}
          <div className="cards">{chunkData?.chunks.map(chunk => <article className="chunk-card" key={chunk.id}>
            <div className="chunk-heading"><span className={`chunk-kind ${chunk.kind}`}>{chunk.kind}</span>
              <strong>{chunk.section}</strong><span>Page {chunk.page_no}</span></div>
            {chunk.kind === 'table' ? <pre className="chunk-content table-content">{chunk.content}</pre> :
              <div className="chunk-content">{chunk.content}</div>}
            <div className="chunk-actions"><button className="quiet" onClick={() => openPaper(selectedPaperId, chunk.page_no)}>Open PDF page</button>
              {chunk.has_image && <button className="quiet" onClick={() => openFigure(selectedPaperId, chunk.id)}>Open figure image</button>}</div>
          </article>)}</div>
          {chunkPages > 1 && <div className="chunk-pagination">
            <button className="quiet" disabled={chunkPage <= 1 || chunkLoading} onClick={() => setChunkPage(page => page - 1)}>Previous</button>
            <span>Page {chunkPage} of {chunkPages}</span>
            <button className="quiet" disabled={chunkPage >= chunkPages || chunkLoading} onClick={() => setChunkPage(page => page + 1)}>Next</button>
          </div>}
          </> : <>
            <p>Indexed passages include their page, section, content preview, and 2,048-value embedding. Expand a record to inspect its full vector.</p>
            <div className="index-summary">
              <span><strong>Index:</strong> {indexData?.index || 'Loading…'}</span>
              <span><strong>Documents:</strong> {indexData?.total ?? '—'}</span>
              <span><strong>k-NN:</strong> {indexData?.knn_enabled ? 'enabled' : '—'}</span>
              <span><strong>Dimensions:</strong> {indexData?.vector_mapping?.dimension ?? '—'}</span>
            </div>
            {indexData?.vector_mapping && <details className="index-mapping"><summary>Vector index configuration</summary>
              <pre>{JSON.stringify(indexData.vector_mapping, null, 2)}</pre></details>}
            <div className="chunk-controls"><label>Kind<select value={indexKind} onChange={e => { setIndexKind(e.target.value); setIndexPage(1); }}>
              <option value="">All indexed passages</option><option value="text">Text</option><option value="table">Tables</option><option value="figure">Figures</option>
            </select></label></div>
            {indexLoading && <p>Loading indexed records…</p>}
            {!indexLoading && indexData?.hits.length === 0 && <p>No indexed records match this filter.</p>}
            <div className="cards">{indexData?.hits.map(hit => <article className="chunk-card" key={hit.id}>
              <div className="chunk-heading"><span className={`chunk-kind ${hit.kind}`}>{hit.kind}</span>
                <strong>{hit.section || 'Unknown section'}</strong><span>Page {hit.page_no}</span></div>
              <div className="chunk-content">{hit.content_preview}{hit.content_preview.length === 260 ? '…' : ''}</div>
              <div className="vector-preview"><strong>Embedding</strong> · {hit.vector_dimension} values · first 8: {hit.embedding.slice(0,8).map(value => value.toFixed(5)).join(', ')}</div>
              <details className="vector-details"><summary>Show full vector · {hit.id}</summary><pre>{JSON.stringify(hit.embedding)}</pre></details>
              <div className="chunk-actions"><button className="quiet" onClick={() => openPaper(selectedPaperId, hit.page_no)}>Open PDF page</button></div>
            </article>)}</div>
            {indexData && indexData.total > indexData.page_size && <div className="chunk-pagination">
              <button className="quiet" disabled={indexPage <= 1 || indexLoading} onClick={() => setIndexPage(page => page-1)}>Previous</button>
              <span>Page {indexPage} of {Math.ceil(indexData.total/indexData.page_size)}</span>
              <button className="quiet" disabled={indexPage >= Math.ceil(indexData.total/indexData.page_size) || indexLoading} onClick={() => setIndexPage(page => page+1)}>Next</button>
            </div>}
          </>}
        </> : <>
          <header><h1>Manage papers</h1><p>Only active, ready papers can be queried.</p></header>
          <form className="inline-form" onSubmit={upload}>
            <input name="title" placeholder="Paper title" required/>
            <input name="file" type="file" accept="application/pdf,.pdf" required/>
            <button>Upload PDF</button>
          </form>
          <div className="cards">{papers.map(paper => <article className="paper-card" key={paper.id}>
          <div className="paper-details">
            <h2>{paper.title}</h2>
            <p>{paper.filename} · {paper.page_count || '—'} pages · {paper.status}</p>
            {paper.status === 'processing' && <div className="processing-progress">
              <div className="progress-heading"><span>{paperStages[paper.stage] || 'Processing paper'}</span><span>{paper.progress_pct || 0}%</span></div>
              <div className="progress-track" role="progressbar" aria-label={`${paper.title} processing progress`}
                aria-valuenow={paper.progress_pct || 0} aria-valuemin="0" aria-valuemax="100">
                <div className="progress-fill" style={{width: `${paper.progress_pct || 0}%`}}/>
              </div>
              {paper.stage === 'indexing' && paper.total_chunks > 0 &&
                <small>{paper.processed_chunks || 0} of {paper.total_chunks} passages indexed</small>}
            </div>}
            {paper.error && <p className="error-text">{paper.error}</p>}
          </div>
          <div className="paper-actions">
            <button className="quiet" onClick={() => inspectPaper(paper)}>View extracted data</button>
            <button className="quiet" onClick={() => inspectPaper(paper, 'index')}>View embeddings</button>
            <button className="quiet" onClick={() => openPaper(paper.id, 1)}>Open</button>
            {paper.status === 'failed' && <button className="quiet" onClick={() => retryPaper(paper.id)}>Retry</button>}
            <label className="switch"><input type="checkbox" checked={paper.active} disabled={paper.status !== 'ready'} onChange={() => togglePaper(paper)}/><span>{paper.active ? 'Active' : 'Inactive'}</span></label>
            <button className="quiet danger" disabled={paper.status === 'processing'} onClick={() => deletePaper(paper)}>Delete</button>
          </div>
          </article>)}</div>
        </>}
      </section>}
      {tab === 'answers' && user.role === 'admin' && <section>
        <header><h1>Answer dashboard</h1><p>PostgreSQL answer metrics and recorded model calls.</p></header>
        <div className="metric-filters">
          <label>Period<select value={metricDays} onChange={e => setMetricDays(e.target.value)}>
            <option value="7">Last 7 days</option><option value="30">Last 30 days</option><option value="90">Last 90 days</option>
            <option value="365">Last year</option><option value="all">All time</option></select></label>
          <label>User<select value={metricUser} onChange={e => setMetricUser(e.target.value)}>
            <option value="">All users</option>{users.map(item => <option key={item.id} value={item.id}>{item.email}</option>)}</select></label>
          <label>Paper<select value={metricPaper} onChange={e => setMetricPaper(e.target.value)}>
            <option value="">All papers</option>{papers.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}</select></label>
          <label>Cache<select value={metricCache} onChange={e => setMetricCache(e.target.value)}>
            <option value="">All</option><option value="none">Generated</option><option value="exact">Exact hit</option>
            <option value="semantic">Semantic hit</option></select></label>
        </div>
        {metrics && <div className="stats-grid">
          <div><strong>{metrics.summary.answer_count}</strong><span>Answers matching filters</span></div>
          <div><strong>{metrics.summary.total_conversations}</strong><span>Total conversations in period</span></div>
          <div><strong>{metrics.summary.filtered_conversations}</strong><span>Conversations with matching answers</span></div>
          <div><strong>{metrics.summary.avg_latency_ms ?? '—'} ms</strong><span>Average response</span></div>
          <div><strong>{metrics.summary.p95_latency_ms ?? '—'} ms</strong><span>95th percentile response</span></div>
          <div><strong>{metrics.summary.input_tokens} / {metrics.summary.output_tokens}</strong><span>Answer tokens in / out</span></div>
          <div><strong>{metrics.summary.cache_hits}</strong><span>Cache hits</span></div>
          <div><strong>{metrics.summary.avg_uncached_ms ?? '—'} / {metrics.summary.avg_cached_ms ?? '—'} ms</strong><span>Generated / cached average</span></div>
          <div><strong>{metrics.summary.likes} / {metrics.summary.dislikes}</strong><span>Likes / dislikes</span></div>
        </div>}
        <div className="metric-charts">
          <div className="chart-card"><h2>Answers per day</h2><VolumeChart rows={metrics?.daily}/>
            <div className="chart-legend"><span><i className="swatch generated"/>Generated</span><span><i className="swatch cached"/>Cached</span></div></div>
          <div className="chart-card"><h2>Response latency</h2><LatencyChart rows={metrics?.daily}/>
            <div className="chart-legend"><span><i className="swatch average"/>Average</span><span><i className="swatch p95"/>95th percentile</span></div></div>
        </div>
        <h2 className="dashboard-heading">Models in this stack</h2>
        <div className="table-wrap"><table className="model-table"><thead><tr><th>Purpose</th><th>Model</th><th>Runtime</th><th>Available</th><th>GPU loaded now</th></tr></thead>
          <tbody>{modelStatus?.models.map(item => <tr key={item.role}><td>{item.role}</td><td><code>{item.model}</code></td><td>{item.runtime}</td>
            <td>{item.available ? 'Yes' : 'No'}</td><td>{item.loaded === null ? 'Served by vLLM' : item.loaded ? 'Yes' : 'No (idle)'}</td></tr>)}</tbody>
        </table></div>
        <p className="metric-note">Ollama loads one model at a time, so an installed model can be idle. Model-call tracking starts with this update; older answer token totals are imported as historical records without per-model latency.</p>
        <h2 className="dashboard-heading">Usage by model</h2>
        <div className="table-wrap"><table className="model-table"><thead><tr><th>Model / operation</th><th>Calls</th><th>Items</th><th>Avg model latency</th><th>Tokens in / out</th><th>Historical</th><th>Fallbacks</th></tr></thead>
          <tbody>{metrics?.model_usage.map(item => <tr key={`${item.model_name}-${item.operation}`}>
            <td><code>{item.model_name}</code><br/><small>{item.operation}</small></td><td>{item.calls}</td><td>{item.items}</td>
            <td>{item.avg_latency_ms == null ? '—' : `${item.avg_latency_ms} ms`}</td>
            <td>{item.input_tokens ?? '—'} / {item.output_tokens ?? '—'}</td><td>{item.historical_calls}</td><td>{item.fallback_calls}</td>
          </tr>)}</tbody>
        </table></div>
        <h2 className="dashboard-heading">Recent answers</h2>
        <div className="table-wrap"><table><thead><tr><th>Time</th><th>User</th><th>Question and answer</th><th>Latency</th><th>Tokens in/out</th><th>Cache</th><th>Feedback</th><th>Action</th></tr></thead>
          <tbody>{answers.map(item => <tr key={item.id}>
            <td>{new Date(item.created_at).toLocaleString()}</td><td>{item.user_email}</td>
            <td><strong>{item.question}</strong><p>{item.answer}</p><small>{item.citations?.map(c => `${c.paper_title} p.${c.page_no}`).join(' · ')}</small></td>
            <td>{item.latency_ms} ms</td><td>{item.input_tokens}/{item.output_tokens}</td><td>{item.cache_type}</td>
            <td>{item.feedback === 1 ? '👍' : item.feedback === -1 ? '👎' : '—'}</td>
            <td><button className="quiet danger" onClick={() => deleteAnswer(item)}>Delete</button></td>
          </tr>)}</tbody>
        </table></div>
      </section>}
      {tab === 'adminConversations' && user.role === 'admin' && <section>
        <header><h1>All conversations</h1><p>Deleting a conversation removes its answers and the owner's cached answers.</p></header>
        <div className="cards">{adminConversations.map(item => <article className="paper-card" key={item.id}>
          <div><h2>{item.title || 'Empty conversation'}</h2><p>{item.user_email} · {item.answer_count} answers · {new Date(item.last_answer_at || item.created_at).toLocaleString()}</p></div>
          <button className="quiet danger" onClick={() => deleteConversation(item)}>Delete conversation</button>
        </article>)}</div>
      </section>}
      {tab === 'users' && user.role === 'admin' && <section><header><h1>Users</h1><p>Create accounts for the paper library.</p></header><form className="inline-form" onSubmit={createUser}><input name="email" type="email" placeholder="Email" required/><input name="password" type="password" placeholder="Temporary password (12+ chars)" minLength="12" required/><select name="role"><option value="user">User</option><option value="admin">Admin</option></select><button>Create user</button></form><div className="cards">{users.map(item => <div className="paper-card" key={item.id}><div><h2>{item.email}</h2><p>{item.role}</p></div></div>)}</div></section>}
    </main>
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);
