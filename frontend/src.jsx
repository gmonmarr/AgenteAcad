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
  const [stats, setStats] = useState(null);
  const [adminConversations, setAdminConversations] = useState([]);
  const [users, setUsers] = useState([]);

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
        const [answerList, userList, conversationList, summary] = await Promise.all([
          request('/admin/answers'), request('/admin/users'), request('/admin/conversations'), request('/admin/stats'),
        ]);
        setAnswers(answerList); setUsers(userList); setAdminConversations(conversationList); setStats(summary);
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
      if (selected) await openConversation(selected);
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

  async function openConversation(id) {
    setError('');
    try {
      setMessages(await request(`/conversations/${id}`));
      setConversationId(id); setTab('ask');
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
    try { await request(`/admin/papers/${paper.id}`, {method: 'DELETE'}); refresh(); }
    catch (e) { setError(e.message); }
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
            <button className="quiet" onClick={() => openPaper(paper.id, 1)}>Open</button>
            {paper.status === 'failed' && <button className="quiet" onClick={() => retryPaper(paper.id)}>Retry</button>}
            <label className="switch"><input type="checkbox" checked={paper.active} disabled={paper.status !== 'ready'} onChange={() => togglePaper(paper)}/><span>{paper.active ? 'Active' : 'Inactive'}</span></label>
            <button className="quiet danger" disabled={paper.status === 'processing'} onClick={() => deletePaper(paper)}>Delete</button>
          </div>
        </article>)}</div>
      </section>}
      {tab === 'answers' && user.role === 'admin' && <section>
        <header><h1>Answer dashboard</h1><p>Recent requests, including cache hits and feedback.</p></header>
        {stats && <div className="stats-grid">
          <div><strong>{stats.answer_count}</strong><span>Answers</span></div>
          <div><strong>{stats.conversation_count}</strong><span>Conversations</span></div>
          <div><strong>{stats.avg_latency_ms ?? '—'} ms</strong><span>Average response</span></div>
          <div><strong>{stats.input_tokens} / {stats.output_tokens}</strong><span>Input / output tokens</span></div>
          <div><strong>{stats.cache_hits}</strong><span>Cache hits</span></div>
          <div><strong>{stats.avg_uncached_ms ?? '—'} / {stats.avg_cached_ms ?? '—'} ms</strong><span>Uncached / cached average</span></div>
          <div><strong>{stats.likes} / {stats.dislikes}</strong><span>Likes / dislikes</span></div>
        </div>}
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
