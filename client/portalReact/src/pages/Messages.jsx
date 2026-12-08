import { useState, useEffect, useCallback, useRef } from 'react';
import { parseJwt } from '../hooks/useLogin';
import { useAuth } from '../context/AuthContext';
import { useNotification } from '../context/NotificationContext';
import Sidebar from '../components/Sidebar.jsx';
import './css/Messages.css';

const API = import.meta.env.VITE_API_URL;

function authHeaders() {
  const token = localStorage.getItem('token');
  return { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' };
}

function formatStamp(dateString) {
  const d = new Date(dateString);
  if (isNaN(d.getTime())) return '';
  return d.toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

function Messages() {
  const { userRole } = useAuth();
  const { addNotification } = useNotification();
  const me = parseJwt(localStorage.getItem('token'))?.id;

  const [threads, setThreads] = useState([]);
  const [contacts, setContacts] = useState([]);
  const [contactsLoaded, setContactsLoaded] = useState(false);
  const [composing, setComposing] = useState(false); // showing the "pick a recipient" panel
  // activeUser = { id, name, role } of the person whose conversation is open
  const [activeUser, setActiveUser] = useState(null);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const bottomRef = useRef(null);

  const loadThreads = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/messages`, { headers: authHeaders() });
      if (!res.ok) throw new Error(await res.text());
      setThreads(await res.json());
    } catch (err) {
      console.error(err);
      addNotification('Could not load your conversations', 'error');
    } finally {
      setLoading(false);
    }
  }, [addNotification]);

  const loadContacts = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/messages/contacts`, { headers: authHeaders() });
      if (!res.ok) throw new Error(await res.text());
      setContacts(await res.json());
    } catch (err) {
      console.error(err);
      addNotification('Could not load the list of people you can message', 'error');
    } finally {
      setContactsLoaded(true);
    }
  }, [addNotification]);

  const openThread = useCallback(async (user) => {
    setComposing(false);
    setActiveUser(user);
    try {
      const res = await fetch(`${API}/api/messages/thread/${user.id}`, { headers: authHeaders() });
      if (!res.ok) throw new Error(await res.text());
      setMessages(await res.json());
      // opening the thread marks it read, then refresh unread badges
      await fetch(`${API}/api/messages/thread/${user.id}/read`, { method: 'POST', headers: authHeaders() });
      loadThreads();
    } catch (err) {
      console.error(err);
      addNotification('Could not open that conversation', 'error');
    }
  }, [addNotification, loadThreads]);

  useEffect(() => {
    loadThreads();
    loadContacts();
  }, [loadThreads, loadContacts]);

  // keep the newest message in view
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (e) => {
    e.preventDefault();
    const text = draft.trim();
    if (!text || !activeUser || sending) return;

    setSending(true);
    try {
      const res = await fetch(`${API}/api/messages`, {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ recipientId: activeUser.id, message: text }),
      });
      const data = await res.json();
      if (!res.ok) {
        addNotification(data.error || 'Failed to send message', 'error');
        return;
      }
      setDraft('');
      // backend returns the saved doc under `messageText` (response key name from the API)
      setMessages((prev) => [...prev, data.messageText]);
      loadThreads();
    } catch (err) {
      console.error(err);
      addNotification('Error sending message: ' + err.message, 'error');
    } finally {
      setSending(false);
    }
  };

  const handleDelete = async (msg) => {
    try {
      const res = await fetch(`${API}/api/messages/${msg.id}`, { method: 'DELETE', headers: authHeaders() });
      if (!res.ok) throw new Error(await res.text());
      setMessages((prev) => prev.filter((m) => m.id !== msg.id));
      loadThreads();
    } catch (err) {
      console.error(err);
      addNotification('Failed to delete message', 'error');
    }
  };

  const threadUserIds = new Set(threads.map((t) => t.otherUserId));

  const startNewMessage = () => {
    setActiveUser(null);
    setMessages([]);
    setComposing(true);
  };

  // pick a recipient: open the existing thread if there is one, otherwise a blank conversation
  const pickContact = (c) => {
    if (threadUserIds.has(c.id)) {
      openThread(c);
    } else {
      setMessages([]);
      setComposing(false);
      setActiveUser(c);
    }
  };

  return (
    <div className="dashboard-container">
      <Sidebar role={userRole} />

      <main className="main-content">
        <header className="main-header">
          <h1>Messages</h1>
        </header>

        <div className="messages-layout">
          {/* Left: thread list + new conversation picker */}
          <aside className="messages-list">
            <div className="messages-list-top">
              <button type="button" className="new-message-btn" onClick={startNewMessage}>
                + New Message
              </button>
            </div>

            {loading && <p className="messages-empty">Loading...</p>}

            {!loading && threads.length === 0 && (
              <p className="messages-empty">No conversations yet. Use New Message to start one.</p>
            )}

            {threads.map((t) => (
              <button
                key={t.conversationKey}
                className={`thread-item ${activeUser?.id === t.otherUserId ? 'active' : ''}`}
                onClick={() => openThread({ id: t.otherUserId, name: t.otherUserName, role: t.otherUserRole })}
              >
                <div className="thread-top">
                  <span className="thread-name">{t.otherUserName}</span>
                  {t.unreadCount > 0 && <span className="unread-badge">{t.unreadCount}</span>}
                </div>
                <div className="thread-preview">
                  {t.lastSenderId === me ? 'You: ' : ''}{t.lastMessage}
                </div>
                <div className="thread-date">{formatStamp(t.lastDate)}</div>
              </button>
            ))}
          </aside>

          {/* Right: open conversation */}
          <section className="messages-pane">
            {composing && !activeUser ? (
              <>
                <div className="pane-header">New message: choose a recipient</div>
                <div className="pane-body recipient-list">
                  {!contactsLoaded && <p className="messages-empty">Loading...</p>}
                  {contactsLoaded && contacts.length === 0 && (
                    <p className="messages-empty">There is no one you can message right now.</p>
                  )}
                  {contacts.map((c) => (
                    <button key={c.id} type="button" className="recipient-item" onClick={() => pickContact(c)}>
                      <span className="thread-name">{c.name}</span>
                      <span className="recipient-role"> {c.role}</span>
                    </button>
                  ))}
                </div>
              </>
            ) : !activeUser ? (
              <p className="messages-empty">Select a conversation or start a new message.</p>
            ) : (
              <>
                <div className="pane-header">{activeUser.name}</div>
                <div className="pane-body">
                  {messages.length === 0 && <p className="messages-empty">No messages yet. Say hello!</p>}
                  {messages.map((m) => (
                    <div key={m.id} className={`bubble-row ${m.senderId === me ? 'mine' : 'theirs'}`}>
                      <div className="bubble">
                        <p>{m.messageText}</p>
                        <span className="bubble-meta">
                          {formatStamp(m.date)}
                          <button className="bubble-delete" onClick={() => handleDelete(m)} title="Delete for me">Delete</button>
                        </span>
                      </div>
                    </div>
                  ))}
                  <div ref={bottomRef} />
                </div>
                <form className="pane-compose" onSubmit={handleSend}>
                  <input
                    type="text"
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    placeholder="Type a message..."
                    maxLength={2000}
                  />
                  <button type="submit" disabled={sending || !draft.trim()}>Send</button>
                </form>
              </>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

export default Messages;