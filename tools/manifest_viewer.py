#!/usr/bin/env python3
"""
Gold Manifest Viewer — local web UI for browsing and copying gold labels.

Usage:
    python tools/manifest_viewer.py [--port 8765] [--phase warmup]

Opens a browser with:
- Searchable/filterable question list
- Rendered gold pages (markdown → HTML)
- One-click copy buttons for labeler/verifier skill prompts
"""

import argparse
import json
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / ".claude" / "skills"

# ── HTML template ──────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gold Manifest Viewer</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
:root {
  --bg: #0d1117; --surface: #161b22; --border: #30363d;
  --text: #e6edf3; --text-muted: #8b949e; --accent: #58a6ff;
  --green: #3fb950; --yellow: #d29922; --red: #f85149;
  --orange: #db6d28;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  background: var(--bg); color: var(--text); display: flex; height: 100vh; overflow: hidden; }

/* ── Sidebar ── */
#sidebar { width: 380px; min-width: 320px; border-right: 1px solid var(--border);
  display: flex; flex-direction: column; background: var(--surface); }
#sidebar-header { padding: 12px; border-bottom: 1px solid var(--border); }
#sidebar-header h2 { font-size: 14px; color: var(--text-muted); margin-bottom: 8px; }
#search { width: 100%; padding: 8px 10px; background: var(--bg); border: 1px solid var(--border);
  border-radius: 6px; color: var(--text); font-size: 13px; outline: none; }
#search:focus { border-color: var(--accent); }
#filters { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
#filters select { padding: 4px 8px; background: var(--bg); border: 1px solid var(--border);
  border-radius: 4px; color: var(--text); font-size: 12px; }
#sidebar-stats { padding: 6px 12px; font-size: 11px; color: var(--text-muted);
  border-bottom: 1px solid var(--border); }

#question-list { flex: 1; overflow-y: auto; }
.q-item { padding: 10px 12px; border-bottom: 1px solid var(--border); cursor: pointer;
  transition: background 0.15s; }
.q-item:hover { background: rgba(88,166,255,0.08); }
.q-item.active { background: rgba(88,166,255,0.15); border-left: 3px solid var(--accent); }
.q-item .q-text { font-size: 13px; line-height: 1.4; display: -webkit-box;
  -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.q-item .q-meta { display: flex; gap: 6px; margin-top: 4px; font-size: 11px; }
.q-item .q-meta span { padding: 1px 6px; border-radius: 3px; }
.tag-type { background: rgba(88,166,255,0.15); color: var(--accent); }
.tag-bucket { background: rgba(63,185,80,0.15); color: var(--green); }
.tag-status { background: rgba(210,153,34,0.15); color: var(--yellow); }
.tag-conf { background: rgba(219,109,40,0.15); color: var(--orange); }
.tag-answerability { background: rgba(248,81,73,0.15); color: var(--red); }
.row-num { color: var(--text-muted); font-size: 11px; font-weight: 700; margin-right: 4px; font-family: monospace; }

/* ── Main panel ── */
#main { flex: 1; overflow-y: auto; padding: 24px 32px; }
#main.empty { display: flex; align-items: center; justify-content: center; }
#main.empty p { color: var(--text-muted); font-size: 15px; }

.section { margin-bottom: 24px; }
.section-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px;
  color: var(--text-muted); margin-bottom: 8px; font-weight: 600; }

#q-header h1 { font-size: 20px; line-height: 1.4; margin-bottom: 12px; }
.meta-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 8px 16px; }
.meta-item { font-size: 13px; }
.meta-item .label { color: var(--text-muted); }
.meta-item .value { font-weight: 600; }

#gold-answer-box { background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 16px; font-size: 14px; line-height: 1.6; }
#gold-answer-box .char-count { float: right; font-size: 11px; color: var(--text-muted); }

#notes-box { background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 16px; font-size: 13px; line-height: 1.5;
  color: var(--text-muted); white-space: pre-wrap; }

#ref-ft-box { background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 16px; font-size: 13px; line-height: 1.5; }

/* ── Pages ── */
.page-card { background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; margin-bottom: 12px; overflow: hidden; }
.page-card-header { padding: 10px 14px; border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center;
  background: rgba(88,166,255,0.04); cursor: pointer; }
.page-card-header .page-label { font-size: 13px; font-weight: 600; }
.page-card-header .doc-id { font-size: 11px; color: var(--text-muted); font-family: monospace; }
.page-card-body { padding: 16px; max-height: 600px; overflow-y: auto; }
.page-card-body.collapsed { display: none; }
.page-card-body h1,.page-card-body h2,.page-card-body h3 { margin: 12px 0 6px; }
.page-card-body p { margin: 6px 0; line-height: 1.6; }
.page-card-body table { border-collapse: collapse; margin: 8px 0; width: 100%; }
.page-card-body th,.page-card-body td { border: 1px solid var(--border); padding: 6px 10px;
  font-size: 13px; text-align: left; }
.page-card-body th { background: rgba(88,166,255,0.06); }
.page-card-body code { background: rgba(88,166,255,0.1); padding: 1px 4px; border-radius: 3px;
  font-size: 12px; }
.page-card-body pre { background: var(--bg); padding: 12px; border-radius: 6px;
  overflow-x: auto; margin: 8px 0; }
.page-card-body blockquote { border-left: 3px solid var(--accent); padding-left: 12px;
  color: var(--text-muted); margin: 8px 0; }

/* ── Copy buttons ── */
#copy-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
.copy-btn { padding: 8px 14px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text); cursor: pointer; font-size: 13px;
  transition: all 0.15s; display: flex; align-items: center; gap: 6px; }
.copy-btn:hover { border-color: var(--accent); background: rgba(88,166,255,0.08); }
.copy-btn.copied { border-color: var(--green); color: var(--green); }
.copy-btn-primary { border-color: var(--accent); background: rgba(88,166,255,0.12); font-weight: 600; }
.copy-btn svg { width: 14px; height: 14px; }

/* ── Status buttons ── */
#status-bar { display: flex; gap: 8px; flex-wrap: wrap; }
.status-btn { padding: 6px 14px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface); color: var(--text-muted); cursor: pointer; font-size: 12px;
  font-weight: 600; transition: all 0.15s; }
.status-btn:hover { opacity: 0.85; }
.status-btn.active { color: #000; }
.status-btn[data-status="drafted"] { }
.status-btn[data-status="audited"].active { background: var(--green); border-color: var(--green); }
.status-btn[data-status="flagged"].active { background: var(--red); border-color: var(--red); }
.status-btn[data-status="fixed"].active { background: var(--accent); border-color: var(--accent); }
.status-btn[data-status="drafted"].active { background: var(--yellow); border-color: var(--yellow); }

/* sidebar status colors */
.q-item .tag-status-audited { background: rgba(63,185,80,0.2); color: var(--green); }
.q-item .tag-status-flagged { background: rgba(248,81,73,0.2); color: var(--red); }
.q-item .tag-status-fixed { background: rgba(88,166,255,0.2); color: var(--accent); }
.q-item .tag-status-drafted { background: rgba(210,153,34,0.15); color: var(--yellow); }

/* ── Toast ── */
#toast { position: fixed; bottom: 24px; right: 24px; background: var(--green);
  color: #000; padding: 10px 20px; border-radius: 8px; font-size: 13px; font-weight: 600;
  opacity: 0; transform: translateY(10px); transition: all 0.3s; pointer-events: none; z-index: 999; }
#toast.show { opacity: 1; transform: translateY(0); }

/* ── Keyboard shortcuts hint ── */
#kb-hint { position: fixed; bottom: 24px; left: 24px; font-size: 11px;
  color: var(--text-muted); }
kbd { background: var(--surface); border: 1px solid var(--border); padding: 1px 5px;
  border-radius: 3px; font-size: 11px; }
</style>
</head>
<body>

<div id="sidebar">
  <div id="sidebar-header">
    <h2>Gold Manifest (PHASE_PLACEHOLDER)</h2>
    <input id="search" type="text" placeholder="Search questions… (Ctrl+K)">
    <div id="filters">
      <input id="f-row" type="text" placeholder="Row # (e.g. 42, 1-50)" style="width:120px;padding:4px 8px;background:var(--bg);border:1px solid var(--border);border-radius:4px;color:var(--text);font-size:12px;">
      <input id="f-qid" type="text" placeholder="Question ID prefix" style="width:130px;padding:4px 8px;background:var(--bg);border:1px solid var(--border);border-radius:4px;color:var(--text);font-size:12px;">
      <select id="f-type"><option value="">All types</option></select>
      <select id="f-bucket"><option value="">All buckets</option></select>
      <select id="f-status"><option value="">All statuses</option></select>
      <select id="f-answerability"><option value="">All answerability</option></select>
    </div>
  </div>
  <div id="sidebar-stats"></div>
  <div id="question-list"></div>
</div>

<div id="main" class="empty">
  <p>Select a question from the sidebar</p>
</div>

<div id="toast"></div>
<div id="kb-hint"><kbd>↑</kbd><kbd>↓</kbd> navigate &nbsp; <kbd>Ctrl+K</kbd> search &nbsp; <kbd>1</kbd> audit prompt &nbsp; <kbd>0</kbd> JSON row &nbsp; <kbd>a</kbd> audited &nbsp; <kbd>f</kbd> flagged &nbsp; <kbd>x</kbd> fixed &nbsp; <kbd>d</kbd> drafted &nbsp; Row: "42" or "1-50"</div>

<script>
let manifest = [];
let currentIdx = -1;
let pageCache = {};

async function init() {
  const res = await fetch('/api/manifest');
  manifest = await res.json();
  populateFilters();
  renderList();
}

function populateFilters() {
  const types = new Set(), buckets = new Set(), statuses = new Set(), answerabilities = new Set();
  manifest.forEach(r => {
    types.add(r.answer_type);
    buckets.add(r.bucket);
    statuses.add(r.review_status || 'unknown');
    answerabilities.add(r.answerability || 'unknown');
  });
  fillSelect('f-type', types);
  fillSelect('f-bucket', buckets);
  fillSelect('f-status', statuses);
  fillSelect('f-answerability', answerabilities);
}

function fillSelect(id, values) {
  const sel = document.getElementById(id);
  const first = sel.firstElementChild;
  sel.innerHTML = '';
  sel.appendChild(first);
  [...values].sort().forEach(v => {
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    sel.appendChild(o);
  });
}

function parseRowFilter(raw) {
  // Supports: "42", "1-50", "100-200", "" (no filter)
  raw = raw.trim();
  if (!raw) return null;
  if (raw.includes('-')) {
    const [a, b] = raw.split('-').map(Number);
    if (!isNaN(a) && !isNaN(b)) return { min: a, max: b };
  }
  const n = parseInt(raw, 10);
  if (!isNaN(n)) return { min: n, max: n };
  return null;
}

function getFiltered() {
  const q = document.getElementById('search').value.toLowerCase();
  const ft = document.getElementById('f-type').value;
  const fb = document.getElementById('f-bucket').value;
  const fs = document.getElementById('f-status').value;
  const fa = document.getElementById('f-answerability').value;
  const rowRange = parseRowFilter(document.getElementById('f-row').value);
  const qidPrefix = document.getElementById('f-qid').value.trim().toLowerCase();
  return manifest.filter((r, i) => {
    const rowNum = i + 1;
    if (rowRange && (rowNum < rowRange.min || rowNum > rowRange.max)) return false;
    if (qidPrefix && !r.question_id.toLowerCase().startsWith(qidPrefix)) return false;
    if (q && !r.question_text.toLowerCase().includes(q) && !r.question_id.toLowerCase().includes(q)) return false;
    if (ft && r.answer_type !== ft) return false;
    if (fb && r.bucket !== fb) return false;
    if (fs && (r.review_status || 'unknown') !== fs) return false;
    if (fa && (r.answerability || 'unknown') !== fa) return false;
    return true;
  });
}

function renderList() {
  const filtered = getFiltered();
  const auditedCount = manifest.filter(r => r.review_status === 'audited').length;
  const flaggedCount = manifest.filter(r => r.review_status === 'flagged').length;
  const fixedCount = manifest.filter(r => r.review_status === 'fixed').length;
  const doneCount = auditedCount + fixedCount;
  document.getElementById('sidebar-stats').textContent =
    `${filtered.length} / ${manifest.length} shown · ${doneCount} done (${auditedCount} ok, ${fixedCount} fixed, ${flaggedCount} flagged)`;
  const list = document.getElementById('question-list');
  list.innerHTML = filtered.map((r, i) => {
    const globalIdx = manifest.indexOf(r);
    const rowNum = globalIdx + 1;
    return `<div class="q-item${globalIdx === currentIdx ? ' active' : ''}"
                data-idx="${globalIdx}" onclick="selectQuestion(${globalIdx})">
      <div class="q-text"><span class="row-num">#${rowNum}</span> ${escHtml(r.question_text)}</div>
      <div class="q-meta">
        <span class="tag-type">${r.answer_type}</span>
        <span class="tag-bucket">${r.bucket}</span>
        <span class="tag-status-${r.review_status || 'drafted'}">${r.review_status || 'drafted'}</span>
        ${r.answerability === 'unanswerable' ? '<span class="tag-answerability">unanswerable</span>' : ''}
      </div>
    </div>`;
  }).join('');
}

async function selectQuestion(idx) {
  currentIdx = idx;
  const r = manifest[idx];
  const main = document.getElementById('main');
  main.classList.remove('empty');

  // Update active in sidebar
  document.querySelectorAll('.q-item').forEach(el => {
    el.classList.toggle('active', parseInt(el.dataset.idx) === idx);
  });

  const answerStr = typeof r.gold_answer === 'object' ? JSON.stringify(r.gold_answer)
    : String(r.gold_answer);
  const charCount = answerStr.length;

  const rowNum = idx + 1;
  let html = `
    <div class="section" id="q-header">
      <h1><span class="row-num" style="color:var(--accent);font-size:14px;font-weight:700;margin-right:8px">#${rowNum}</span>${escHtml(r.question_text)}</h1>
      <div class="meta-grid">
        <div class="meta-item"><span class="label">Row: </span><span class="value">#${rowNum} / ${manifest.length}</span></div>
        <div class="meta-item"><span class="label">ID: </span><span class="value" style="font-family:monospace;font-size:11px">${r.question_id.slice(0,12)}…</span></div>
        <div class="meta-item"><span class="label">Type: </span><span class="value">${r.answer_type}</span></div>
        <div class="meta-item"><span class="label">Bucket: </span><span class="value">${r.bucket}</span></div>
        <div class="meta-item"><span class="label">Answerability: </span><span class="value">${r.answerability || '?'}</span></div>
        <div class="meta-item"><span class="label">Confidence: </span><span class="value">${r.label_confidence || '?'}</span></div>
        <div class="meta-item"><span class="label">Status: </span><span class="value">${r.review_status || '?'}</span></div>
      </div>
    </div>

    <div class="section">
      <div class="section-title">Review Status</div>
      <div id="status-bar">
        ${['drafted','audited','flagged','fixed'].map(s =>
          `<button class="status-btn${(r.review_status||'drafted')===s?' active':''}" data-status="${s}" onclick="setStatus('${s}')">${s}</button>`
        ).join('')}
      </div>
    </div>

    <div class="section">
      <div class="section-title">Gold Answer</div>
      <div id="gold-answer-box">
        <span class="char-count">${charCount} chars</span>
        ${escHtml(answerStr)}
      </div>
    </div>`;

  if (r.reference_free_text) {
    html += `
    <div class="section">
      <div class="section-title">Reference Free Text</div>
      <div id="ref-ft-box">${escHtml(r.reference_free_text)}</div>
    </div>`;
  }

  if (r.notes) {
    html += `
    <div class="section">
      <div class="section-title">Notes</div>
      <div id="notes-box">${escHtml(r.notes)}</div>
    </div>`;
  }

  // Copy buttons
  const copyIcon = `<svg viewBox="0 0 16 16" fill="currentColor" style="width:14px;height:14px"><path d="M0 6.75C0 5.784.784 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z"/><path d="M5 1.75C5 .784 5.784 0 6.75 0h7.5C15.216 0 16 .784 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z"/></svg>`;
  html += `
    <div class="section">
      <div class="section-title">Copy to Clipboard</div>
      <div id="copy-bar">
        <button class="copy-btn copy-btn-primary" onclick="copyAudit()" title="1: Full audit prompt with pages">
          ${copyIcon} Audit Prompt
        </button>
        <button class="copy-btn" onclick="copyRow()" title="0: JSON row only">
          ${copyIcon} JSON Row
        </button>
      </div>
    </div>`;

  // Gold pages
  const pages = r.gold_primary_pages || [];
  if (pages.length > 0) {
    html += `<div class="section"><div class="section-title">Gold Primary Pages (${pages.reduce((s,p)=>s+p.page_numbers.length,0)} pages)</div>`;
    for (const pg of pages) {
      for (const pn of pg.page_numbers) {
        const pageKey = `${pg.doc_id}/page-${String(pn).padStart(3,'0')}`;
        html += `
        <div class="page-card" id="pc-${pg.doc_id.slice(0,8)}-${pn}">
          <div class="page-card-header" onclick="togglePage(this)">
            <span class="page-label">Page ${pn}</span>
            <span class="doc-id">${pg.doc_id.slice(0,16)}…</span>
          </div>
          <div class="page-card-body" data-key="${pageKey}">
            <em style="color:var(--text-muted)">Loading…</em>
          </div>
        </div>`;
      }
    }
    html += `</div>`;
  } else {
    html += `<div class="section"><div class="section-title">Gold Primary Pages</div>
      <p style="color:var(--text-muted);font-size:13px">No pages (absence-based answer)</p></div>`;
  }

  main.innerHTML = html;
  main.scrollTop = 0;

  // Load pages
  for (const pg of pages) {
    for (const pn of pg.page_numbers) {
      const key = `${pg.doc_id}/page-${String(pn).padStart(3,'0')}`;
      loadPage(key);
    }
  }
}

async function loadPage(key) {
  const el = document.querySelector(`.page-card-body[data-key="${key}"]`);
  if (!el) return;
  if (pageCache[key]) { el.innerHTML = pageCache[key]; return; }
  try {
    const res = await fetch(`/api/page?key=${encodeURIComponent(key)}`);
    if (!res.ok) { el.innerHTML = `<em style="color:var(--red)">Page not found</em>`; return; }
    const md = await res.text();
    const rendered = marked.parse(md);
    pageCache[key] = rendered;
    el.innerHTML = rendered;
  } catch (e) {
    el.innerHTML = `<em style="color:var(--red)">Error loading page</em>`;
  }
}

function togglePage(header) {
  header.nextElementSibling.classList.toggle('collapsed');
}

function escHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2000);
}

function copyRow() {
  const r = manifest[currentIdx];
  navigator.clipboard.writeText(JSON.stringify(r, null, 2));
  toast('JSON row copied!');
}

async function copyAudit() {
  const r = manifest[currentIdx];

  // Load page markdown for all gold pages
  let pageTexts = [];
  for (const pg of (r.gold_primary_pages || [])) {
    for (const pn of pg.page_numbers) {
      const key = `${pg.doc_id}/page-${String(pn).padStart(3,'0')}`;
      try {
        const res = await fetch(`/api/page?key=${encodeURIComponent(key)}`);
        if (res.ok) {
          const md = await res.text();
          pageTexts.push(`--- PAGE: ${pg.doc_id} p${pn} ---\n\n${md}`);
        }
      } catch {}
    }
  }

  const answerStr = typeof r.gold_answer === 'object' ? JSON.stringify(r.gold_answer) : String(r.gold_answer);

  const prompt = `You are auditing a gold-standard label for a legal RAG competition over a DIFC (Dubai International Financial Centre) legal corpus. I'll give you a question, the current gold answer, and the full text of every cited page. Check everything and tell me what's wrong and what to fix.

## Competition scoring context (organizer rules)

This competition scores submissions with: Total = (0.7 * deterministic_accuracy + 0.3 * assistant_quality) * GROUNDING * telemetry * ttft_factor

**Grounding is a MULTIPLIER** — even perfect answers score 0 if grounding is wrong.

Grounding uses F-beta (β=2.5): recall-weighted, so **missing a gold page costs ~6x more than an extra page**.

### Organizer grounding principles
- "What pages would you show someone to justify your answer?" — the minimal set at the FULL SCOPE of the question.
- "Minimal" = relative to the claim being proved. You need every page required to justify the answer at the scope asked. If the question names two cases, two laws, or two entities → grounding must reflect ALL of them, even if one alone logically proves the answer.
- For multi-case comparison/overlap questions: "cite pages from ALL relevant cases. The grounding should reflect the full scope referenced in the question."
- When a date appears on multiple pages, the golden set prefers the page where the label explicitly matches the question wording (e.g., "Date of issue:" label, not a date inferred from the title).
- If the corpus contains no information to answer the question, pages should be empty ([]).
- For boolean false from absence → empty pages. For boolean false from a specific provision → cite that provision's page.
- Both empty predicted + empty gold = grounding 1.0.

### Answer type rules
- boolean: JSON true/false (exact match)
- number: numeric value only, ±1% tolerance
- date: YYYY-MM-DD exact match
- name: normalized exact match (strip().lower())
- names: JSON array of strings, Jaccard similarity over normalized sets
- free_text: scored by LLM judge on 5 criteria (correctness, completeness, grounding, confidence calibration, clarity), each 0 or 1. Max 280 chars, 1-3 sentences. The judge sees the question, a hidden reference answer, our answer, and our cited pages as context.

## The question

- question_id: ${r.question_id}
- question_text: ${r.question_text}
- answer_type: ${r.answer_type}
- bucket: ${r.bucket}
- answerability: ${r.answerability || 'answerable'}

## Current gold label

- gold_answer: ${answerStr}
- gold_primary_pages: ${JSON.stringify(r.gold_primary_pages)}
${r.reference_free_text ? `- reference_free_text: ${r.reference_free_text}` : ''}
${r.notes ? `- notes: ${r.notes}` : ''}

## Cited page contents

${pageTexts.length > 0 ? pageTexts.join('\n\n') : '(no pages — absence-based answer)'}

## What to check

### 1. Answer correctness
- Is the gold_answer factually correct based on the page contents?
- For boolean: does the evidence on the pages support true/false?
- For deterministic (number, date, name, names): is the extracted value exactly right?
- For free_text: is the answer accurate and complete given the evidence?

### 2. Grounding — phrase by phrase
Go through gold_answer word by word. For EACH claim or phrase:
- Find the exact supporting text on one of the cited pages
- Flag any phrase where the answer uses different vocabulary than the page (e.g., answer says "Law No. 2 of 2018" but page says "this Law")
- Flag tense mismatches, abbreviation expansions, or paraphrasing not on the page

### 3. Page correctness
For each cited page:
- Verify the evidence the answer needs is actually on THAT page number (off-by-one errors are common)
- Apply the strict necessity test: if you remove this page, can the answer still be fully verified from the remaining pages? If yes, flag as unnecessary.

### 4. Missing pages — THIS IS CRITICAL
The most common labeling error is missing grounding pages. Look hard for these:
- Does the gold_answer make claims that aren't directly supported by ANY of the provided pages? If so, a page is missing.
- Read the provided pages carefully — do they reference other pages, articles, or sections that the answer depends on but aren't cited?
- For comparison/overlap questions: are pages from ALL relevant documents cited?
- For article/law questions: does the article span multiple pages? If so, all pages must be cited.
- Tell me specifically which doc_id + page_number is likely missing and why, based on clues in the provided pages (cross-references, "see Article X", continuation markers, etc.)

${r.answer_type === 'free_text' ? `### 5. Free-text quality (since this is free_text)
- Completeness: does the answer cover the key operative facts from the pages?
- Confidence calibration: is the tone appropriate? (definitive for court orders, hedged for uncertain)
- Clarity: direct, concise, ~280 chars?
- If gold_primary_pages is empty, the answer should be a minimal absence statement only.` : ''}

## Output format

Be concise — no preamble, no restating the question, no "Let me analyze..." filler. Go straight to findings.

0. **Question ID**: ${r.question_id} / question_text truncated to 50 chars: "${r.question_text.slice(0,50)}…"
1. **Verdict**: correct / needs_fix
2. **Issues found** (if any): one line per issue — what's wrong, exact page quote, fix
3. **Suggested gold_answer** (if the current one has problems)
4. **Suggested gold_primary_pages** (if pages need to change)

If everything checks out, just say "Verdict: correct" with a 1-2 line confirmation. Don't enumerate every check that passed.`;

  await navigator.clipboard.writeText(prompt);

  // Flash
  const btn = document.querySelector('.copy-btn-primary');
  if (btn) { btn.classList.add('copied'); setTimeout(() => btn.classList.remove('copied'), 2000); }
  toast(`Audit prompt copied (${(prompt.length/1024).toFixed(1)}KB)`);
}

async function setStatus(status) {
  if (currentIdx < 0) return;
  const r = manifest[currentIdx];
  const res = await fetch('/api/set-status', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question_id: r.question_id, review_status: status})
  });
  if (res.ok) {
    r.review_status = status;
    // Update buttons
    document.querySelectorAll('.status-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.status === status);
    });
    renderList();
    toast(`Status → ${status}`);
  } else {
    toast('Failed to save status');
  }
}

// ── Event listeners ──
document.getElementById('search').addEventListener('input', renderList);
document.getElementById('f-row').addEventListener('input', renderList);
document.getElementById('f-qid').addEventListener('input', renderList);
document.getElementById('f-type').addEventListener('change', renderList);
document.getElementById('f-bucket').addEventListener('change', renderList);
document.getElementById('f-status').addEventListener('change', renderList);
document.getElementById('f-answerability').addEventListener('change', renderList);

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
    e.preventDefault();
    document.getElementById('search').focus();
    document.getElementById('search').select();
    return;
  }
  // Arrow keys navigate questions
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    const filtered = getFiltered();
    if (filtered.length === 0) return;
    e.preventDefault();
    const curFilterIdx = filtered.indexOf(manifest[currentIdx]);
    let nextFilterIdx;
    if (e.key === 'ArrowDown') {
      nextFilterIdx = curFilterIdx < filtered.length - 1 ? curFilterIdx + 1 : 0;
    } else {
      nextFilterIdx = curFilterIdx > 0 ? curFilterIdx - 1 : filtered.length - 1;
    }
    const globalIdx = manifest.indexOf(filtered[nextFilterIdx]);
    selectQuestion(globalIdx);
    // Scroll sidebar item into view
    const active = document.querySelector('.q-item.active');
    if (active) active.scrollIntoView({ block: 'nearest' });
    return;
  }
  // Number keys for copy shortcuts (when not in input)
  if (document.activeElement.tagName === 'INPUT') return;
  if (currentIdx < 0) return;
  if (e.key === '1') copyAudit();
  if (e.key === '0') copyRow();
  if (e.key === 'a') setStatus('audited');
  if (e.key === 'f') setStatus('flagged');
  if (e.key === 'x') setStatus('fixed');
  if (e.key === 'd') setStatus('drafted');
});

init();
</script>
</body>
</html>"""

# ── Server ─────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    phase = "warmup"

    def log_message(self, format, *args):
        pass  # quiet

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/set-status":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            qid = body["question_id"]
            new_status = body["review_status"]
            self.update_manifest_status(qid, new_status)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
        else:
            self.send_error(404)

    def update_manifest_status(self, question_id, new_status):
        manifest_path = ROOT / "data" / "processed" / "labels" / f"{self.phase}_gold_manifest.jsonl"
        lines = manifest_path.read_text().splitlines()
        new_lines = []
        for line in lines:
            if not line.strip():
                new_lines.append(line)
                continue
            row = json.loads(line)
            if row["question_id"] == question_id:
                row["review_status"] = new_status
                new_lines.append(json.dumps(row, ensure_ascii=False))
            else:
                new_lines.append(line)
        manifest_path.write_text("\n".join(new_lines) + "\n")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/":
            self.respond_html()
        elif path == "/api/manifest":
            self.respond_manifest()
        elif path == "/api/skills":
            self.respond_skills()
        elif path == "/api/page":
            key = qs.get("key", [None])[0]
            self.respond_page(key)
        else:
            self.send_error(404)

    def respond_html(self):
        html = HTML.replace("PHASE_PLACEHOLDER", self.phase)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode())

    def respond_manifest(self):
        manifest_path = ROOT / "data" / "processed" / "labels" / f"{self.phase}_gold_manifest.jsonl"
        rows = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(rows).encode())

    def respond_skills(self):
        result = {}
        for skill_dir in SKILLS_DIR.iterdir():
            if skill_dir.is_dir():
                skill_file = skill_dir / "SKILL.md"
                if skill_file.exists():
                    result[skill_dir.name] = skill_file.read_text()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

    def respond_page(self, key):
        if not key:
            self.send_error(400, "Missing key parameter")
            return
        page_path = ROOT / "artifacts" / "runtime" / self.phase / "pages" / f"{key}.md"
        if not page_path.exists():
            self.send_error(404, f"Page not found: {key}")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(page_path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description="Gold Manifest Viewer")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--phase", default="warmup", choices=["warmup", "final"])
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    Handler.phase = args.phase

    class ReusableHTTPServer(HTTPServer):
        allow_reuse_address = True

    server = ReusableHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Manifest Viewer running at {url}  (phase={args.phase})")
    print("Press Ctrl+C to stop")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
