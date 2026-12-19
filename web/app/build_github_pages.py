"""Xuất bản Web tĩnh hoàn chỉnh cho GitHub Pages vào thư mục `docs/` ở gốc repository.

Hỗ trợ đầy đủ tính năng của phiên bản FastAPI mới nhất mà không cần backend Python:
  - Trắc nghiệm 3 dạng kết hợp (4 lựa chọn, Đúng/Sai 4 ý, Kéo thả lý thuyết)
  - Chế độ Làm bài | Chế độ ôn tập | Ôn lại câu sai
  - Công cụ Giáo viên (tạo/sửa mã đề, xuất Word .doc và in PDF khổ A4)
  - Hỏi – Đáp Hóa học (RAG trên trình duyệt: BM25 + mở rộng Việt–IUPAC + gọi Gemini API trực tiếp bằng key người dùng)
  - Xem trực tiếp ảnh cục bộ (./images/) và SGK PDF (./pdfs/#page=N)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from rag_chemistry import BASE_DIR, CHUNKS_PATH, IMAGES_DIR, PROJECT_ROOT, RAW_DIR
from web_app import (
    BOOK_TO_PDF,
    EXAMS_PATH,
    GRADE_DEFAULT_PDF,
    QUESTION_TYPES_ORDER,
    enrich_question,
    load_pdf_offsets,
    load_questions_db,
    parse_page_number,
)

STATIC_INDEX_SRC = APP_DIR / "static" / "index.html"

STATIC_SHIM_JS = r"""
<script id="static-pages-shim">
(function () {
  const DATA_BASE = './data';
  const CACHE = { meta: null, questions: null, chunks: null, seedExams: null };
  const EXAMS_KEY = 'STATIC_EXAMS_V1';
  const FB_KEY = 'STATIC_FEEDBACK_V1';
  const KEY_LOCAL = 'GEMINI_API_KEY_LOCAL';
  const GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent';

  function jsonResp(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }

  function extractDriveId(u) {
    const m = String(u || '').match(/\/d\/([^/]+)|[?&]id=([^&]+)/);
    return m ? (m[1] || m[2] || '') : '';
  }

  function rewriteAssetUrl(url) {
    if (!url || typeof url !== 'string') return url;
    if (url.startsWith('/local-images/')) return './images/' + url.slice('/local-images/'.length);
    if (url.startsWith('/pdfs/')) return './pdfs/' + url.slice('/pdfs/'.length);
    if (url.startsWith('/api/image?')) {
      try {
        const u = new URL(url, location.origin);
        const target = u.searchParams.get('url') || '';
        const fid = extractDriveId(target);
        if (fid) return './images/' + fid + '.png';
        return target;
      } catch (e) { return url; }
    }
    return url;
  }

  // Rewrite dynamically inserted <img src> and <iframe src> paths for GitHub Pages relative paths
  const origSetAttr = Element.prototype.setAttribute;
  Element.prototype.setAttribute = function (name, value) {
    if ((name === 'src' || name === 'href') && typeof value === 'string') {
      value = rewriteAssetUrl(value);
    }
    return origSetAttr.call(this, name, value);
  };
  const imgSrcDesc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
  if (imgSrcDesc && imgSrcDesc.set) {
    Object.defineProperty(HTMLImageElement.prototype, 'src', {
      get: imgSrcDesc.get,
      set(v) { imgSrcDesc.set.call(this, rewriteAssetUrl(v)); },
    });
  }
  const iframeSrcDesc = Object.getOwnPropertyDescriptor(HTMLIFrameElement.prototype, 'src');
  if (iframeSrcDesc && iframeSrcDesc.set) {
    Object.defineProperty(HTMLIFrameElement.prototype, 'src', {
      get: iframeSrcDesc.get,
      set(v) { iframeSrcDesc.set.call(this, rewriteAssetUrl(v)); },
    });
  }

  // Observe innerHTML inserts containing /api/image? or /local-images/
  function fixNodeAssets(root) {
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll('img[src^="/"], iframe[src^="/"], a[href^="/pdfs/"]').forEach(el => {
      const attr = el.tagName === 'A' ? 'href' : 'src';
      const cur = el.getAttribute(attr);
      const next = rewriteAssetUrl(cur);
      if (next !== cur) origSetAttr.call(el, attr, next);
    });
  }
  const mo = new MutationObserver(muts => {
    for (const m of muts) {
      for (const node of m.addedNodes) {
        if (node.nodeType === 1) {
          if (node.matches && node.matches('img[src^="/"], iframe[src^="/"], a[href^="/pdfs/"]')) {
            const attr = node.tagName === 'A' ? 'href' : 'src';
            const next = rewriteAssetUrl(node.getAttribute(attr));
            origSetAttr.call(node, attr, next);
          }
          fixNodeAssets(node);
        }
      }
    }
  });
  document.addEventListener('DOMContentLoaded', () => {
    mo.observe(document.body, { childList: true, subtree: true });
    fixNodeAssets(document.body);
  });

  async function loadJsonOnce(key, file) {
    if (!CACHE[key]) {
      const r = await rawFetch(`${DATA_BASE}/${file}`);
      if (!r.ok) throw new Error(`Không tải được ${file}`);
      CACHE[key] = await r.json();
    }
    return CACHE[key];
  }

  async function getAllExams() {
    const seed = await loadJsonOnce('seedExams', 'exams.json').catch(() => ({}));
    const local = JSON.parse(localStorage.getItem(EXAMS_KEY) || '{}');
    return { ...seed, ...local };
  }

  function saveLocalExam(exam) {
    const local = JSON.parse(localStorage.getItem(EXAMS_KEY) || '{}');
    local[exam.code] = exam;
    localStorage.setItem(EXAMS_KEY, JSON.stringify(local));
  }

  const Q_TYPES_ORDER = ['Trắc nghiệm 1 phương án đúng', 'Trắc nghiệm đúng sai', 'Trả lời ngắn'];
  function shuffleArr(arr) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
  function sampleBalancedTypes(pool, k) {
    if (k <= 0 || !pool.length) return [];
    k = Math.min(k, pool.length);
    const buckets = { 'Trắc nghiệm 1 phương án đúng': [], 'Trắc nghiệm đúng sai': [], 'Trả lời ngắn': [] };
    const extras = [];
    for (const item of pool) {
      const qt = item.question_type || 'Trắc nghiệm 1 phương án đúng';
      if (buckets[qt]) buckets[qt].push(item);
      else extras.push(item);
    }
    for (const qt of Q_TYPES_ORDER) buckets[qt] = shuffleArr(buckets[qt]);
    const active = shuffleArr(Q_TYPES_ORDER.filter(qt => buckets[qt].length > 0));
    const selected = [];
    while (selected.length < k) {
      let picked = false;
      for (const qt of active) {
        if (buckets[qt].length && selected.length < k) {
          selected.push(buckets[qt].pop());
          picked = true;
        }
      }
      if (!picked) break;
    }
    while (selected.length < k && extras.length) selected.push(extras.pop());
    return selected;
  }

  // Client-side Vietnam-IUPAC expansion & keyword scoring for RAG
  const SYNONYMS = [
    [/rượu\s+etylic|ancol\s+etylic/gi, 'ethylic alcohol ethanol c2h5oh'],
    [/axit\s+axetic/gi, 'acetic acid ch3cooh'],
    [/axit\s+sunfuric/gi, 'sulfuric acid h2so4'],
    [/axit\s+clohidric|axit\s+clohiđric/gi, 'hydrochloric acid hcl'],
    [/axit\s+nitric/gi, 'nitric acid hno3'],
    [/\baxit\b/gi, 'acid'],
    [/\bbazơ\b|\bbazo\b/gi, 'base kiềm'],
    [/\boxit\b/gi, 'oxide'],
    [/amoniac/gi, 'ammonia nh3'],
    [/lưu\s+huỳnh/gi, 'sulfur'],
    [/\bnitơ\b/gi, 'nitrogen n2'],
    [/glucozơ|glucozo/gi, 'glucose'],
    [/fructozơ|fructozo/gi, 'fructose'],
    [/saccarozơ|saccarozo/gi, 'saccharose'],
    [/xenlulozơ|xenlulozo/gi, 'cellulose'],
    [/anđehit|andehit/gi, 'aldehyde carbonyl'],
    [/\beste\b/gi, 'ester'],
    [/\bamin\b/gi, 'amine'],
    [/\bankan\b/gi, 'alkane'],
    [/\banken\b/gi, 'alkene'],
    [/\bankin\b/gi, 'alkyne'],
    [/polime/gi, 'polymer'],
  ];
  const STOPWORDS = new Set(['là','gì','như','thế','nào','của','và','các','những','có','trong','được','với','khi','tại','vì','cho','hãy','nêu','theo','bằng','từ','đến','hay','hoặc','về','một','số','này','đó','thì','mà','để','cách']);

  function expandQuery(q) {
    let extra = [];
    for (const [re, repl] of SYNONYMS) {
      if (re.test(q)) extra.push(repl);
    }
    return extra.length ? `${q} ${extra.join(' ')}` : q;
  }
  function tokenize(s) {
    return (String(s || '').toLowerCase().match(/[a-z0-9à-ỹ]+/g) || []).filter(w => !STOPWORDS.has(w) && (w.length > 1 || 'kspchnofi'.includes(w)));
  }

  async function retrieveChunks(query, grade, bai, topK = 4) {
    const chunks = await loadJsonOnce('chunks', 'chunks.json');
    const qToks = tokenize(expandQuery(query));
    const qSet = new Set(qToks);
    const baiLow = (bai || '').trim().toLowerCase();
    const scored = [];
    for (const c of chunks) {
      if (grade && Number(c.grade) !== Number(grade)) continue;
      if (baiLow && !String(c.bai || c.title || '').toLowerCase().includes(baiLow)) continue;
      const titleLow = String(c.bai || c.title || '').toLowerCase();
      const textLow = String(c.text || '').toLowerCase();
      let score = 0;
      for (const tok of qSet) {
        if (titleLow.includes(tok)) score += 3.0;
        const m = textLow.split(tok).length - 1;
        if (m > 0) score += Math.min(m, 5) * 1.0;
      }
      if (c.dang_cau_hoi === 'Lý thuyết SGK' && textLow.length > 120) score *= 1.25;
      if (score > 0) scored.push({ ...c, score: Math.round((score / Math.max(qSet.size, 1)) * 100) / 100 });
    }
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK);
  }

  async function callGemini(promptText, apiKey, temperature = 0.15) {
    const res = await rawFetch(`${GEMINI_URL}?key=${encodeURIComponent(apiKey)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: promptText }] }],
        generationConfig: { temperature },
      }),
    });
    if (!res.ok) {
      const errTxt = await res.text().catch(() => '');
      throw new Error(`Gemini API lỗi (${res.status}): ${errTxt.slice(0, 180)}`);
    }
    const data = await res.json();
    return (((data.candidates || [])[0] || {}).content?.parts || []).map(p => p.text || '').join('');
  }

  function escapeHtmlStatic(s) {
    return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  }

  async function buildExamHtml(code) {
    const exams = await getAllExams();
    const exam = exams[code.toUpperCase()];
    if (!exam) return null;
    const allQs = await loadJsonOnce('questions', 'questions.json');
    const qMap = new Map(allQs.map(q => [q.id, q]));
    const qs = (exam.question_ids || []).map(id => qMap.get(id)).filter(Boolean);
    const bodyQ = qs.map((q, i) => `
      <p><b>Câu ${i + 1} (Lớp ${q.grade} • ${escapeHtmlStatic(q.question_type || 'Trắc nghiệm 1 phương án đúng')}):</b> ${escapeHtmlStatic(q.question)}</p>
      ${q.choices_raw ? `<p style="margin-left:16px;white-space:pre-line">${escapeHtmlStatic(q.choices_raw)}</p>` : ''}
    `).join('');
    const bodyA = qs.map((q, i) => `
      <tr>
        <td>Câu ${i + 1}</td>
        <td><b>${escapeHtmlStatic(q.correct_text || q.correct_letter || '')}</b></td>
        <td>${escapeHtmlStatic(q.source_book)} (${escapeHtmlStatic(q.source_page)})</td>
        <td>${escapeHtmlStatic(q.explanation || '')}</td>
      </tr>
    `).join('');
    return `<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>${escapeHtmlStatic(exam.title)} - ${escapeHtmlStatic(exam.code)}</title>
      <style>body{font-family:Arial,sans-serif;font-size:11pt;line-height:1.45;margin:24px;color:#0f172a}
      table{border-collapse:collapse;width:100%;margin-top:10px}
      th,td{border:1px solid #cbd5e1;padding:6px;text-align:left;font-size:10pt}
      th{background:#f1f5f9}@media print{.no-print{display:none}}</style></head><body>
      <div class="no-print" style="margin-bottom:14px"><button onclick="window.print()" style="padding:8px 14px;background:#1d4ed8;color:#fff;border:0;border-radius:6px;cursor:pointer;font-weight:600">In / Lưu thành PDF</button></div>
      <h2>${escapeHtmlStatic(exam.title)} — Mã đề: ${escapeHtmlStatic(exam.code)}</h2>
      <p>Tổng số câu: ${qs.length}</p><hr/>${bodyQ}
      <hr/><h3>BẢNG ĐÁP ÁN &amp; NGUỒN TRÍCH DẪN</h3>
      <table><tr><th>Câu</th><th>Đáp án</th><th>Nguồn SGK</th><th>Giải thích</th></tr>${bodyA}</table></body></html>`;
  }

  // Intercept Word / PDF export links in static mode
  document.addEventListener('click', async (ev) => {
    const a = ev.target && ev.target.closest ? ev.target.closest('a[href^="/api/exams/"]') : null;
    if (!a) return;
    const m = a.getAttribute('href').match(/^\/api\/exams\/([^/]+)\/export\/(word|pdf)$/i);
    if (!m) return;
    ev.preventDefault();
    const [, code, fmt] = m;
    const html = await buildExamHtml(decodeURIComponent(code));
    if (!html) return;
    if (fmt.toLowerCase() === 'word') {
      const blob = new Blob(['\ufeff' + html], { type: 'application/msword;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const dl = document.createElement('a');
      dl.href = url; dl.download = `${code.toUpperCase()}.doc`;
      document.body.appendChild(dl); dl.click(); dl.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } else {
      const w = window.open('', '_blank');
      if (w) { w.document.open(); w.document.write(html); w.document.close(); }
    }
  }, true);

  const rawFetch = window.fetch.bind(window);
  window.fetch = async function (input, init = {}) {
    const rawUrl = typeof input === 'string' ? input : (input && input.url) || '';
    if (!rawUrl.startsWith('/api/')) return rawFetch(input, init);

    const method = (init.method || 'GET').toUpperCase();
    const u = new URL(rawUrl, location.origin);
    const path = u.pathname;
    const bodyObj = init.body ? JSON.parse(init.body) : {};

    if (path === '/api/meta' && method === 'GET') {
      const meta = { ...(await loadJsonOnce('meta', 'meta.json')) };
      meta.has_api_key = Boolean((localStorage.getItem(KEY_LOCAL) || '').trim());
      return jsonResp(meta);
    }

    if (path === '/api/questions' && method === 'GET') {
      let pool = await loadJsonOnce('questions', 'questions.json');
      const grade = u.searchParams.get('grade');
      const topic = u.searchParams.get('topic');
      const difficulty = u.searchParams.get('difficulty');
      const qtype = u.searchParams.get('question_type');
      const search = u.searchParams.get('search');
      const limit = parseInt(u.searchParams.get('limit') || '10', 10);
      const offset = parseInt(u.searchParams.get('offset') || '0', 10);
      const shuffle = u.searchParams.get('shuffle') === 'true';

      if (grade) pool = pool.filter(q => Number(q.grade) === Number(grade));
      if (topic) pool = pool.filter(q => String(q.topic || '').toLowerCase() === topic.toLowerCase());
      if (qtype) pool = pool.filter(q => String(q.question_type || 'Trắc nghiệm 1 phương án đúng').toLowerCase() === qtype.toLowerCase());
      if (difficulty) pool = pool.filter(q => String(q.difficulty || '') === difficulty);
      if (search) {
        const kw = search.toLowerCase();
        pool = pool.filter(q => `${q.question} ${q.topic} ${q.source_book}`.toLowerCase().includes(kw));
      }
      const total = pool.length;
      const items = shuffle
        ? (qtype ? shuffleArr(pool).slice(0, limit) : sampleBalancedTypes(pool, limit))
        : pool.slice(offset, offset + limit);
      return jsonResp({ total, items });
    }

    if (path === '/api/exams' && method === 'GET') {
      const exams = await getAllExams();
      return jsonResp({ items: Object.values(exams).reverse() });
    }

    if (path === '/api/exams' && method === 'POST') {
      let pool = await loadJsonOnce('questions', 'questions.json');
      if (bodyObj.grade) pool = pool.filter(q => Number(q.grade) === Number(bodyObj.grade));
      if (bodyObj.topic) pool = pool.filter(q => String(q.topic || '').toLowerCase() === String(bodyObj.topic).toLowerCase());
      if (bodyObj.difficulty) pool = pool.filter(q => String(q.difficulty || '') === String(bodyObj.difficulty));
      if (!pool.length) return jsonResp({ detail: 'Không có câu hỏi phù hợp bộ lọc để tạo đề' }, 400);
      const k = Math.min(Number(bodyObj.num_questions || 10), pool.length);
      const chosen = sampleBalancedTypes(pool, k);
      const code = `${bodyObj.grade ? 'HOA' + bodyObj.grade : 'KHTN'}-${Math.floor(1000 + Math.random() * 9000)}`;
      const exam = {
        code, title: bodyObj.title || 'Đề ôn tập Hóa học',
        grade: bodyObj.grade || null, topic: bodyObj.topic || null,
        question_ids: chosen.map(q => q.id),
      };
      saveLocalExam(exam);
      return jsonResp({ exam, questions: chosen });
    }

    const mExam = path.match(/^\/api\/exams\/([^/]+)$/);
    if (mExam) {
      const code = decodeURIComponent(mExam[1]).toUpperCase();
      const exams = await getAllExams();
      if (method === 'GET') {
        const exam = exams[code];
        if (!exam) return jsonResp({ detail: `Không tìm thấy mã đề: ${code}` }, 404);
        const allQs = await loadJsonOnce('questions', 'questions.json');
        const qMap = new Map(allQs.map(q => [q.id, q]));
        return jsonResp({ exam, questions: exam.question_ids.map(id => qMap.get(id)).filter(Boolean) });
      }
      if (method === 'PUT') {
        const exam = exams[code];
        if (!exam) return jsonResp({ detail: 'Không tìm thấy mã đề' }, 404);
        const updated = { ...exam, title: (bodyObj.title || exam.title).trim(), question_ids: bodyObj.question_ids || exam.question_ids };
        saveLocalExam(updated);
        return jsonResp({ status: 'ok', exam: updated });
      }
    }

    if (path === '/api/config/api-key' && method === 'POST') {
      const key = String(bodyObj.api_key || '').trim();
      if (!key || key.length < 15 || key === 'your_gemini_api_key_here') {
        return jsonResp({ detail: 'API Key không hợp lệ. Vui lòng kiểm tra lại.' }, 400);
      }
      localStorage.setItem(KEY_LOCAL, key);
      return jsonResp({ status: 'ok', has_api_key: true });
    }

    if (path === '/api/rag/feedback' && method === 'POST') {
      const arr = JSON.parse(localStorage.getItem(FB_KEY) || '[]');
      arr.push({ ...bodyObj, timestamp: new Date().toISOString() });
      localStorage.setItem(FB_KEY, JSON.stringify(arr.slice(-100)));
      return jsonResp({ status: 'ok' });
    }

    if (path === '/api/rag/ask' && method === 'POST') {
      const apiKey = (bodyObj.api_key || localStorage.getItem(KEY_LOCAL) || '').trim();
      if (!apiKey) {
        return jsonResp({ mode: 'offline_fallback', missing_api_key: true, answer: 'Chưa cấu hình GEMINI_API_KEY.', contexts: [] });
      }
      const q = String(bodyObj.question || '').trim();
      const qClean = q.toLowerCase().replace(/[^\wà-ỹ\s]/g, '').trim();
      if (['xin chao','xin chào','chao','chào','hello','hi','hey'].includes(qClean)) {
        return jsonResp({ mode: 'gemini_multimodal_rag', answer: 'Chào bạn! Mình là trợ lý ôn tập môn Hóa học (lớp 6–12). Bạn muốn hỏi về bài học, phản ứng hay công thức Hóa học nào hôm nay?', has_image: false, out_of_scope: false, follow_ups: [], contexts: [] });
      }
      const hist = Array.isArray(bodyObj.history) ? bodyObj.history : [];
      const recentUsers = hist.filter(h => h.role === 'user').slice(-2).map(h => h.text).join(' ');
      const contexts = await retrieveChunks(`${recentUsers} ${q}`, bodyObj.grade, bodyObj.bai, 4);
      const ctxBlock = contexts.map((c, i) => `[Nguồn ${i + 1} | Lớp ${c.grade} | ${c.book} | ${c.title} | ${c.trang || 'Trang 1'}]\n${c.text}`).join('\n\n---\n\n');
      const histBlock = hist.length ? '\n### LỊCH SỬ:\n' + hist.slice(-6).map(h => `- ${h.role === 'user' ? 'Học sinh' : 'Trợ lý'}: ${String(h.text || '').slice(0, 350)}`).join('\n') : '';
      const prompt = bodyObj.choices
        ? `Bạn là trợ lý chuyên môn Hóa học (lớp 6–12). Hãy trả lời câu trắc nghiệm dựa trên NGỮ CẢNH SGK bên dưới.\n1. Dòng đầu: ĐÁP ÁN: <A/B/C/D>.\n2. Ghi rõ tên sách, bài học và số trang.\n3. Trích dẫn nội dung SGK (dùng dấu >).\n4. Giải thích ngắn gọn, dễ hiểu.\n\n### NGỮ CẢNH:\n${ctxBlock}\n\n### CÂU HỎI:\n${q}\n\n### CÁC PHƯƠNG ÁN:\n${bodyObj.choices}`
        : `Bạn là gia sư AI thân thiện, tự nhiên như Gemini, CHỈ CHUYÊN VỀ MÔN HÓA HỌC (lớp 6–12).\n- Nếu câu hỏi KHÔNG thuộc môn Hóa học thì trả lời đúng dòng: NGOÀI PHẠM VI: Mình chỉ hỗ trợ các câu hỏi liên quan đến môn Hóa học (lớp 6–12). Bạn hãy hỏi về Hóa học nhé!\n- Với câu hỏi Hóa học: diễn đạt dễ hiểu dựa trên NGỮ CẢNH SGK, BẮT BUỘC ghi rõ Tên sách, Tên bài và Số trang.\n- Cuối câu trả lời Hóa học hợp lệ thêm 1 dòng bắt đầu bằng GOI_Y: chứa 3 câu hỏi tiếp theo cách nhau bằng dấu |.\n${histBlock}\n\n### NGỮ CẢNH SGK:\n${ctxBlock}\n\n### CÂU HỎI:\n${q}`;
      try {
        let ans = await callGemini(prompt, apiKey, 0.1);
        const isOos = ans.toUpperCase().includes('NGOÀI PHẠM VI:');
        let followUps = [];
        if (!isOos && !bodyObj.choices) {
          const mFu = ans.match(/(?:^|\n)GOI_Y\s*:\s*(.+)$/i);
          if (mFu) {
            followUps = mFu[1].split('|').map(x => x.trim()).filter(Boolean).slice(0, 3);
            ans = ans.slice(0, mFu.index).trim();
          }
        }
        return jsonResp({
          mode: 'gemini_multimodal_rag', answer: ans, has_image: false,
          out_of_scope: isOos, follow_ups: followUps, contexts: isOos ? [] : contexts,
        });
      } catch (err) {
        return jsonResp({ mode: 'offline_fallback', answer: err.message, contexts: [], out_of_scope: false }, 500);
      }
    }

    if (path === '/api/rag/generate-questions' && method === 'POST') {
      const apiKey = (bodyObj.api_key || localStorage.getItem(KEY_LOCAL) || '').trim();
      if (!apiKey) return jsonResp({ detail: 'NEED_API_KEY: Chưa cấu hình GEMINI_API_KEY.' }, 400);
      const grade = Number(bodyObj.grade || 10);
      const topic = bodyObj.topic || '';
      const difficulty = bodyObj.difficulty || 'Thông hiểu';
      const qtype = bodyObj.question_type || 'Kết hợp 3 dạng';
      const n = Math.max(1, Math.min(5, Number(bodyObj.num_questions || 3)));
      const contexts = await retrieveChunks(`Lớp ${grade} ${topic} ${qtype}`, grade, topic, 5);
      const ctxBlock = contexts.map(c => `[${c.book} | ${c.title} | ${c.trang || 'Trang 1'}]\n${c.text}`).join('\n\n---\n\n');
      const prompt = `Tạo ${n} câu hỏi Hóa học Lớp ${grade}, bài '${topic || 'Tổng hợp'}', dạng '${qtype}', mức độ '${difficulty}' dựa vào NGỮ CẢNH SGK. Trả về DUY NHẤT mảng JSON hợp lệ gồm các trường: question_type, question, choices (mảng chuỗi nếu trắc nghiệm hoặc đúng/sai), correct_letter, short_answer, distractors (mảng 3 phương án nhiễu nếu trả lời ngắn), correct_answer, explanation, source_book, source_page.\n\n### NGỮ CẢNH SGK:\n${ctxBlock}`;
      try {
        const raw = await callGemini(prompt, apiKey, 0.2);
        const m = raw.match(/\[[\s\S]*\]/);
        const arr = m ? JSON.parse(m[0]) : [];
        const items = arr.slice(0, n).map((it, idx) => {
          const qt = it.question_type || (it.short_answer ? 'Trả lời ngắn' : 'Trắc nghiệm 1 phương án đúng');
          const c0 = contexts[0] || { book: 'SGK Hóa học', trang: 'Trang 1', pdf_url: '' };
          return {
            id: 900000 + Date.now() % 90000 + idx,
            grade, topic: topic || c0.title || 'Tổng hợp',
            question_type: qt, difficulty,
            question: it.question || '',
            choices: Array.isArray(it.choices) ? it.choices.map(s => { const mm = String(s).match(/^([A-D])[.)]\s*(.+)/i); return mm ? { letter: mm[1].toUpperCase(), text: mm[2] } : { letter: '', text: String(s) }; }) : [],
            choices_raw: Array.isArray(it.choices) ? it.choices.join('\n') : '',
            correct_letter: (it.correct_letter || 'A').toUpperCase(),
            correct_text: it.short_answer || it.correct_answer || it.correct_letter || '',
            short_answer: it.short_answer || '',
            drag_chips: it.short_answer ? shuffleArr([it.short_answer, ...(it.distractors || []).slice(0, 3)]) : [],
            explanation: it.explanation || '',
            source_book: it.source_book || c0.book,
            source_page: it.source_page || c0.trang || 'Trang 1',
            pdf_url: c0.pdf_url || '',
            image_url: '',
          };
        });
        return jsonResp({ items });
      } catch (err) {
        return jsonResp({ detail: err.message }, 500);
      }
    }

    return jsonResp({ detail: 'Endpoint không hỗ trợ trên bản tĩnh GitHub Pages.' }, 404);
  };
})();
</script>
"""


def main() -> None:
    # Xuất thẳng ra docs/ ở gốc repository để GitHub Pages (main /docs) phục vụ trực tiếp
    docs_dir = PROJECT_ROOT / "docs"
    data_out = docs_dir / "data"
    pdfs_out = docs_dir / "pdfs"
    imgs_out = docs_dir / "images"
    data_out.mkdir(parents=True, exist_ok=True)
    pdfs_out.mkdir(parents=True, exist_ok=True)
    imgs_out.mkdir(parents=True, exist_ok=True)

    # 0. .nojekyll
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 1. Copy 9 file PDF gốc vào docs/pdfs/
    copied_pdfs = 0
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        dest = pdfs_out / pdf.name
        if not dest.exists() or dest.stat().st_size != pdf.stat().st_size:
            shutil.copy2(pdf, dest)
        copied_pdfs += 1
    print(f"[1/5] Đã đồng bộ {copied_pdfs} file PDF vào {pdfs_out}")

    # 2. Copy 816 ảnh PNG cục bộ vào docs/images/
    copied_imgs = 0
    for img in sorted(IMAGES_DIR.glob("*.png")):
        dest = imgs_out / img.name
        if not dest.exists() or dest.stat().st_size != img.stat().st_size:
            shutil.copy2(img, dest)
        copied_imgs += 1
    print(f"[2/5] Đã đồng bộ {copied_imgs} ảnh PNG vào {imgs_out}")

    # 3. Xuất questions.json đầy đủ cả 3 dạng + meta.json + exams.json
    offsets = load_pdf_offsets()
    raw_questions = load_questions_db()
    static_questions: list[dict[str, Any]] = []
    for q in raw_questions:
        eq = enrich_question(q, raw_questions)
        book = str(eq.get("source_book") or "").strip()
        pdf_file = BOOK_TO_PDF.get(book)
        if not pdf_file:
            for k, v in BOOK_TO_PDF.items():
                if k.lower() in book.lower() or book.lower() in k.lower():
                    pdf_file = v
                    break
        if not pdf_file:
            pdf_file = GRADE_DEFAULT_PDF.get(int(eq["grade"]), "SGK_Hoa_hoc_10_Canh_dieu.pdf")
        p_num = max(1, parse_page_number(eq.get("source_page", "")) + int(offsets.get(pdf_file, 0)))
        eq["pdf_url"] = f"./pdfs/{urllib.parse.quote(pdf_file)}#page={p_num}"
        eq["pdf_page"] = p_num
        static_questions.append(eq)

    q_path = data_out / "questions.json"
    q_path.write_text(json.dumps(static_questions, ensure_ascii=False), encoding="utf-8")
    print(f"[3/5] Đã xuất {len(static_questions)} câu hỏi (đủ 3 dạng) vào {q_path}")

    # 4. Xuất chunks.json & meta.json & exams.json
    chunks_out: list[dict[str, Any]] = []
    lesson_sets: dict[int, set[str]] = {}
    if CHUNKS_PATH.exists():
        for line in CHUNKS_PATH.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            c = json.loads(line)
            g = int(c.get("lop") or c.get("grade") or 10)
            book = str(c.get("ten_sach") or c.get("book") or "")
            bai = str(c.get("bai") or c.get("title") or "")
            trang = str(c.get("trang") or "Trang 1")
            pdf_file = BOOK_TO_PDF.get(book.strip()) or GRADE_DEFAULT_PDF.get(g, "SGK_Hoa_hoc_10_Canh_dieu.pdf")
            p_num = max(1, parse_page_number(trang) + int(offsets.get(pdf_file, 0)))
            img_p = str(c.get("image_path") or "").strip()
            if img_p:
                img_p = f"./images/{Path(img_p).name}"
            if bai and c.get("dang_cau_hoi") == "Lý thuyết SGK":
                lesson_sets.setdefault(g, set()).add(bai)
            chunks_out.append({
                "id": c.get("id", ""),
                "grade": g,
                "chuong": c.get("chuong", ""),
                "bai": bai,
                "trang": trang,
                "dang_cau_hoi": c.get("dang_cau_hoi", ""),
                "book": book,
                "title": bai,
                "image_path": img_p,
                "text": c.get("text", ""),
                "pdf_url": f"./pdfs/{urllib.parse.quote(pdf_file)}#page={p_num}",
            })
    (data_out / "chunks.json").write_text(json.dumps(chunks_out, ensure_ascii=False), encoding="utf-8")

    grades = sorted({int(q["grade"]) for q in static_questions})
    topics_by_grade: dict[str, list[str]] = {}
    topic_counts_by_grade: dict[str, list[dict[str, Any]]] = {}
    for g in grades:
        counts: dict[str, int] = {}
        for q in static_questions:
            if int(q["grade"]) == g and q.get("topic"):
                counts[q["topic"]] = counts.get(q["topic"], 0) + 1
        topics_by_grade[str(g)] = sorted(counts.keys())
        topic_counts_by_grade[str(g)] = [{"topic": t, "count": counts[t]} for t in sorted(counts.keys())]

    meta = {
        "total_questions": len(static_questions),
        "grades": grades,
        "question_types": QUESTION_TYPES_ORDER,
        "question_type_counts": {
            qt: sum(1 for q in static_questions if (q.get("question_type") or QUESTION_TYPES_ORDER[0]) == qt)
            for qt in QUESTION_TYPES_ORDER
        },
        "topics_by_grade": topics_by_grade,
        "topic_counts_by_grade": topic_counts_by_grade,
        "lessons_by_grade": {str(g): sorted(lesson_sets.get(g, set())) for g in grades},
        "books": list(BOOK_TO_PDF.keys()),
        "pdfs_available": sorted([p.name for p in RAW_DIR.glob("*.pdf")]),
        "has_index": True,
        "chunk_count": len(chunks_out),
        "has_api_key": False,
    }
    (data_out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    exams_seed = json.loads(EXAMS_PATH.read_text(encoding="utf-8")) if EXAMS_PATH.exists() else {}
    (data_out / "exams.json").write_text(json.dumps(exams_seed, ensure_ascii=False), encoding="utf-8")
    print(f"[4/5] Đã xuất {len(chunks_out)} chunks, meta.json và {len(exams_seed)} mã đề mẫu vào {data_out}")

    # 5. Sinh docs/index.html từ bản web/app/static/index.html mới nhất kèm Static Pages Shim
    src_html = STATIC_INDEX_SRC.read_text(encoding="utf-8")
    if "</head>" not in src_html:
        raise RuntimeError("Không tìm thấy </head> trong web/app/static/index.html")
    out_html = src_html.replace("</head>", STATIC_SHIM_JS + "\n</head>", 1)
    # Gỡ chặn URL /api/image? phía render initial img trong JS nếu có
    (docs_dir / "index.html").write_text(out_html, encoding="utf-8")
    print(f"[5/5] Đã sinh {docs_dir / 'index.html'} ({len(out_html):,} bytes)")
    print(f"[HOÀN TẤT] Gói tĩnh GitHub Pages sẵn sàng tại: {docs_dir}")


if __name__ == "__main__":
    main()
