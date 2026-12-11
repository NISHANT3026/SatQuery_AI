from __future__ import annotations

import io
import hashlib
from email.parser import BytesParser
from email.policy import default
from functools import lru_cache
import json
import re
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent import SatQueryAgent
from src.data import load_rgb, project_path
from src.samples import sample_cases


AGENT = SatQueryAgent()
MAX_UPLOAD = 32 * 1024 * 1024
@lru_cache(maxsize=1)
def load_image_hashes():
    return json.loads((ROOT / "checkpoints" / "image_hashes.json").read_text(encoding="utf-8"))

ALLOWED = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".pdf"}

def allowed_path(path):
    full = project_path(path).resolve()
    if full.suffix.lower() not in ALLOWED or not full.is_file() or not any(full.is_relative_to((ROOT / root).resolve()) for root in ("dataset", "previews", "uploads")):
        raise ValueError("Invalid attachment path")
    return full



HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SatQuery Chat</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #162033;
      --muted: #687891;
      --line: #d9e5f2;
      --panel: #ffffff;
      --soft: #f4f9ff;
      --blue: #2f6fed;
      --green: #00a887;
      --aqua: #e5fbf6;
      --blue-soft: #eaf3ff;
      --shadow: 0 18px 45px rgba(33, 72, 116, 0.12);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, Segoe UI, Arial, sans-serif;
      color: var(--ink);
      background:
        linear-gradient(120deg, rgba(47,111,237,0.11), transparent 32%),
        linear-gradient(240deg, rgba(0,168,135,0.11), transparent 30%),
        #f7fbff;
    }
    .app {
      height: 100vh;
      display: grid;
      grid-template-columns: 290px minmax(0, 1fr);
    }
    .rail {
      border-right: 1px solid var(--line);
      background: rgba(255,255,255,0.86);
      backdrop-filter: blur(16px);
      display: grid;
      grid-template-rows: auto auto minmax(0, 1fr) auto;
      gap: 14px;
      padding: 16px;
      min-height: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .logo {
      width: 42px;
      height: 42px;
      border-radius: 14px;
      background:
        linear-gradient(135deg, var(--blue), var(--green));
      box-shadow: 0 12px 28px rgba(0, 168, 135, 0.24);
    }
    h1, h2, p { margin: 0; }
    h1 { font-size: 19px; }
    .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
    button {
      font: inherit;
      border: 0;
      cursor: pointer;
    }
    .new-chat {
      width: 100%;
      border-radius: 14px;
      padding: 12px 14px;
      color: #ffffff;
      font-weight: 850;
      background: linear-gradient(135deg, var(--blue), var(--green));
      box-shadow: 0 14px 30px rgba(47,111,237,0.22);
    }
    .side-title {
      color: #52637c;
      font-size: 12px;
      font-weight: 850;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }
    .history {
      min-height: 0;
      overflow: auto;
      display: grid;
      align-content: start;
      gap: 8px;
    }
    .history-item {
      border: 1px solid var(--line);
      background: #ffffff;
      border-radius: 13px;
      padding: 10px;
      box-shadow: 0 8px 20px rgba(33,72,116,0.07);
      text-align: left;
      position: relative;
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
    }
    .history-title {
      font-size: 13px;
      font-weight: 800;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .history-sub {
      color: var(--muted);
      font-size: 11px;
      margin-top: 3px;
    }
    .history-delete {
      width: 28px;
      height: 28px;
      border-radius: 50%;
      color: #8a3d4f;
      background: #fff0f3;
      box-shadow: none;
      font-weight: 900;
      padding: 0;
      text-align: center;
      line-height: 28px;
    }
    .clear-history {
      margin-top: 8px;
      width: 100%;
      border: 1px solid #ffd1dc;
      background: #fff6f8;
      color: #9c2947;
      border-radius: 12px;
      padding: 9px 10px;
      box-shadow: none;
      font-weight: 850;
      text-align: center;
    }
    .examples-toggle {
      width: 100%;
      border: 1px solid var(--line);
      background: var(--soft);
      color: #17446a;
      border-radius: 13px;
      padding: 10px;
      font-weight: 800;
    }
    .examples {
      display: none;
      gap: 8px;
      margin-top: 8px;
      max-height: 260px;
      overflow: auto;
    }
    .examples.open { display: grid; }
    .dataset-gallery {
      display: none;
      gap: 10px;
      margin-top: 8px;
      max-height: 340px;
      overflow: auto;
    }
    .dataset-gallery.open { display: grid; }
    .patch-card {
      border: 1px solid var(--line);
      background: #ffffff;
      border-radius: 14px;
      padding: 9px;
      display: grid;
      gap: 8px;
    }
    .patch-title {
      color: #17446a;
      font-size: 12px;
      font-weight: 850;
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
    }
    .thumb-pair {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .thumb-button {
      padding: 0;
      border: 1px solid #d9e5f2;
      border-radius: 12px;
      overflow: hidden;
      background: #f7fbff;
      box-shadow: none;
    }
    .thumb-button img {
      width: 100%;
      aspect-ratio: 1;
      object-fit: cover;
      display: block;
    }
    .thumb-button span {
      display: block;
      padding: 5px;
      color: #52637c;
      font-size: 11px;
      font-weight: 850;
      text-align: center;
    }
    .sample-card {
      text-align: left;
      border: 1px solid var(--line);
      background: #ffffff;
      border-radius: 13px;
      padding: 10px;
    }
    .sample-title {
      font-weight: 850;
      color: #184668;
      font-size: 13px;
    }
    .sample-query {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
      margin-top: 4px;
    }
    .chat-shell {
      height: 100vh;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      min-width: 0;
    }
    .topbar {
      height: 70px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 0 24px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.78);
      backdrop-filter: blur(16px);
    }
    .top-title { font-size: 18px; font-weight: 900; }
    .status {
      border: 1px solid #bcebdc;
      background: var(--aqua);
      color: #007a65;
      padding: 7px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 850;
    }
    .thread {
      overflow: auto;
      padding: 28px 22px;
    }
    .thread-inner {
      max-width: 860px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .welcome {
      text-align: center;
      margin: 8px auto 10px;
      max-width: 620px;
    }
    .welcome h2 {
      font-size: 26px;
      letter-spacing: 0;
      margin-bottom: 6px;
    }
    .welcome p {
      color: var(--muted);
      line-height: 1.5;
    }
    .orbit-stage {
      position: relative;
      width: min(360px, 82vw);
      aspect-ratio: 1;
      margin: 0 auto 18px;
      perspective: 900px;
      transform-style: preserve-3d;
    }
    .orbit-glow {
      position: absolute;
      inset: 14%;
      border-radius: 50%;
      background:
        radial-gradient(circle at 34% 24%, rgba(255,255,255,0.92), rgba(255,255,255,0.18) 12%, transparent 22%),
        radial-gradient(circle at 48% 52%, #1e8cff 0 44%, #0863c7 68%, #073b88 100%);
      box-shadow:
        0 0 34px rgba(47,111,237,0.34),
        inset -24px -22px 48px rgba(8,36,74,0.26),
        inset 18px 18px 36px rgba(255,255,255,0.28);
      animation: globePulse 4s ease-in-out infinite;
      overflow: hidden;
    }
    .orbit-glow::before {
      content: "";
      position: absolute;
      inset: 0;
      border-radius: 50%;
      background:
        radial-gradient(ellipse at 30% 30%, #40b86e 0 9%, transparent 10%),
        radial-gradient(ellipse at 44% 42%, #77c75a 0 13%, transparent 14%),
        radial-gradient(ellipse at 67% 31%, #50b96a 0 11%, transparent 12%),
        radial-gradient(ellipse at 66% 62%, #3ca45f 0 15%, transparent 16%),
        radial-gradient(ellipse at 32% 70%, #9bcf52 0 10%, transparent 11%),
        radial-gradient(ellipse at 78% 76%, #8cc653 0 7%, transparent 8%);
      filter: drop-shadow(0 2px 2px rgba(2, 44, 44, 0.18));
      animation: earthDrift 9s linear infinite;
    }
    .orbit-glow::after {
      content: "";
      position: absolute;
      inset: 0;
      border-radius: 50%;
      background:
        linear-gradient(110deg, transparent 0 38%, rgba(255,255,255,0.34) 42% 45%, transparent 49%),
        linear-gradient(26deg, transparent 0 54%, rgba(255,255,255,0.20) 57% 59%, transparent 62%),
        radial-gradient(circle at 63% 24%, rgba(255,255,255,0.42) 0 6%, transparent 8%),
        radial-gradient(circle at 28% 58%, rgba(255,255,255,0.30) 0 7%, transparent 9%);
      mix-blend-mode: screen;
      animation: cloudSweep 6.5s ease-in-out infinite;
    }
    .orbit-ring {
      position: absolute;
      inset: 10%;
      border: 2px solid rgba(47,111,237,0.28);
      border-radius: 50%;
      transform: rotateX(68deg) rotateZ(-18deg);
      box-shadow: 0 0 22px rgba(47,111,237,0.16);
    }
    .orbit-ring.two {
      inset: 3%;
      border-color: rgba(0,168,135,0.25);
      transform: rotateX(72deg) rotateZ(28deg);
      animation: ringDrift 7s linear infinite;
    }
    .satellite {
      position: absolute;
      top: 21%;
      left: 57%;
      width: 76px;
      height: 42px;
      transform-style: preserve-3d;
      animation: satelliteFloat 5s ease-in-out infinite;
    }
    .sat-body {
      position: absolute;
      left: 28px;
      top: 9px;
      width: 25px;
      height: 24px;
      border-radius: 7px;
      background: linear-gradient(135deg, #ffffff, #cfe5ff);
      border: 1px solid rgba(47,111,237,0.32);
      box-shadow: 0 10px 22px rgba(36,87,155,0.22);
    }
    .panel {
      position: absolute;
      top: 12px;
      width: 29px;
      height: 17px;
      border-radius: 4px;
      background:
        linear-gradient(90deg, rgba(255,255,255,0.36) 1px, transparent 1px),
        linear-gradient(180deg, #2f6fed, #7dd3fc);
      background-size: 7px 100%, auto;
      border: 1px solid rgba(24,72,138,0.25);
    }
    .panel.left { left: 0; transform: skewY(8deg); }
    .panel.right { right: 0; transform: skewY(-8deg); }
    .scan-beam {
      position: absolute;
      left: 50%;
      top: 50%;
      width: 54%;
      height: 54%;
      transform-origin: 0 0;
      transform: rotate(28deg);
      background: conic-gradient(from 0deg, rgba(0,168,135,0.26), transparent 32deg);
      border-radius: 0 0 100% 0;
      filter: blur(1px);
      animation: beamSweep 3.8s ease-in-out infinite;
    }
    .signal-dot {
      position: absolute;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #ffb000;
      box-shadow: 0 0 18px rgba(255,176,0,0.72);
      animation: ping 2.4s ease-in-out infinite;
    }
    .signal-dot.a { left: 19%; top: 22%; }
    .signal-dot.b { right: 18%; bottom: 25%; animation-delay: .8s; background: #00a887; }
    .signal-dot.c { left: 26%; bottom: 18%; animation-delay: 1.4s; background: #2f6fed; }
    @keyframes globePulse {
      0%, 100% { transform: translateZ(0) scale(1); }
      50% { transform: translateZ(24px) scale(1.035); }
    }
    @keyframes earthDrift {
      0% { transform: translateX(-6%) rotate(-5deg); }
      50% { transform: translateX(5%) rotate(3deg); }
      100% { transform: translateX(-6%) rotate(-5deg); }
    }
    @keyframes cloudSweep {
      0%, 100% { transform: translateX(-5%) rotate(-12deg); opacity: .74; }
      50% { transform: translateX(6%) rotate(-8deg); opacity: .92; }
    }
    @keyframes ringDrift {
      from { transform: rotateX(72deg) rotateZ(28deg); }
      to { transform: rotateX(72deg) rotateZ(388deg); }
    }
    @keyframes satelliteFloat {
      0%, 100% { transform: translate3d(0,0,36px) rotate(-8deg); }
      50% { transform: translate3d(-24px,18px,70px) rotate(7deg); }
    }
    @keyframes beamSweep {
      0%, 100% { opacity: .25; transform: rotate(16deg) scale(.88); }
      50% { opacity: .72; transform: rotate(58deg) scale(1.05); }
    }
    @keyframes ping {
      0%, 100% { transform: scale(.75); opacity: .45; }
      50% { transform: scale(1.45); opacity: 1; }
    }
    .earth3d-card {
      position: relative;
      width: min(330px, 74vw);
      aspect-ratio: 1.18;
      margin: 0 auto 14px;
      border-radius: 30px;
      overflow: hidden;
      background:
        radial-gradient(circle at 50% 45%, rgba(255,255,255,0.94), rgba(226,244,255,0.78) 38%, rgba(228,249,244,0.5) 66%, transparent 72%);
      box-shadow:
        0 24px 70px rgba(47,111,237,0.18),
        inset 0 0 42px rgba(255,255,255,0.76);
    }
    .earth3d-canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      display: block;
    }
    .time-badge {
      position: absolute;
      left: 50%;
      bottom: 14px;
      transform: translateX(-50%);
      z-index: 2;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 8px 12px;
      border-radius: 999px;
      color: #11415e;
      background: rgba(255,255,255,0.72);
      border: 1px solid rgba(196,221,240,0.9);
      box-shadow: 0 10px 28px rgba(33,72,116,0.12);
      font-size: 12px;
      font-weight: 850;
      backdrop-filter: blur(12px);
    }
    .time-badge::before {
      content: "";
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #ffb000;
      box-shadow: 0 0 14px rgba(255,176,0,0.8);
    }
    .bubble-row {
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    .bubble-row.user { justify-content: flex-end; }
    .avatar {
      width: 32px;
      height: 32px;
      border-radius: 50%;
      background: linear-gradient(135deg, var(--blue), var(--green));
      flex: 0 0 auto;
    }
    .bubble {
      max-width: min(680px, 82%);
      padding: 13px 15px;
      line-height: 1.55;
      border-radius: 18px;
      box-shadow: var(--shadow);
    }
    .bubble p { margin: 0 0 10px; }
    .bubble p:last-child { margin-bottom: 0; }
    .answer-title {
      font-weight: 900;
      color: #123c5a;
      margin-bottom: 8px;
    }
    .answer-list {
      margin: 8px 0 0;
      padding-left: 18px;
    }
    .answer-list li { margin: 5px 0; }
    .assistant .bubble {
      background: #ffffff;
      border: 1px solid var(--line);
      border-bottom-left-radius: 6px;
    }
    .user .bubble {
      color: #ffffff;
      background: linear-gradient(135deg, #2f6fed, #00a887);
      border-bottom-right-radius: 6px;
    }
    .images {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }
    .images img {
      width: 150px;
      height: 150px;
      object-fit: cover;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.65);
      background: #edf4fb;
    }
    .composer-wrap {
      padding: 10px 22px 86px;
      background: linear-gradient(180deg, transparent, rgba(255,255,255,0.84) 24%, rgba(255,255,255,0.95));
    }
    .composer {
      max-width: 860px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      padding: 12px;
      display: grid;
      gap: 8px;
    }
    textarea, input {
      width: 100%;
      border: 0;
      outline: 0;
      background: transparent;
      color: var(--ink);
      font: inherit;
    }
    textarea {
      min-height: 46px;
      max-height: 120px;
      resize: vertical;
      padding: 8px 10px;
    }
    .attach-line {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
      border-top: 1px solid #edf2f7;
      padding-top: 8px;
    }
    .upload-btn {
      background: var(--soft);
      border-radius: 999px;
      padding: 12px 18px;
      min-height: 46px;
      font-size: 14px;
      color: #17446a;
      font-weight: 850;
      border: 1px solid #d9e5f2;
      text-align: center;
      box-shadow: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }
    .file-input { display: none; }
    .attachment-tray {
      min-height: 46px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      padding: 4px;
      color: var(--muted);
      font-size: 13px;
      background: #f7fbff;
      border: 1px dashed #c7d9ea;
      border-radius: 999px;
      padding: 6px 12px;
    }
    .attachment-chip {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      max-width: 230px;
      padding: 7px 9px;
      border-radius: 999px;
      background: var(--blue-soft);
      color: #17446a;
      border: 1px solid #cfe0ef;
      font-weight: 750;
    }
    .attachment-chip span {
      overflow: hidden;
      white-space: nowrap;
      text-overflow: ellipsis;
    }
    .attachment-chip button {
      padding: 0;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      text-align: center;
      background: rgba(255,255,255,0.8);
      color: #52637c;
      box-shadow: none;
      line-height: 18px;
    }
    .send {
      min-width: 92px;
      border-radius: 999px;
      min-height: 46px;
      padding: 12px 20px;
      color: #ffffff;
      font-weight: 900;
      background: linear-gradient(135deg, var(--blue), var(--green));
      text-align: center;
      box-shadow: 0 12px 26px rgba(47,111,237,0.22);
    }
    @media (max-width: 850px) {
      .app { grid-template-columns: 1fr; }
      .rail { display: none; }
      .bubble { max-width: 90%; }
      .welcome h2 { font-size: 24px; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="rail">
      <div class="brand">
        <div class="logo"></div>
        <div>
          <h1>SatQuery AI</h1>
          <p class="sub">Satellite chatbot</p>
        </div>
      </div>
      <button id="newChat" class="new-chat" type="button">New chat</button>
      <section>
        <div class="side-title">History</div>
        <div id="history" class="history"></div>
        <button id="clearHistory" class="clear-history" type="button">Clear history</button>
      </section>
      <section>
        <button id="examplesToggle" class="examples-toggle" type="button">Examples</button>
        <div id="samples" class="examples"></div>
      </section>
      <section>
        <button id="galleryToggle" class="examples-toggle" type="button">Dataset images</button>
        <div id="gallery" class="dataset-gallery"></div>
      </section>
    </aside>
    <main class="chat-shell">
      <header class="topbar">
        <div>
          <div class="top-title">SatQuery Chat</div>
          <p class="sub">1 image or PDF; 2 images for change or matched optical/SAR.</p>
        </div>
        <div class="status">Ready</div>
      </header>
      <section id="thread" class="thread">
        <div id="chat" class="thread-inner">
          <div class="welcome">
            <div class="earth3d-card" aria-hidden="true">
              <canvas class="earth3d-canvas"></canvas>
              <div class="time-badge">Live day/night</div>
            </div>
            <h2>Ask about a satellite image</h2>
            <p>Upload an image below, choose an example, or paste an image from your clipboard. I will keep the response clean and conversational.</p>
          </div>
        </div>
      </section>
      <form id="form" class="composer-wrap">
        <div class="composer">
          <textarea id="query" placeholder="Message SatQuery..."></textarea>
          <div class="attach-line">
            <label class="upload-btn" for="fileInput">Browse</label>
            <input id="fileInput" class="file-input" type="file" multiple accept="image/*,.tif,.tiff,.pdf" />
            <div id="attachments" class="attachment-tray">Upload or paste images here</div>
            <button class="send" type="submit">Send</button>
          </div>
        </div>
      </form>
    </main>
  </div>
  <script>
    const chat = document.getElementById("chat");
    const thread = document.getElementById("thread");
    const query = document.getElementById("query");
    const fileInput = document.getElementById("fileInput");
    const attachments = document.getElementById("attachments");
    const samplesBox = document.getElementById("samples");
    const galleryBox = document.getElementById("gallery");
    const historyBox = document.getElementById("history");
    let messages = [];
    let uploadedFiles = [];
    let activeId = null;
    let busy = false;
    let imageContext = [];

    function imageHtml(paths) {
      if (!paths.length) return "";
      return `<div class="images">${paths.map(p => {
        const lower = p.toLowerCase();
        if (lower.endsWith(".pdf")) return `<div class="attachment-chip">PDF ${escapeHtml(p.split(/[\\/]/).pop())}</div>`;
        return `<img alt="Satellite attachment" src="/preview?path=${encodeURIComponent(p)}">`;
      }).join("")}</div>`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function formatAssistantAnswer(text) {
      const raw = String(text || "").trim();
      if (!raw) return "<p>I could not answer that yet.</p>";
      if (raw.includes("\n")) {
        let html = "";
        let listOpen = false;
        const closeList = () => {
          if (listOpen) {
            html += "</ul>";
            listOpen = false;
          }
        };
        for (const originalLine of raw.split(/\n+/)) {
          const line = originalLine.trim();
          if (!line) continue;
          if (line.endsWith(":")) {
            closeList();
            html += `<div class="answer-title">${escapeHtml(line.slice(0, -1))}</div>`;
          } else if (line.startsWith("- ")) {
            if (!listOpen) {
              html += `<ul class="answer-list">`;
              listOpen = true;
            }
            html += `<li>${escapeHtml(line.slice(2))}</li>`;
          } else {
            closeList();
            html += `<p>${escapeHtml(line)}</p>`;
          }
        }
        closeList();
        return html || "<p>I could not answer that yet.</p>";
      }
      const sentences = raw.match(/[^.!?]+[.!?]+|[^.!?]+$/g)?.map(s => s.trim()).filter(Boolean) || [raw];
      if (sentences.length < 3 || raw.length < 260) {
        return sentences.map(s => `<p>${escapeHtml(s)}</p>`).join("");
      }
      const intro = sentences[0];
      const bullets = sentences.slice(1).map(sentence => {
        let label = "Detail";
        const lower = sentence.toLowerCase();
        if (lower.includes("captured") || lower.includes("austria") || lower.includes("season") || lower.includes("climate")) label = "Context";
        else if (lower.includes("dominant") || lower.includes("features") || lower.includes("landscape")) label = "Main features";
        else if (lower.includes("arable") || lower.includes("forest") || lower.includes("urban") || lower.includes("cultivation")) label = "Land cover";
        else if (lower.includes("border") || lower.includes("adjacent")) label = "Spatial relation";
        return `<li><strong>${label}:</strong> ${escapeHtml(sentence)}</li>`;
      }).join("");
      return `<div class="answer-title">Summary</div><p>${escapeHtml(intro)}</p><div class="answer-title">Key points</div><ul class="answer-list">${bullets}</ul>`;
    }

    function splitLabels(labels) {
      return String(labels || "").split(";").map(label => label.trim()).filter(Boolean);
    }

    function compactSentence(text) {
      return String(text || "").replace(/\s+/g, " ").trim();
    }

    function buildCleanReply(data) {
      if (!data?.evidence) return String(data?.answer || "I could not answer that yet.");
      const answer = compactSentence(data?.answer || "I could not answer that yet.");
      const evidence = data?.evidence || {};
      const labels = splitLabels(evidence.labels);
      const rows = [];

      if (data?.tool === "caption" && evidence.patch_id) {
        rows.push("Image summary:");
        rows.push(...(answer.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [answer]).map(t => `- ${t.trim()}`));
        const context = [];
        if (evidence.country) context.push(`Country: ${evidence.country}`);
        if (evidence.season) context.push(`Season: ${evidence.season}`);
        if (evidence.lat && evidence.lon) context.push(`Approx location: ${Number(evidence.lat).toFixed(3)}, ${Number(evidence.lon).toFixed(3)}`);
        if (context.length) {
          rows.push("");
          rows.push("Scene context:");
          context.forEach(item => rows.push(`- ${item}`));
        }
        if (labels.length) {
          rows.push("");
          rows.push("Land cover:");
          labels.slice(0, 8).forEach(label => rows.push(`- ${label}`));
        }
        return rows.join("\n");
      }

      if (data?.tool === "fusion" && labels.length) {
        rows.push(answer);
        rows.push("Recorded land cover:");
        labels.forEach(label => rows.push(`- ${label}`));
        if (evidence.country || evidence.season) {
          rows.push("");
          rows.push("Scene context:");
          if (evidence.country) rows.push(`- Country: ${evidence.country}`);
          if (evidence.season) rows.push(`- Season: ${evidence.season}`);
        }
        return rows.join("\n");
      }

      if (data?.tool === "grounding") {
        rows.push("Grounding result:");
        rows.push(`- ${answer}`);
        rows.push("");
        rows.push("Note:");
        if (data.box && data.provenance === "dataset annotation") rows.push("- The box values are dataset coordinates for the target region in this image.");
        return rows.join("\n");
      }

      if (data?.tool === "change") {
        rows.push("Change result:");
        rows.push(`- ${answer}`);
        return rows.join("\n");
      }

      if (data?.tool === "vqa") {
        rows.push("Answer:");
        rows.push(`- ${answer}`);
        if (evidence.country || evidence.season || labels.length) {
          rows.push("");
          rows.push("Related image context:");
          if (evidence.country) rows.push(`- Country: ${evidence.country}`);
          if (evidence.season) rows.push(`- Season: ${evidence.season}`);
          labels.slice(0, 5).forEach(label => rows.push(`- ${label}`));
        }
        return rows.join("\n");
      }

      return answer;
    }

    function formatUserMessage(text) {
      return `<p>${escapeHtml(text).replaceAll("\n", "<br>")}</p>`;
    }

    function renderAttachments() {
      attachments.innerHTML = "";
      if (!uploadedFiles.length) {
        attachments.textContent = imageContext.length ? "Using previous attachment(s); browse to replace" : "Upload or paste images here";
        return;
      }
      uploadedFiles.forEach((file, index) => {
        const chip = document.createElement("div");
        chip.className = "attachment-chip";
        chip.innerHTML = `<span>${escapeHtml(file.name || file.path)}</span><button type="button" aria-label="Remove">x</button>`;
        chip.querySelector("button").addEventListener("click", () => {
          uploadedFiles.splice(index, 1);
          renderAttachments();
        });
        attachments.appendChild(chip);
      });
    }

    async function uploadFiles(files) {
      const chosen = Array.from(files || []);
      if (!chosen.length || busy) return;
      if (uploadedFiles.length + chosen.length > 2) { alert("Attach at most two files."); return; }
      busy = true;
      attachments.textContent = "Uploading...";
      const form = new FormData();
      for (const file of chosen) form.append("files", file);
      try {
        const res = await fetch("/api/upload", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Upload failed");
        if (data.files) uploadedFiles.push(...data.files);
      } catch (err) { alert(err.message); } finally { busy = false; renderAttachments(); }
    }

    function addExistingAttachment(path) {
      if (busy) return;
      if (uploadedFiles.length >= 2) uploadedFiles = [];
      if (!uploadedFiles.some(f => f.path === path)) uploadedFiles.push({ path, name: path.split(/[\\/]/).pop() });
      renderAttachments();
    }

    function clearWelcome() {
      const welcome = chat.querySelector(".welcome");
      if (welcome) welcome.remove();
    }

    function addMessage(role, text, paths = [], box = null) {
      clearWelcome();
      const row = document.createElement("div");
      row.className = "bubble-row " + (role === "You" ? "user" : "assistant");
      const avatar = role === "You" ? "" : `<div class="avatar"></div>`;
      const body = role === "You" ? formatUserMessage(text) : formatAssistantAnswer(text);
      row.innerHTML = `${avatar}<div class="bubble">${body}${imageHtml(paths)}</div>`;
      if (box && box.length === 4 && box.every(Number.isFinite)) {
        const img = row.querySelector(".images img");
        if (img) { const wrap = document.createElement("div"); wrap.style.cssText = "position:relative;display:inline-block;line-height:0"; img.replaceWith(wrap); wrap.appendChild(img); const rect = document.createElement("div"); rect.style.cssText = `position:absolute;pointer-events:none;border:3px solid #ff374b;left:${box[0]*100}%;top:${box[1]*100}%;width:${(box[2]-box[0])*100}%;height:${(box[3]-box[1])*100}%`; wrap.appendChild(rect); }
      }
      chat.appendChild(row);
      thread.scrollTop = thread.scrollHeight;
    }

    function saveHistory() {
      if (!messages.length) return;
      let all = JSON.parse(localStorage.getItem("satquery-history") || "[]");
      const title = messages.find(m => m.role === "You")?.text?.slice(0, 48) || "Satellite chat";
      if (!activeId) activeId = crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
      all = all.filter(item => item.id !== activeId);
      all.unshift({ id: activeId, title, messages, updated: new Date().toLocaleString() });
      localStorage.setItem("satquery-history", JSON.stringify(all.slice(0, 12)));
      renderHistory();
    }

    function renderHistory() {
      const all = JSON.parse(localStorage.getItem("satquery-history") || "[]");
      historyBox.innerHTML = "";
      if (!all.length) {
        historyBox.innerHTML = `<p class="sub">No saved chats yet.</p>`;
        return;
      }
      for (const item of all) {
        const div = document.createElement("div");
        div.className = "history-item";
        div.innerHTML = `<button type="button" class="history-open"><div class="history-title">${escapeHtml(item.title)}</div><div class="history-sub">${escapeHtml(item.updated)}</div></button><button type="button" class="history-delete" title="Delete">x</button>`;
        div.querySelector(".history-open").style.cssText = "all: unset; cursor: pointer; min-width: 0;";
        div.querySelector(".history-open").addEventListener("click", () => {
          if (busy) return;
          chat.innerHTML = "";
          activeId = item.id;
          messages = item.messages || [];
          imageContext = [...messages].reverse().find(m => m.role === "You" && m.paths?.length)?.paths || [];
          uploadedFiles = []; renderAttachments();
          for (const msg of messages) addMessage(msg.role, msg.text, msg.paths || [], msg.box);
        });
        div.querySelector(".history-delete").addEventListener("click", () => {
          if (busy) return;
          if (item.id === activeId) { messages = []; activeId = null; resetChat(); }
          const remaining = all.filter(entry => entry.id !== item.id);
          localStorage.setItem("satquery-history", JSON.stringify(remaining));
          renderHistory();
        });
        historyBox.appendChild(div);
      }
    }

    function resetChat() {
      if (busy) return;
      messages = []; activeId = null; imageContext = []; uploadedFiles = []; renderAttachments();
      chat.innerHTML = `<div class="welcome">
        <div class="earth3d-card" aria-hidden="true">
          <canvas class="earth3d-canvas"></canvas>
          <div class="time-badge">Live day/night</div>
        </div>
        <h2>New satellite chat</h2><p>Upload an image, paste one from your clipboard, or choose a dataset example.</p></div>`;
      setTimeout(() => window.initEarthScenes && window.initEarthScenes(), 0);
    }

    async function ask(q, paths) {
      busy = true;
      addMessage("You", q, paths);
      messages.push({role: "You", text: q, paths});
      addMessage("Assistant", "Thinking...");
      const pending = chat.lastElementChild;
      try {
      const res = await fetch("/api/answer", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({query: q, image_paths: paths})
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      const reply = buildCleanReply(data) + (data.provenance ? "\n\nSource: " + data.provenance : "");
      pending.remove();
      const boxPaths = data.box && data.box_path ? [data.box_path] : [];
      addMessage("Assistant", reply, boxPaths, data.box);
      messages.push({role: "Assistant", text: reply, paths: boxPaths, box: data.box});
      saveHistory();
      } catch (err) { pending.remove(); addMessage("Assistant", "Request failed: " + err.message); } finally { busy = false; }
    }

    document.getElementById("form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const q = query.value.trim();
      if (!q || busy) return;
      const paths = uploadedFiles.length ? uploadedFiles.map(file => file.path) : imageContext;
      imageContext = paths;
      query.value = "";
      uploadedFiles = [];
      renderAttachments();
      await ask(q, paths);
    });

    query.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        document.getElementById("form").requestSubmit();
      }
    });

    document.getElementById("examplesToggle").addEventListener("click", () => {
      samplesBox.classList.toggle("open");
    });
    document.getElementById("galleryToggle").addEventListener("click", () => {
      galleryBox.classList.toggle("open");
    });

    fileInput.addEventListener("change", async () => {
      await uploadFiles(fileInput.files);
      fileInput.value = "";
    });

    document.addEventListener("paste", async (event) => {
      const files = Array.from(event.clipboardData?.files || []);
      if (files.length) {
        event.preventDefault();
        await uploadFiles(files);
      }
    });

    fetch("/api/samples").then(r => r.json()).then(samples => {
      for (const sample of samples) {
        const btn = document.createElement("button");
        btn.className = "sample-card";
        btn.innerHTML = `<div class="sample-title">${escapeHtml(sample.title)}</div><div class="sample-query">${escapeHtml(sample.query.slice(0, 86))}${sample.query.length > 86 ? "..." : ""}</div>`;
        btn.addEventListener("click", () => {
          query.value = sample.query;
          uploadedFiles = sample.image_paths.map(path => ({ path, name: path.split(/[\\/]/).pop() }));
          renderAttachments();
          samplesBox.classList.remove("open");
          query.focus();
        });
        samplesBox.appendChild(btn);
      }
    });
    fetch("/api/gallery").then(r => r.json()).then(items => {
      for (const item of items) {
        const card = document.createElement("div");
        card.className = "patch-card";
        card.innerHTML = `
          <div class="patch-title">${item.patch_id}</div>
          <div class="thumb-pair">
            <button class="thumb-button" type="button" data-path="${item.s2_path}">
              <img alt="S2 preview" src="/preview?path=${encodeURIComponent(item.s2_path)}"><span>S2 optical</span>
            </button>
            <button class="thumb-button" type="button" data-path="${item.s1_path}">
              <img alt="S1 preview" src="/preview?path=${encodeURIComponent(item.s1_path)}"><span>S1 SAR</span>
            </button>
          </div>`;
        card.querySelectorAll(".thumb-button").forEach(btn => {
          btn.addEventListener("click", () => {
            addExistingAttachment(btn.dataset.path);
            query.value = btn.dataset.path.includes("/s1/") || btn.dataset.path.includes("\\s1\\")
              ? "Use SAR data to tell me about this scene."
              : "Describe this satellite image.";
            query.focus();
          });
        });
        galleryBox.appendChild(card);
      }
    });
    document.getElementById("newChat").addEventListener("click", resetChat);
    document.getElementById("clearHistory").addEventListener("click", () => {
      if (busy || !confirm("Clear all saved conversations? Uploaded files are retained on disk.")) return;
      localStorage.removeItem("satquery-history");
      resetChat(); renderHistory();
    });
    renderAttachments();
    renderHistory();
  </script>
  <script type="module">
    import * as THREE from "/static/three.module.js";

    const scenes = new WeakMap();

    function makeEarthTexture() {
      const canvas = document.createElement("canvas");
      canvas.width = 1024;
      canvas.height = 512;
      const ctx = canvas.getContext("2d");
      const ocean = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
      ocean.addColorStop(0, "#1f9fff");
      ocean.addColorStop(0.38, "#0872d8");
      ocean.addColorStop(1, "#043a92");
      ctx.fillStyle = ocean;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      function land(points, color = "#32a852") {
        ctx.beginPath();
        ctx.moveTo(points[0][0], points[0][1]);
        for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = "rgba(8, 80, 65, 0.26)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Rough but recognizable equirectangular continent silhouettes.
      land([[112,132],[150,86],[222,79],[286,117],[300,170],[270,202],[228,193],[198,230],[158,214],[132,178]], "#35ad55"); // North America
      land([[278,230],[316,255],[328,313],[356,350],[342,420],[300,470],[280,396],[252,340],[260,278]], "#46b64c"); // South America
      land([[454,118],[492,94],[548,105],[574,132],[548,160],[494,156],[458,145]], "#56bd55"); // Europe
      land([[498,168],[560,162],[602,202],[612,268],[584,338],[530,326],[500,272],[476,214]], "#43ad50"); // Africa
      land([[566,112],[660,80],[778,100],[860,156],[888,220],[832,262],[748,238],[690,274],[624,236],[606,166]], "#3fae55"); // Asia
      land([[792,330],[858,340],[890,374],[862,420],[802,404],[770,366]], "#86bd45"); // Australia
      land([[332,72],[386,48],[432,76],[402,112],[348,116]], "#8ccf71"); // Greenland
      land([[432,458],[526,450],[620,462],[678,488],[404,492]], "#d9eef4"); // Antarctica

      ctx.strokeStyle = "rgba(255,255,255,0.34)";
      ctx.lineWidth = 2;
      for (let x = 0; x <= canvas.width; x += 128) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, canvas.height);
        ctx.stroke();
      }
      for (let y = 64; y < canvas.height; y += 96) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
      }

      ctx.strokeStyle = "rgba(255,255,255,0.68)";
      ctx.lineWidth = 7;
      ctx.lineCap = "round";
      for (const [y, start, end] of [[110, 120, 440], [220, 520, 830], [340, 40, 320], [395, 660, 970]]) {
        ctx.beginPath();
        ctx.moveTo(start, y);
        ctx.bezierCurveTo(start + 90, y - 34, end - 120, y + 34, end, y);
        ctx.stroke();
      }
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      return texture;
    }

    function makeSatellite() {
      const group = new THREE.Group();
      const body = new THREE.Mesh(
        new THREE.BoxGeometry(0.24, 0.24, 0.24),
        new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.38, metalness: 0.08 })
      );
      const panelMat = new THREE.MeshStandardMaterial({ color: 0x4aa3ff, emissive: 0x0b4ca0, emissiveIntensity: 0.22, roughness: 0.28 });
      const left = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.16, 0.035), panelMat);
      const right = left.clone();
      left.position.x = -0.34;
      right.position.x = 0.34;
      group.add(body, left, right);
      group.scale.setScalar(0.72);
      return group;
    }

    function sunVectorForCurrentTime() {
      const now = new Date();
      const hours = now.getHours() + now.getMinutes() / 60;
      const angle = ((hours - 6) / 24) * Math.PI * 2;
      return new THREE.Vector3(Math.cos(angle), 0.35, Math.sin(angle)).normalize();
    }

    function initScene(canvas) {
      if (scenes.has(canvas)) return;
      const card = canvas.closest(".earth3d-card");
      const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
      camera.position.set(0, 0.15, 5.4);

      const textureLoader = new THREE.TextureLoader();
      const fallbackEarth = makeEarthTexture();
      const earthMaterial = new THREE.MeshPhongMaterial({
        map: fallbackEarth,
        specular: new THREE.Color(0x223344),
        shininess: 18,
      });
      const earth = new THREE.Mesh(
        new THREE.SphereGeometry(1.18, 160, 160),
        earthMaterial
      );
      earth.rotation.y = -0.85;
      scene.add(earth);

      const textureBase = "/static/textures/";
      textureLoader.load(textureBase + "earth_day.jpg", (texture) => {
        texture.colorSpace = THREE.SRGBColorSpace;
        earthMaterial.map = texture;
        earthMaterial.needsUpdate = true;
      });
      textureLoader.load(textureBase + "earth_normal.jpg", (texture) => {
        earthMaterial.normalMap = texture;
        earthMaterial.normalScale = new THREE.Vector2(0.62, 0.62);
        earthMaterial.needsUpdate = true;
      });
      textureLoader.load(textureBase + "earth_specular.jpg", (texture) => {
        earthMaterial.specularMap = texture;
        earthMaterial.needsUpdate = true;
      });

      const clouds = new THREE.Mesh(
        new THREE.SphereGeometry(1.205, 128, 128),
        new THREE.MeshLambertMaterial({
          color: 0xffffff,
          transparent: true,
          opacity: 0.34,
          depthWrite: false,
        })
      );
      textureLoader.load(textureBase + "earth_clouds.png", (texture) => {
        texture.colorSpace = THREE.SRGBColorSpace;
        clouds.material.map = texture;
        clouds.material.needsUpdate = true;
      });
      scene.add(clouds);

      const atmosphere = new THREE.Mesh(
        new THREE.SphereGeometry(1.29, 96, 96),
        new THREE.MeshBasicMaterial({ color: 0x67d7ff, transparent: true, opacity: 0.16, side: THREE.BackSide })
      );
      scene.add(atmosphere);

      const orbit = new THREE.Mesh(
        new THREE.TorusGeometry(1.72, 0.008, 12, 160),
        new THREE.MeshBasicMaterial({ color: 0x45c7d3, transparent: true, opacity: 0.56 })
      );
      orbit.rotation.x = Math.PI / 2.75;
      orbit.rotation.z = -0.34;
      scene.add(orbit);

      const satPivot = new THREE.Group();
      const sat = makeSatellite();
      sat.position.set(1.78, 0, 0);
      satPivot.add(sat);
      satPivot.rotation.x = orbit.rotation.x;
      satPivot.rotation.z = orbit.rotation.z;
      scene.add(satPivot);

      const beam = new THREE.Mesh(
        new THREE.ConeGeometry(0.44, 1.35, 40, 1, true),
        new THREE.MeshBasicMaterial({ color: 0x00d6a5, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false })
      );
      beam.rotation.z = Math.PI / 2;
      beam.position.x = 1.36;
      sat.add(beam);

      const stars = new THREE.Group();
      const starMat = new THREE.MeshBasicMaterial({ color: 0xffc84d });
      for (let i = 0; i < 28; i++) {
        const star = new THREE.Mesh(new THREE.SphereGeometry(0.014 + Math.random() * 0.012, 8, 8), starMat);
        star.position.set((Math.random() - 0.5) * 5.2, (Math.random() - 0.5) * 3.1, -0.8 - Math.random() * 1.4);
        stars.add(star);
      }
      scene.add(stars);

      const ambient = new THREE.AmbientLight(0xffffff, 1.04);
      const sun = new THREE.DirectionalLight(0xffffff, 1.75);
      sun.position.copy(sunVectorForCurrentTime().multiplyScalar(5));
      scene.add(ambient, sun);

      function resize() {
        const rect = card.getBoundingClientRect();
        renderer.setSize(rect.width, rect.height, false);
        camera.aspect = rect.width / rect.height;
        camera.updateProjectionMatrix();
      }

      function updateBadge() {
        const badge = card.querySelector(".time-badge");
        const now = new Date();
        const hour = now.getHours();
        const phase = hour >= 6 && hour < 18 ? "Day side active" : "Night side active";
        badge.textContent = `${phase} ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ ${now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
      }

      let frame;
      function animate(t) {
        if (!canvas.isConnected) { clearInterval(badgeTimer); scene.traverse(obj => { obj.geometry?.dispose(); if (obj.material) { for (const k of ["map","normalMap","specularMap"]) obj.material[k]?.dispose(); obj.material.dispose(); } }); renderer.dispose(); renderer.forceContextLoss(); return; }
        resize();
        earth.rotation.y += 0.0045;
        clouds.rotation.y += 0.0062;
        atmosphere.rotation.y -= 0.0018;
        satPivot.rotation.y = t * 0.00072;
        sat.lookAt(earth.position);
        beam.material.opacity = 0.12 + Math.sin(t * 0.004) * 0.06;
        stars.rotation.z += 0.00035;
        if (Math.floor(t / 1000) % 10 === 0) sun.position.copy(sunVectorForCurrentTime().multiplyScalar(5));
        renderer.render(scene, camera);
        frame = requestAnimationFrame(animate);
      }

      updateBadge();
      const badgeTimer = setInterval(updateBadge, 30000);
      frame = requestAnimationFrame(animate);
      scenes.set(canvas, { renderer, frame });
    }

    window.initEarthScenes = function initEarthScenes() {
      document.querySelectorAll(".earth3d-canvas").forEach(canvas => { try { initScene(canvas); } catch { canvas.style.background = "url(/static/textures/earth_day.jpg) center / cover"; } });
    };
    window.initEarthScenes();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return

    def _json(self, data: object, status: int = 200) -> None:
        self._send(status, json.dumps(data, indent=2).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/samples":
            self._json(sample_cases())
            return
        if parsed.path == "/api/gallery":
            self._json(self._gallery())
            return
        if parsed.path == "/preview":
            params = parse_qs(parsed.query)
            path = params.get("path", [""])[0]
            self._preview(path)
            return
        if parsed.path.startswith("/static/"):
            self._static(parsed.path)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if self.headers.get("Origin") not in (None, "http://127.0.0.1:7860", "http://localhost:7860"):
            self._json({"error": "Invalid origin"}, 403)
            return
        if self.path == "/api/upload":
            self._upload()
            return
        if self.path != "/api/answer":
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length))
            query = payload.get("query")
            paths = payload.get("image_paths", [])
            if not isinstance(query, str) or not query.strip() or len(query) > 8000 or not isinstance(paths, list) or len(paths) > 2 or not all(isinstance(p, str) for p in paths):
                raise ValueError("Provide a question and at most two attachments")
            for path in paths:
                allowed_path(path)
            self._json(AGENT.answer(query, paths))
        except (ValueError, TypeError, AttributeError):
            self._json({"error": "Invalid question or attachment."}, 400)
        except Exception:
            self._json({"error": "Unable to process the request."}, 500)

    def _upload(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD:
                self._json({"error": "Upload must be under 32 MB total."}, 413)
                return
            ct = self.headers.get("Content-Type", "")
            if not ct.startswith("multipart/form-data"):
                raise ValueError("Expected multipart upload")
            msg = BytesParser(policy=default).parsebytes(("Content-Type: " + ct + "\r\nMIME-Version: 1.0\r\n\r\n").encode() + self.rfile.read(length))
            parts = list(msg.iter_parts())
            if not 1 <= len(parts) <= 2:
                raise ValueError("Attach one or two files")
            prepared = []
            for part in parts:
                name = Path(part.get_filename() or "").name
                suffix = Path(name).suffix.lower()
                data = part.get_payload(decode=True)
                if not name or suffix not in ALLOWED or not data:
                    raise ValueError("Unsupported file type")
                from PIL import Image
                if suffix == ".pdf":
                    if not data.startswith(b"%PDF-"):
                        raise ValueError("Invalid PDF")
                elif suffix in {".tif", ".tiff"}:
                    from rasterio.io import MemoryFile
                    with MemoryFile(data) as mem, mem.open() as ds:
                        if ds.driver != "GTiff" or ds.width * ds.height > 20000000 or ds.count > 32:
                            raise ValueError("Unsupported raster dimensions")
                else:
                    with Image.open(io.BytesIO(data)) as im:
                        if im.format not in {"PNG", "JPEG", "WEBP"} or im.width * im.height > 20000000:
                            raise ValueError("Unsupported image dimensions or format")
                        im.verify()
                prepared.append((name, suffix, data))
            upload_dir = ROOT / "uploads"
            upload_dir.mkdir(exist_ok=True)
            saved = []
            for name, suffix, data in prepared:
                mapped = self._known_dataset_path(name, data)
                if mapped:
                    path = mapped
                else:
                    dest = upload_dir / (uuid.uuid4().hex + suffix)
                    dest.write_bytes(data)
                    path = dest.relative_to(ROOT).as_posix()
                saved.append({"name": name, "path": path, "matched_dataset": bool(mapped)})
            self._json({"files": saved})
        except Exception:
            self._json({"error": "Invalid or unsupported attachment. Use PNG, JPEG, WEBP, TIFF or PDF."}, 400)

    def _known_dataset_path(self, filename, data):
        stem = Path(filename).stem
        digest = hashlib.sha256(data).digest()
        for folder in ("dataset/benv2_subset/s2", "dataset/benv2_subset/s1", "dataset/agriculture", "dataset/cdvqa/images", "previews/benv2_subset/s2", "previews/benv2_subset/s1"):
            for suffix in (".tif", ".png"):
                candidate = ROOT / folder / (stem + suffix)
                if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).digest() == digest:
                    if folder.startswith("previews/"):
                        original = ROOT / folder.replace("previews/", "dataset/") / (stem + ".tif")
                        if original.is_file():
                            return original.relative_to(ROOT).as_posix()
                    return candidate.relative_to(ROOT).as_posix()
        index = ROOT / "checkpoints" / "image_hashes.json"
        if index.is_file():
            match = load_image_hashes().get(digest.hex())
            if match and (ROOT / match).is_file(): return match
        return None

    def _preview(self, path):
        try:
            full = allowed_path(path)
            from PIL import Image
            if full.suffix.lower() in {".tif", ".tiff"}:
                import numpy as np
                img = Image.fromarray((np.nan_to_num(load_rgb(full)) * 255).astype("uint8"))
            else:
                with Image.open(full) as source:
                    img = source.convert("RGB")
            img.thumbnail((1000, 1000))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            self._send(200, buf.getvalue(), "image/png")
            return
        except Exception:
            self._send(404, b"", "application/octet-stream")

    def _gallery(self) -> list[dict]:
        import csv

        out = []
        patches_path = project_path("dataset/benv2_subset/patches.csv")
        with patches_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                patch_id = row["patch_id"]
                s2 = f"dataset/benv2_subset/s2/{patch_id}.tif"
                s1 = f"dataset/benv2_subset/s1/{patch_id}.tif"
                if project_path(s2).exists() and project_path(s1).exists():
                    out.append({"patch_id": patch_id, "s2_path": s2, "s1_path": s1})
                if len(out) >= 10:
                    break
        return out

    def _static(self, url_path: str) -> None:
        rel = url_path.lstrip("/").replace("/", "\\")
        full = project_path(rel)
        try:
            root = project_path("static").resolve()
            resolved = full.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                self._send(404, b"", "application/octet-stream")
                return
            suffix = resolved.suffix.lower()
            content_type = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".js": "text/javascript",
                ".css": "text/css",
            }.get(suffix, "application/octet-stream")
            self._send(200, resolved.read_bytes(), content_type)
        except Exception:
            self._send(404, b"", "application/octet-stream")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 7860), Handler)
    print("SatQuery AI running at http://127.0.0.1:7860")
    server.serve_forever()


if __name__ == "__main__":
    main()
