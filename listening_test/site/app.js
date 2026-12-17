// Listening test for Manipuri speech: one sentence per screen, answers kept on the device until they are sent.
"use strict";
(async function () {
  const $ = (id) => document.getElementById(id);
  const cfg = await (await fetch("config.json", { cache: "no-store" })).json();
  const params = new URLSearchParams(location.search);
  const KEY = "mni-listening-" + cfg.version;
  if (params.has("reset")) localStorage.removeItem(KEY);

  // ---- state, kept in localStorage so a listener can close the page and come back ----
  let st = null;
  try { st = JSON.parse(localStorage.getItem(KEY)); } catch (e) { st = null; }
  if (!st || !st.session) st = newState();
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { /* private mode */ } };

  function newState() {
    const session = randomId();
    const n = cfg.groups.length;
    let group = parseInt(params.get("g"), 10);
    if (!(group >= 0 && group < n)) group = Math.floor(Math.random() * n);
    const rnd = rng(hash(session));
    const order = shuffle(cfg.groups[group].slice(), rnd);
    const at = 4 + Math.floor(rnd() * Math.max(1, order.length - 7));
    order.splice(at, 0, { ...cfg.attention[group], att: true });
    return { v: cfg.version, session, group, phase: "welcome", i: 0, practice: cfg.practice[group], order,
             screening: {}, answers: { practice: [], trials: [], attention: null }, started: null };
  }
  function randomId() {
    const a = new Uint8Array(16);
    (window.crypto || window.msCrypto).getRandomValues(a);
    return Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  function hash(s) { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0; return h; }
  function rng(seed) { return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296); }
  function shuffle(a, rnd) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

  // ---- screens ----
  const screens = ["welcome", "about", "notfit", "how", "ready", "trial", "finish", "sending", "thanks", "failed"];
  function show(name) {
    for (const s of screens) $(s).hidden = s !== name;
    window.scrollTo(0, 0);
  }
  function go(phase) {
    st.phase = phase;
    st.i = phase === "practice" || phase === "test" ? 0 : st.i;
    save();
    render();
  }
  function render() {
    const p = st.phase;
    if (p === "practice" || p === "test") { show("trial"); showTrial(); }
    else if (p === "sending") show("finish");
    else show(p);
  }

  // welcome
  if (cfg.contact) {
    $("contact").href = cfg.contact;
    $("contact").textContent = cfg.contact.replace(/^https?:\/\/(www\.)?/, "").replace(/^mailto:/, "");
  } else {
    $("contactLine").hidden = true;
  }
  $("consent").addEventListener("change", () => { $("start").disabled = !$("consent").checked; });
  $("start").addEventListener("click", () => { st.consent = true; st.started = new Date().toISOString(); go("about"); });

  // about you
  for (const fs of document.querySelectorAll(".choice")) {
    const q = fs.dataset.q;
    for (const b of fs.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(st.screening[q] === b.dataset.v));
      b.addEventListener("click", () => {
        st.screening[q] = b.dataset.v;
        for (const o of fs.querySelectorAll("button")) o.setAttribute("aria-pressed", String(o === b));
        $("aboutNext").disabled = !["l1", "reads_mm", "device"].every((k) => st.screening[k]);
        save();
      });
    }
  }
  $("aboutNext").disabled = !["l1", "reads_mm", "device"].every((k) => st.screening[k]);
  $("aboutNext").addEventListener("click", () => go(st.screening.l1 === "no" ? "notfit" : "how"));
  $("practiceStart").addEventListener("click", () => go("practice"));
  $("nTest").textContent = String(st.order.length);
  $("testStart").addEventListener("click", () => go("test"));

  // ---- one sentence ----
  const audio = $("audio");
  const pre = new Audio();
  pre.preload = "auto";
  let cur = null;
  const url = (clip) => "audio/" + clip + ".mp3";
  function list() { return st.phase === "practice" ? st.practice : st.order; }

  function showTrial() {
    const items = list();
    const item = items[st.i];
    cur = { item, nat: null, pron: null, plays: 0, heard: false, t0: Date.now() };
    const practice = st.phase === "practice";
    $("stepLabel").textContent = (practice ? "Practice " : "Sentence ") + (st.i + 1) + " of " + items.length;
    $("barFill").style.width = (100 * st.i / items.length) + "%";
    $("sentence").textContent = cfg.texts[item.s] || "";
    setPlay("Play", "");
    $("hint").hidden = false;
    $("audioError").hidden = true;
    for (const fs of document.querySelectorAll(".scale")) {
      fs.disabled = true;
      for (const b of fs.querySelectorAll("button")) b.setAttribute("aria-pressed", "false");
    }
    $("next").disabled = true;
    $("next").textContent = st.i + 1 < items.length ? "Next" : (practice ? "Finish practice" : "Finish");
    audio.src = url(item.clip);
    audio.load();
    const nxt = items[st.i + 1] || (practice ? st.order[0] : null);
    if (nxt) pre.src = url(nxt.clip);
  }
  function setPlay(label, cls) {
    $("playLabel").textContent = label;
    $("play").className = "play " + cls;
  }
  $("play").addEventListener("click", () => {
    if (!cur) return;
    if (!audio.paused) { audio.pause(); setPlay(cur.heard ? "Play again" : "Play", cur.heard ? "again" : ""); return; }
    audio.currentTime = 0;
    $("audioError").hidden = true;
    const p = audio.play();
    if (p && p.catch) p.catch(() => { $("audioError").hidden = false; });
    cur.plays += 1;
    setPlay("Playing…", "playing");
  });
  audio.addEventListener("ended", () => {
    if (!cur) return;
    cur.heard = true;
    setPlay("Play again", "again");
    $("hint").hidden = true;
    for (const fs of document.querySelectorAll(".scale")) fs.disabled = false;
  });
  audio.addEventListener("error", () => {
    if (cur && cur.plays) { $("audioError").hidden = false; setPlay("Play", ""); }
  });
  for (const fs of document.querySelectorAll(".scale")) {
    for (const b of fs.querySelectorAll("button")) {
      b.addEventListener("click", () => {
        if (fs.disabled || !cur) return;
        cur[fs.dataset.q] = parseInt(b.dataset.v, 10);
        for (const o of fs.querySelectorAll("button")) o.setAttribute("aria-pressed", String(o === b));
        $("next").disabled = !(cur.nat && cur.pron);
      });
    }
  }
  $("next").addEventListener("click", () => {
    if (!cur || !cur.nat || !cur.pron) return;
    audio.pause();
    const a = { clip: cur.item.clip, nat: cur.nat, pron: cur.pron, plays: cur.plays, ms: Date.now() - cur.t0 };
    if (st.phase === "practice") st.answers.practice.push(a);
    else if (cur.item.att) st.answers.attention = a;
    else st.answers.trials.push(a);
    st.i += 1;
    if (st.i < list().length) { save(); showTrial(); window.scrollTo(0, 0); return; }
    go(st.phase === "practice" ? "ready" : "finish");
  });

  // ---- sending ----
  function payload() {
    return { version: cfg.version, session: st.session, group: st.group, consent: !!st.consent,
             screening: st.screening, mobile: matchMedia("(pointer: coarse)").matches,
             started: st.started, finished: st.finished, practice: st.answers.practice,
             trials: st.answers.trials, attention: st.answers.attention, comment: st.comment || "" };
  }
  async function send() {
    st.comment = $("comment").value.trim();
    st.finished = st.finished || new Date().toISOString();
    save();
    show("sending");
    const body = JSON.stringify(payload());
    let ok = false;
    if (cfg.collect_url) {
      try {
        const r = await fetch(cfg.collect_url, { method: "POST", headers: { "Content-Type": "text/plain;charset=utf-8" }, body });
        const d = await r.json();
        ok = !!(d && d.ok);
      } catch (e) {
        try {  // the browser may refuse to show the reply; send it blind (duplicates are removed when scoring)
          await fetch(cfg.collect_url, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain;charset=utf-8" }, body });
          ok = true;
        } catch (e2) { ok = false; }
      }
    }
    if (ok) { st.submitted = true; go("thanks"); } else { st.phase = "failed"; save(); show("failed"); }
  }
  $("send").addEventListener("click", send);
  $("retry").addEventListener("click", send);
  $("comment").addEventListener("input", () => { st.comment = $("comment").value; save(); });
  $("comment").value = st.comment || "";
  $("download").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(payload(), null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "manipuri-listening-" + st.session.slice(0, 8) + ".json";
    document.body.appendChild(a); a.click(); a.remove();
  });
  $("copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(JSON.stringify(payload())); toast("Copied. Paste it into a message to the researcher."); }
    catch (e) { toast("Copying is not allowed here. Please use Download."); }
  });

  // ---- sharing ----
  for (const b of document.querySelectorAll(".share")) {
    b.addEventListener("click", async () => {
      const link = location.origin + location.pathname;
      const text = "A 10-minute listening test for Manipuri speakers: rate how natural Manipuri sentences sound.";
      if (navigator.share) { try { await navigator.share({ title: document.title, text, url: link }); } catch (e) { /* closed */ } return; }
      try { await navigator.clipboard.writeText(text + " " + link); toast("Link copied"); } catch (e) { toast(link); }
    });
  }
  let toastTimer = 0;
  function toast(msg) {
    $("toast").textContent = msg;
    $("toast").hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
  }

  if (st.submitted) st.phase = "thanks";
  if (st.phase === "welcome") $("consent").checked = false;
  save();
  render();
})();
