"use strict";
(() => {
  const S = LoanStory;
  const byId = id => document.getElementById(id);
  const pane = byId("conversation"), story = byId("story"), box = byId("question");
  const composer = byId("composer"), send = byId("sendQuestion"), sheet = byId("sheet");
  const clean = value => DemoTrace.screenText(String(value ?? ""));
  const esc = value => clean(value).replace(/[&<>"']/g,ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[ch]);
  const icon = id => '<svg aria-hidden="true" class="icon"><use href="#'+id+'"/></svg>';
  const validId = id => /^demo-[a-f0-9]{32}$/.test(id);
  const clock = ms => new Date(ms).toLocaleTimeString("zh-CN",{hour12:false});
  const stamp = ms => new Date(ms).toLocaleString("zh-CN",{month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit",hour12:false});
  const badge = (text,tone="") => '<span class="badge '+tone+'">'+esc(text)+'</span>';
  const raw = (label,data) => '<details class="raw"><summary>'+esc(label)+icon("down")+'</summary><pre>'+
    esc(JSON.stringify(DemoTrace.safeData(data), null, 2))+'</pre></details>';
  const examples = [
    ["book","政策咨询","最近还学生贷款有些困难，怎么办？","I'm having trouble with my student loan payments."],
    ["paper","进度查询","申请交了好几周，怎么一直没消息？","I applied for student aid weeks ago and still haven't heard back."],
    ["payment","异常处理","上周还了款，为什么账户上还没显示？","I made a payment last week but it's still not showing up."]
  ];
  let run = null, active = 0, deciding = false, expiryTimer, pollTimer, retry = null;
  let prior = [];
  const newlySent = new Set();
  const live = r => ["queued","running"].includes(r?.status);
  const expired = r => r?.status === "waiting_confirmation" && !(r.confirmation?.expires_at_ms > Date.now());
  const announce = text => { byId("announce").textContent = text; };
  const setFoot = (id,markup="") => {
    const el = byId(id);
    el.hidden = !markup;
    el.innerHTML = markup;
  };
  const updateUrl = id => window.history.replaceState(null,"",location.pathname + (id ? "?loan=" + id : ""));
  function note(text="", action=null, label="重新读取") {
    const node = byId("notice");
    node.hidden = !text;
    retry = action;
    node.innerHTML = esc(text) + (action ? '<button class="link" data-action="retry">'+esc(label)+'</button>' : "");
  }
  function dialog(title,body) {
    byId("sheetTitle").textContent = title;
    byId("sheetBody").innerHTML = body;
    if (!sheet.open) sheet.showModal();
    byId("sheetBody").scrollTop = 0;
  }
  function guide() {
    dialog("使用说明", `
      <div class="guide-intro">同一段对话里可以补充、更正、换个问题，再接着问。点「新建对话」会从头开始，不沿用之前的编号和记录。</div>
      <ol class="guide-steps">
        <li><strong>用英文描述问题</strong><p>可以直接输入，或点示例填入第一句话。回车发送，Shift + 回车换行。按助手的追问继续回复，信息齐全时会直接处理。</p></li>
        <li><strong>政策咨询</strong><p>如果助手追问还款困难的原因，可回复 <span lang="en">I can't afford the monthly amount anymore.</span> 点击答复里的引用编号查看历史资料。</p></li>
        <li><strong>进度查询</strong><p>被问到申请号时，直接回复 <b>TPD-1001</b>。还可以更正为 <span lang="en">Sorry, I meant TPD-1004.</span> 看待补材料如何变化。</p></li>
        <li><strong>异常处理</strong><p>只提供模拟贷款尾号 <b>4242</b>。如果助手询问是否调查，可回复 <span lang="en">Yes, please.</span> 或 <span lang="en">No, thanks.</span> 同意拟稿后还需单独确认。要更正尾号，请先取消待提交的草稿。</p></li>
        <li><strong>跨业务追问</strong><p>查过申请和还款后，试试 <span lang="en">What documents do I still need for my application?</span> 右侧会说明用了哪一轮的结果。要看最新状态，可主动要求再查一次。</p></li>
        <li><strong>保留调查草稿</strong><p>点「先问别的」可以暂存草稿，继续问政策或申请。「返回草稿」后仍需确认才能提交。有效期不变，想换贷款账户时请先取消原草稿。</p></li>
        <li><strong>查看过程或继续对话</strong><p>查看每一轮的依据、耗时和实际调用。个人查询结果在 5 分钟内可用于解释，之后需重新核对，超过 15 分钟需再提供编号。刷新或打开「最近对话」可以继续，读取记录不会重复查询。</p></li>
      </ol>
      <div class="guide-intro">政策来自历史英文资料，可能已变化。所有个人数据均为模拟数据。请勿输入真实姓名、证件号或完整账户。问题与结果保存在本机。</div>`);
  }
  function idle() {
    byId("caseLabel").textContent = "";
    byId("duration").innerHTML = "";
    pane.innerHTML = `<div class="welcome">
      <h3>有什么可以帮你？</h3>
      <p>用英文描述你的情况。可以接着问、改正信息，也可以换个问题。</p>
      <div class="examples">${examples.map(([symbol,label,title],i) =>
        `<button type="button" class="example ex${i}" data-example="${i}">
          <span class="ex-icon">${icon(symbol)}</span><span class="ex-copy"><strong>${label}</strong><span>${title}</span></span>
          ${icon("arrow")}</button>`).join("")}</div>
      </div>`;
    story.innerHTML = `<div class="waiting">
      <div class="illustration" aria-hidden="true"><span class="back-page"></span><span class="front-page">
        ${icon("cap")}<i></i><i></i><i></i></span><span class="loupe">${icon("tick")}</span></div>
      <h3>发送后，在这里查看处理过程</h3>
      <p>为什么追问、查到了什么、每一步用了多久，<br>都能在这里看到。</p>
      <div class="explainer"><div>${icon("book")}<span>政策答复可以查阅引用原文</span></div>
        <div>${icon("lock")}<span>个人进度以有权查看的模拟记录为准</span></div>
        <div>${icon("tick")}<span>提交模拟工单前，必须由你确认</span></div>
      </div>
    </div>`;
  }
  function reset(text="") {
    ++active;
    clearTimeout(pollTimer);
    clearTimeout(expiryTimer);
    run = null;
    prior = [];
    pane.classList.remove("thread");
    story.classList.remove("multi");
    delete story.dataset.pending;
    if (sheet.open) sheet.close();
    updateUrl("");
    note();
    idle();
    showComposer();
    setFoot("chatFoot");
    setFoot("draftBar");
    setFoot("storyFoot");
    box.value = text;
    send.disabled = text.trim().length < 2;
    pane.scrollTop = story.scrollTop = 0;
    if (text) box.focus();
    else window.scrollTo(0,0);
  }
  function showComposer(r) {
    const waiting = r?.intent?.missing?.[0];
    const personal = ["application_id","account_last4"].includes(waiting);
    const prompts = {application_id:"直接回复模拟申请编号…",account_last4:"只需模拟贷款账户后四位…",
      payment_kind:"用英文说说具体是哪种困难…"};
    box.placeholder = !r ? "用英文说说你遇到了什么问题…" : prompts[waiting] || (r.offer_investigation
      ? "可回复是否调查，也可以继续提问…" : "用英文继续追问、改正信息或换个问题…");
    byId("entryHint").innerHTML = personal
      ? '请勿填写真实信息 <button class="link" type="button" data-action="guide">查看模拟编号</button>'
      : "仅用模拟信息，对话保存在本机";
    box.value = "";
    box.rows = r ? 1 : 2;
    composer.classList.toggle("continuation",!!r);
    composer.hidden = false;
    send.disabled = true;
  }
  function startFresh() {
    if (deciding) return;
    if (pendingDraft()?.status === "waiting_confirmation") {
      dialog("这份草稿还没有提交",`<p>新建对话不会提交或取消这份草稿。有效期内可以从「最近对话」返回处理。</p>
        <div class="buttons"><button class="outline" data-action="close">返回处理</button>
        <button class="primary" data-action="leave">保留草稿并新建</button></div>`);
    } else reset();
  }
  const userQuestion = q => '<div class="question" lang="en">'+esc(q)+'</div>';
  const assistant = '<div class="assistant"><span class="mini-logo">'+icon("cap")+'</span>学生贷款助手</div>';
  const conversation = () => run ? [...prior,run] : prior;
  const pendingDraft = () => conversation().findLast(t=>t.status==="write_unknown" ||
    (t.status==="waiting_confirmation" && !expired(t)) || S.facts(t).missingReceipt);
  function transcript() {
    const corrected = new Set(conversation().map(t=>t.intent?.supersedes_turn).filter(Number.isInteger));
    return prior.map((r,k) => {
      const f = S.facts(r), next = prior[k+1] || run;
      const superseded = corrected.has(k+1) || (next?.intent?.update === "correction" &&
        next.intent.focus===r.intent?.focus && !next.intent.supersedes_turn);
      const status = expired(r) ? "原草稿已过期，未提交。" : r.confirmation ? S.turnSummary(r).join(" · ") : "";
      const receipt = f.ticket ? '<button class="link" data-action="receipt" data-receipt="'+k+'">查看提交回执 · '+esc(f.ticket)+'</button>' : "";
      const bubble = userQuestion(r.request.query);
      const input = superseded && (f.app || f.loan)
        ? '<div class="replaced"><span>此编号已更正</span>'+bubble+'</div>' : bubble;
      return '<article class="turn earlier" data-turn="'+k+'">'+input+assistant+
        (r.status==="failed" ? '<p class="hint">这轮处理未完成。</p>' : message(r,f))+
        (status ? '<p class="hint">'+esc(status)+'</p>' : "")+receipt+'</article>';
    }).join("");
  }
  function latest(markup) {
    pane.classList.add("thread");
    story.classList.toggle("multi",!!prior.length);
    pane.innerHTML = transcript()+'<article class="turn current" data-turn="'+prior.length+'">'+markup+'</article>';
    pane.scrollTop = pane.scrollHeight;
  }
  function jumpToTurn(index) {
    const t = pane.querySelector('[data-turn="'+index+'"]');
    if (!t) return;
    pane.querySelector(".referenced")?.classList.remove("referenced");
    if (index < prior.length) {
      t.classList.add("referenced");
      t.scrollIntoView({block:"nearest",behavior:"instant"});
    } else {
      pane.scrollTop=pane.scrollHeight;
      if (innerWidth<=980) t.scrollIntoView({block:"nearest",behavior:"instant"});
    }
    for (const b of story.querySelectorAll("[data-origin]")) {
      const here = Number(b.dataset.origin)===index;
      b.dataset.jump = here ? String(prior.length) : b.dataset.origin;
      b.textContent = here ? "回到本轮" : b.dataset.label;
    }
  }
  window.addEventListener("resize",()=>{
    if (!pane.classList.contains("thread")) return;
    const target=pane.querySelector(".referenced");
    if (target) target.scrollIntoView({block:"nearest",behavior:"instant"});
    else pane.scrollTop=pane.scrollHeight;
  });
  function pending(q,stage,progress) {
    // Do not replace/flicker the running stage (or collapse opened steps) on every poll.
    const marker = active + ":" + stage;
    if (story.dataset.pending === marker) return;
    story.dataset.pending = marker;
    composer.hidden = true;
    setFoot("chatFoot");
    setFoot("draftBar");
    setFoot("storyFoot");
    byId("caseLabel").innerHTML = badge("处理中");
    byId("duration").innerHTML = "";
    latest(userQuestion(q) + assistant + '<div class="typing">正在处理你的问题<span class="dots" aria-hidden="true">…</span></div>');
    const label = stage === "sending" ? "正在发送问题" : S.getStage(stage);
    const done = progress ? S.steps(progress) : [];
    story.innerHTML = timeline(done) + `<div class="pending${done.length ? " continuing" : ""}">
      <span class="spinner" aria-hidden="true"></span><h3>${label}</h3>
      <p>每个环节完成后显示实际用时。</p></div>`;
    story.scrollTop = 0;
    announce(label);
  }
  function citations(r,f) {
    if (!f.cited.length) return "";
    return `<div class="sources">${f.cited.map(c => `<button class="cite" data-cite="${c.number}">${icon("book")}查看原文 [${c.number}]</button>`).join("")}</div>
      <div class="hint">引用历史政策资料，当前规则和个人资格仍需另行核实。</div>`;
  }
  function answerMarkup(r,f) {
    if (r.status === "failed") return "";
    const answer = esc(f.answer).replace(/\[(\d+)\]/g,(s,n) => f.cited.some(c=>c.number===Number(n)) ?
      '<button class="ref" aria-label="查看引用 '+n+'" data-cite="'+n+'">'+s+'</button>' : s);
    return (answer ? '<div class="reply" lang="en">'+answer+'</div>' : "") + citations(r,f);
  }
  function message(r,f) {
    const answer = answerMarkup(r,f);
    if (!r.confirmation || (r.status==="waiting_confirmation" && !expired(r))) return answer;
    const outcome = r.status==="cancelled" ? '<div class="reply" lang="en">'+esc(r.answer)+'</div>' : "";
    return outcome + (answer ? '<details class="before-decision"><summary>查看拟稿时的英文原答'+icon("down")+'</summary>'+answer+'</details>' : "");
  }
  const result = (title,body,tone="") => '<section class="outcome '+tone+'"><h3>'+title+'</h3>'+body+'</section>';
  function ticketCard(r,f) {
    const proof = '<button class="link" data-action="draft">查看草稿</button>';
    if (r.status === "cancelled") return result("草稿已取消",'<p>没有提交工单，原还款记录未改变。</p>',"plain");
    if (f.ticket) return result("模拟工单已提交，仍需核实还款",
      '<p>工单编号 <span class="identifier">'+esc(f.ticket)+'</span></p><button class="link" data-action="receipt">查看提交回执</button>');
    if (f.missingReceipt || r.status === "write_unknown") return result("还不能确认是否提交成功",
      '<p>请核对原记录，避免另建工单。</p><button class="link" data-action="reload">重新读取本次结果</button>' +
      (r.status === "write_unknown" && r.confirmation.confirmation_request_id && r.confirmation.expires_at_ms > Date.now()
        ? '<button class="link" data-action="recover">按原确认重试</button>' : ""), "alert");
    if (!f.canSubmit) return result("草稿信息不足，已停止提交",'<p>请重新读取本次记录核实。</p>',"alert");
    if (expired(r)) return result("草稿已过期，未提交",'<p>请重新查询还款状态后再决定是否提交。</p>',"plain");
    if (r.confirmation.paused) return "";
    return result('还款调查工单 '+badge("尚未提交","warn"),
      `<p>请核实尾号 ${esc(f.loan.account_last4)} 的还款记录。${f.unmatched ? "未匹配不代表扣款失败。" : ""}确认后只提交模拟工单。</p>
       <div class="ticket-row"><span class="expires">${proof} · ${clock(r.confirmation.expires_at_ms)} 前有效</span>
       <div class="buttons"><button class="link" data-action="pause">先问别的</button>
       <button class="outline" data-action="cancel">取消草稿</button>
       <button class="primary" data-action="confirm">确认提交模拟工单</button></div></div>`,"warm");
  }
  function business(r,f) {
    if (r.confirmation) return ticketCard(r,f);
    if (r.status === "clarification" && r.intent?.question_by) return "";
    if (r.status === "clarification") return result("需要补充信息","<p>"+S.clarification(r)+"</p>","warm");
    if (r.status === "insufficient_evidence") return result("资料不足，暂时无法确认","<p>可以换个问法，或补充要了解的具体政策。</p>","warm");
    if (f.failed || ["safe_stop","failed","unresolved"].includes(r.status)) {
      const why = f.failed ? S.failure(f.failed) : r.status === "safe_stop" ? "未通过安全检查。"
        : r.error === "ModelError" ? "本机模型暂时无法完成回答，请检查服务后再试。"
        : "未得到完整结果，请核对本次处理记录。";
      return result("本次查询已停止","<p>"+why+"</p>","alert");
    }
    if (f.pair) return result("现有记录无法证明两件事有关",
      '<p>申请 '+esc(f.app.application_id)+' · '+(f.docs.length ? '待补'+esc(f.docs.join("、")) : esc(f.progress))+
      '<br>贷款尾号 '+esc(f.loan.account_last4)+' · '+esc(f.payment)+'</p>',"plain");
    if (f.app) return result((f.saved ? "上次查询 · " : "")+esc(f.progress)+'<span class="business-id">申请 '+esc(f.app.application_id)+'</span>',
      (f.docs.length ? '<div class="docs">'+f.docs.map(doc=>'<span>'+icon("paper")+esc(doc)+'</span>').join("")+'</div>' : "") +
      '<p>来自模拟学生资助申请，仅反映申请进度，无法据此判断贷款审批或放款情况。</p>');
    if (f.loan && r.offer_investigation) return result('是否需要进一步调查？','<p>可以回复是否需要拟稿。提交前还会请你单独确认。</p>',"warm");
    if (f.loan) return result((f.saved ? "上次查询 · " : "")+esc(f.payment),'<p>尾号 '+esc(f.loan.account_last4)+' · 模拟还款记录。'+
      (f.unmatched ? "目前不能判断扣款是否成功。" : "")+'本次未提交工单。</p>',f.problem ? "warm" : "");
    return "";
  }
  function timeline(items) {
    return items.length ? '<ol class="timeline">'+items.map((item,index) => {
      const detail = item.details.length ? `<div class="breakdown">${item.details.map(([what,when])=>
        '<div><span>'+esc(what)+'</span><span>'+esc(when)+'</span></div>').join("")}
        <small>细项已包含在本环节内，不重复计时。</small></div>` : "";
      return `<li class="${item.tone}"><span class="step-no">${index+1}</span>
        <details><summary><span class="step-title"><strong>${esc(item.title)}</strong><span class="who">${item.turn ? "第 "+item.turn+" 轮" : esc(item.actor)}</span>
        <time>${item.ms > 0 && item.ms < 1 ? "小于 1 毫秒" : S.duration(item.ms)}</time>${icon("down")}</span><span class="step-summary">${esc(item.text)}</span></summary>
        ${detail}</details></li>`;
    }).join("")+'</ol>' : "";
  }
  function explain(r,f) {
    const items = S.steps(r,f), current = r.metrics || {};
    byId("duration").innerHTML = Number.isFinite(current.elapsed_ms)
      ? icon("clock") + (prior.length ? "本轮 " : "处理用时 ")+ "<strong>" + S.duration(current.elapsed_ms)+"</strong>" : "";
    const i = r.intent || {};
    const links = [{turn:i.source_turn || i.supersedes_turn || i.prior_turn,run_id:i.source_run},f.pair]
      .filter(s=>Number.isInteger(s?.turn) && prior[s.turn-1] && (!s.run_id || prior[s.turn-1].run_id===s.run_id));
    const buttons = links.map(({turn},k)=>{
      const topic = prior[turn-1].intent?.focus;
      const label = links.length===1 ? "查看第 "+turn+" 轮原话" : "第 "+turn+" 轮"+(topic==="payment" ? "还款" : "申请");
      return '<button class="link" '+(k ? "" : 'id="turnLink" ')+'data-origin="'+(turn-1)+'" data-label="'+label+
        '" data-jump="'+(turn-1)+'">'+label+'</button>';
    });
    const jump = buttons.length ? '<div class="turn-links">'+buttons.join("")+'</div>' : "";
    const label = f.pair ? "核对两件事" : i.transition==="resume" ? "接回之前的问题" : i.transition==="switch" ? "切换事项" :
      f.saved ? "解释上次结果" : i.update==="correction" ? "更正信息" : i.update==="recheck" ? "重新核实" :
      i.update==="supplement" ? "补充信息" : i.update==="accept_draft" ? "准备调查" :
      i.update==="follow_up" ? "继续咨询" : i.update==="clarified" ? "澄清需求" : "本轮处理";
    const head = prior.length ? '<div class="round-head"><span>第 '+(prior.length+1)+' 轮 · '+label+'</span>'+jump+'</div>' : "";
    story.innerHTML = head+(timeline(items) || '<p class="hint">没有可展示的步骤记录。</p>');
    const timing = S.timing(r,items);
    if (timing && (!prior.length || items.length<=3) && current.elapsed_ms>=1000) {
      story.insertAdjacentHTML("beforeend",'<section class="timing"><div><span>本轮用时最多</span><strong>'+
        esc(timing.name)+' · '+timing.share+'%</strong></div><div class="track" aria-hidden="true"><div style="width:'+
        timing.share+'%"></div></div><p>'+esc(timing.note)+'</p></section>');
    }
    if (prior.length) {
      const sum = S.totals(conversation());
      story.insertAdjacentHTML("beforeend",'<details class="past-rounds"><summary>查看前 '+prior.length+
        ' 轮处理过程<span>整段对话累计 '+ S.duration(sum.elapsed_ms)+icon("down")+'</span></summary>'+
        timeline(S.previousSteps(prior))+'</details>');
    }
    const totals = [], tools = r.tools || [];
    if (Number.isInteger(current.model_calls)) totals.push("AI 调用 "+current.model_calls+" 次");
    const reads = tools.filter(t=>["application_status","loan_status"].includes(t.name));
    const searches = tools.filter(t=>t.name==="policy_search");
    if (reads.length || f.saved) totals.push("业务查询 "+reads.length+" 次");
    if (searches.length) totals.push("资料查询 "+searches.length+" 次");
    if (tools.some(t=>t.name==="support_ticket")) totals.push("工单请求 "+tools.filter(t=>t.name==="support_ticket").length+" 次");
    setFoot("storyFoot",'<span>'+totals.join(" · ")+'</span><button class="link" data-action="details">查看处理记录'+icon("arrow")+'</button>');
    story.scrollTop = 0;
  }
  function render(r) {
    run = r;
    delete story.dataset.pending;
    clearTimeout(expiryTimer);
    const f = S.facts(r);
    const draft = pendingDraft(), parked = draft?.status==="waiting_confirmation" && draft.confirmation.paused;
    const label = expired(r) ? "草稿已过期" : f.ticket ? "工单已提交" : f.missingReceipt ? "提交待核实"
      : parked && draft===r ? "草稿已暂存" : r.offer_investigation ? "等你选择"
      : r.intent?.update === "decline" ? "已停止" : S.status(r.status);
    const tone = ["completed","cancelled"].includes(r.status) && !f.missingReceipt && !r.offer_investigation ? "" : "warn";
    const replay = !newlySent.has(r.run_id);
    byId("caseLabel").innerHTML = [replay ? "历史回放" : "", f.category, "第 "+(prior.length+1)+" 轮"].filter(Boolean).join(" · ") + badge(label,tone);
    const frozen = draft && !parked;
    if (frozen) composer.hidden = true;
    else showComposer(r);
    const jump = '<a class="jump link" href="#explanation">查看过程 ↓</a>';
    setFoot("draftBar",parked ? '<span>还款调查已暂存 · '+clock(draft.confirmation.expires_at_ms)+
      ' 前有效</span><button class="link" data-action="resume">返回草稿'+icon("arrow")+'</button>' : "");
    setFoot("chatFoot", frozen ? '<span>'+(draft.status==="waiting_confirmation" ? "需要更正信息？请先取消草稿" : "请先核实提交结果")+'</span><button class="link" data-action="reload">更新状态</button>'+jump : jump);
    latest(userQuestion(r.request.query)+assistant+message(r,f)+business(r,f)+
      (frozen && draft!==r ? ticketCard(draft,S.facts(draft)) : ""));
    explain(r,f);
    if (draft?.status==="waiting_confirmation") {
      expiryTimer = setTimeout(() => {
        if (run === r && !deciding) {
          const unsent=box.value;
          render(r);
          if (unsent && !composer.hidden) { box.value=unsent; send.disabled=unsent.trim().length<2; }
        }
      },Math.max(1,draft.confirmation.expires_at_ms - Date.now() + 50));
    }
    announce(label);
    if (!replay && !composer.hidden && window.innerWidth > 980 && !sheet.open) box.focus({preventScroll:true});
  }
  function source(number,index) {
    const turn = conversation()[index];
    if (!turn) return;
    const f = S.facts(turn), cite = f.cited.find(c=>c.number === number);
    if (!cite) return;
    const content = f.selected.get(cite.evidence_id);
    const parts = f.answer.split(/(?<=[.!?])\s+(?=[A-Z])/).filter(sentence=>sentence.includes("["+number+"]"));
    dialog("引用原文 ["+number+"]",`
      ${parts.length ? '<div class="guide-intro"><strong>引用这段资料的回答</strong><p lang="en">'+esc(parts.join(" "))+'</p></div>' : ""}
      <p class="hint">学生资助历史资料可能已更新，无法据此判断个人资格。</p>
      <h3 lang="en">${esc(content.title)}</h3>
      <blockquote lang="en">${esc(content.content).replace(/\n\s*\n/g,"\n")}</blockquote>
      <p class="hint">资料出处</p><p class="uri">${esc(content.source_uri)}</p>
      ${raw("查看原始资料字段",content)}`);
  }
  function turnRecord(r,index) {
    const f = S.facts(r), tools = r.tools || [], calls = r.model_calls || [];
    const safe = {query:r.request.query, intent:r.intent, path:r.path, metrics:r.metrics, error:r.error,
      context_source:r.context_source, related_context:r.related_context, generator:r.generator, raw_answer:r.raw_answer,
      model_calls:calls, tools, review:r.review, completion:r.completion,
      citations:r.citations, trace:r.trace, retrieval:r.retrieval, prompt:r.prompt};
    const roles = {policy_answer:"根据政策原文组织回答", task_extraction:"理解问题，提出查询建议"};
    const entries = [...calls.map(c=>[roles[c.purpose] || "模型调用",c.actual_model,S.duration(c.latency_ms)]),
      ...tools.map(t=>[S.toolName(t),t.success ? "成功" : "未取得成功回执",S.duration(t.latency_ms)])];
    const source = f.saved && f.pair ? "对照第 "+r.context_source.turn+" 轮和第 "+f.pair.turn+" 轮的有效回执。本轮没有重新查询。"
      : f.saved ? "沿用第 "+r.context_source.turn+" 轮的有效回执。这次仅解释结果，未重查账户，也未提交操作。"
      : f.app || f.loan ? "个人结论直接来自模拟记录，系统核对后按原字段整理成英文。"
      : f.cited.length ? "AI 根据历史资料回答，程序核对引用编号、数字和部分原文用词。引用核对无法保证每句话都准确。"
      : "以实际记录为准。没有通过核对的内容不作为个人结论。";
    const title = S.turnSummary(r)[0];
    const topics = {payment:"还款查询",application:"申请查询",policy:"政策咨询",ambiguous:"还款情况待确认",
      previous:"延续上一个话题",multiple:"多个事项",unclear:"需要澄清",other:"其他事项",unsupported:"暂不支持的操作"};
    const proposal = topics[r.intent?.model_proposal?.intent];
    const actual = f.pair ? "核对两份记录的关系" : topics[r.intent?.focus];
    const decision = proposal && actual && proposal!==actual ?
      '<p class="hint">AI 最初判断为「'+esc(proposal)+'」。结合本轮表述和可用的对话信息，系统按「'+esc(actual)+'」处理。</p>' : "";
    const question = r.intent?.question_by && r.status === "clarification" ?
      (r.intent.question_by==="model" ? "这次追问由 AI 生成，系统核对了所需信息。" : "系统按缺少的信息给出追问。") : "";
    return `<details class="turn-record" ${r === run ? "open" : ""}>
      <summary>第 ${index+1} 轮 · ${esc(title)} <span>${S.duration(r.metrics?.elapsed_ms)} ${icon("down")}</span></summary>
      <p lang="en">${esc(r.request.query)}</p>
      <div class="guide-intro">${question || source}</div>${decision}
      ${timeline(S.steps(r,f))}
      ${entries.length ? '<h3>实际调用</h3><div class="call-list">'+entries.map(([a,b,c]) =>
        '<div><strong>'+esc(a)+'</strong><span>'+esc(b)+'</span><span>'+esc(c)+'</span></div>').join("")+'</div>' : ""}
      <p class="hint">本机记录编号</p><p class="uri">${esc(r.run_id)}</p>
      ${raw("查看脱敏技术记录",safe)}</details>`;
  }
  function record() {
    dialog("本次处理记录",`
      <div class="guide-intro">累计处理时间为各轮服务器用时之和，不含排队、等待你回复或确认、网页显示。模型和查询耗时已包含在对应环节，未独立计时的部分不估算。</div>
      ${conversation().map(turnRecord).join("")}`);
  }
  function proof(draft, index) {
    const subject = draft ? pendingDraft() : (Number.isInteger(index) ? prior[index] :
      conversation().findLast(r=>S.ticketNumber(r)));
    if (!subject) return;
    const f = S.facts(subject);
    if (draft && f.draft) dialog("还款调查草稿",`
      <p>本次请求核实尾号 ${esc(f.loan?.account_last4)} 的还款情况。工单仅关联本次模拟个案和待核实事项，不会改变还款记录。</p>
      <h3>提交内容</h3><p>模拟个案编号　${esc(f.draft.case_id)}</p>
      <p>待核实事项　${f.draft.open_external_issues.includes("loan-payment-issue") ? "贷款还款异常" : "见草稿原文"}</p>
      <p>确认有效期至　${clock(subject.confirmation.expires_at_ms)}</p>${raw("查看草稿原文",f.draft)}`);
    if (!draft && f.ticket) dialog("模拟工单回执",`
      <p>工单已登记，还款结果仍需核实。</p><p class="identifier">${esc(f.ticket)}</p>
      ${raw("查看原始回执",subject.confirmation.receipt)}`);
  }
  const headers = {"X-User-ID":"user-001","X-Session-ID":"session-001"};
  async function api(path, body) {
    const response = await fetch("/api/demo/" + path, {
      method:body ? "POST" : "GET", cache:"no-store",
      headers:body ? {...headers,"Content-Type":"application/json"} : headers,
      body:body ? JSON.stringify(body) : undefined,
      signal:AbortSignal.timeout(35000)
    });
    if (!response.ok) throw Object.assign(new Error("请求未完成"),{code:response.status});
    return response.json();
  }
  const errorMessage = e => ({
    403:"当前模拟身份无权读取。",404:"没有找到这次对话。",409:"请求状态已改变，请先核对原记录。",
    422:"请检查问题长度和格式。",503:"本机服务暂时不可用，请检查服务后再试。"
  })[e.code] || "暂时无法连接本机服务。";
  async function recent() {
    dialog("最近对话","<p>正在读取本机记录…</p>");
    try {
      const result = await api("loans");
      if (!sheet.open || byId("sheetTitle").textContent !== "最近对话") return;
      const rows = result.items.filter(r=>validId(r.run_id));
      byId("sheetBody").innerHTML = !rows.length ? "<p>还没有学生贷款对话。发送第一条问题后，就可以从这里找回。</p>" :
        '<p class="hint">只显示本机最近 20 条学生贷款对话。打开记录不会重新发起查询。</p>' +
        rows.map(r => `<button class="history-item" data-run="${r.run_id}">
          <span>${stamp(r.created)} · ${r.conversation_id ? r.turn_count+" 轮" : "旧版回放"} · ${r.status==="waiting_confirmation" && r.expires_at_ms<=Date.now() ? "草稿已过期" : S.status(r.status)}</span>
          <span lang="en">${esc(r.query)}</span></button>`).join("");
    } catch (e) {
      if (sheet.open && byId("sheetTitle").textContent === "最近对话") byId("sheetBody").textContent = errorMessage(e);
    }
  }
  async function read(id, key, message="", restore=false) {
    if (!validId(id)) return note("对话地址有误，请从最近对话中选择。");
    try {
      const data = await api((restore ? "loans/" : "runs/")+id);
      if (key !== active) return;
      if (restore) {
        const turns = data.turns;
        if (!Array.isArray(turns) || !turns.some(t=>t.run_id===id) ||
           !turns.every(t=>validId(t.run_id) && t.request?.surface==="student_loans")) throw new Error("记录不完整");
        prior = turns.slice(0,-1);
        id = turns.at(-1).run_id;
        newlySent.delete(id);
        updateUrl(id);
        restore = false;
      }
      const r = data.turns?.at(-1) || data;
      if (r.run_id !== id || r.request?.surface !== "student_loans") {
        reset();
        return note("这条记录不属于学生贷款助手。请从最近对话中选择。");
      }
      note();
      run = r;
      if (live(r)) {
        pending(r.request.query, r.stage, r.progress);
        pollTimer = setTimeout(()=>read(id,key),750);
      } else {
        render(r);
        if (message && !["completed","cancelled"].includes(r.status)) note(message);
      }
    } catch (e) {
      if (key !== active) return;
      delete story.dataset.pending;
      if (message && (run?.confirmation || pendingDraft())) {
        // Neither the decision nor its read-back was acknowledged. Do not
        // re-enable an old draft until this exact job has been read again.
        clearTimeout(expiryTimer);
        byId("caseLabel").innerHTML = badge("操作待核实","warn");
        latest((run?.request ? userQuestion(run.request.query) : "") + result("尚未收到操作结果",
          "<p>请重新读取这次记录。核实前请勿重复提交。</p>","alert"));
        setFoot("chatFoot");
        setFoot("draftBar");
        composer.hidden=true;
        story.innerHTML = '<p class="hint">等待核实原记录，暂不更新处理结果。</p>';
        byId("duration").textContent = "";
        setFoot("storyFoot");
        run = null;
      } else if (!run || live(run)) {
        story.innerHTML = '<p class="hint">查询状态暂时无法获取。重新读取不会重复发送问题。</p>';
        byId("caseLabel").textContent = "读取中断";
        latest((run?.request ? userQuestion(run.request.query) : "")+'<p class="hint">请核对原对话状态。</p>');
      }
      note(errorMessage(e),()=>read(id,key,message,restore));
    }
  }
  function openRun(id) {
    if (deciding) return;
    reset();
    if (!validId(id)) return note("对话地址有误，请从最近对话中选择。");
    updateUrl(id);
    composer.hidden = true;
    pane.innerHTML = '<p class="hint">正在读取这次对话…</p>';
    story.innerHTML = "";
    newlySent.delete(id);
    read(id,active,"",true);
  }
  async function ask(body) {
    if (deciding) return;
    const key = ++active;
    if (body.reply_to && run?.run_id === body.reply_to) prior.push(run);
    run = null;
    note();
    pending(body.query,"sending");
    try {
      const task = await api("loans",body);
      if (key !== active) return;
      if (!validId(task.run_id)) throw new Error("未获得记录编号");
      box.value = "";
      updateUrl(task.run_id);
      newlySent.add(task.run_id);
      run = {run_id:task.run_id,request:body,status:"queued"};
      await read(task.run_id,key);
    } catch (e) {
      if (key !== active) return;
      latest(userQuestion(body.query));
      byId("caseLabel").textContent = "发送未确认";
      story.innerHTML = '<p class="hint">还没有收到处理记录。可重试原请求，或到最近对话中核对。</p>';
      if (e.code===409 && body.reply_to) {
        note("对话已有更新或正在办理，请读取最新状态。",()=>openRun(body.reply_to),"更新对话");
      } else {
        note(errorMessage(e),()=>ask(body),"重试原请求");
        setFoot("chatFoot",'<button class="link" data-action="edit">'+icon("edit")+'修改后新建对话</button>');
      }
    }
  }
  function lock(value) {
    deciding = value;
    byId("newChat").disabled = byId("recent").disabled = value;
    document.querySelectorAll(".ticket-row button,#chatFoot button,#draftBar button,#notice button,.outcome button").forEach(b=>b.disabled=value);
    send.disabled = value || box.value.trim().length < 2;
    box.disabled = value;
  }
  async function decide(action) {
    if (deciding || !run) return;
    const r = pendingDraft() || run, latestRun = run, f = S.facts(r), c = r.confirmation;
    const confirm = action==="confirm" || action==="recover";
    if (action === "recover") {
      if (r.status !== "write_unknown" || !c?.confirmation_request_id || !(c.expires_at_ms > Date.now())) return;
    } else if (!f.canSubmit || expired(r)) return render(latestRun);
    const payload = confirm ? {
      confirmation_request_id:c.confirmation_request_id || "confirm-"+r.run_id, payload_sha256:c.payload_sha256
    } : {};
    ++active;
    lock(true);
    note(confirm ? "正在核实提交结果，请勿重复操作。" : action==="pause" ? "正在暂存草稿…" :
      action==="resume" ? "正在读取原草稿…" : "正在取消草稿…");
    try {
      const result = await api("runs/"+r.run_id+"/"+(confirm ? "confirm" : action), payload);
      if (result.run_id !== r.run_id || result.request?.surface !== "student_loans") throw new Error("记录不匹配");
      newlySent.add(result.run_id);
      note();
      const unsent=box.value;
      if (r===latestRun) render(result);
      else {
        prior[prior.indexOf(r)] = result;
        render(latestRun);
        if (result.status==="cancelled" || S.ticketNumber(result)) {
          pane.querySelector(".current").insertAdjacentHTML("afterend",ticketCard(result,S.facts(result)));
          pane.scrollTop = pane.scrollHeight;
        }
      }
      if (unsent && !composer.hidden) {
        box.value=unsent;
        box.dispatchEvent(new Event("input"));
      }
    } catch (e) {
      const msg = e.code === 409 ? "原记录状态已变化，请核对后再操作。" : "未收到操作回执，请核对原记录，避免另行提交。";
      // Never replay a POST automatically. Re-read this exact job and leave
      // the original key intact even if the bridge lost the HTTP response.
      await read(latestRun.run_id,active,msg,true);
    } finally {
      lock(false);
    }
  }
  byId("newChat").onclick = startFresh;
  byId("guide").onclick = guide;
  byId("recent").onclick = recent;
  byId("closeSheet").onclick = () => sheet.close();
  sheet.addEventListener("click",e => {
    const b = sheet.getBoundingClientRect();
    if (e.target === sheet && (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)) sheet.close();
  });
  document.addEventListener("click",e => {
    const btn = e.target.closest("button");
    if (!btn || btn.disabled) return;
    const data = btn.dataset;
    if (data.example !== undefined) {
      box.value = examples[Number(data.example)][3];
      box.focus();
      box.setSelectionRange(box.value.length, box.value.length);
      send.disabled = false;
      note();
    } else if (data.cite) source(Number(data.cite),Number(btn.closest("[data-turn]")?.dataset.turn));
    else if (data.run) openRun(data.run);
    else if (data.jump !== undefined) jumpToTurn(Number(data.jump));
    else if (["cancel","confirm","recover","pause","resume"].includes(data.action)) decide(data.action);
    else if (data.action === "edit") reset(run?.request.query || box.value);
    else if (data.action === "close") sheet.close();
    else if (data.action === "leave") reset();
    else if (data.action === "details") record();
    else if (data.action === "guide") guide();
    else if (data.action === "draft" || data.action === "receipt") proof(data.action === "draft",Number(data.receipt));
    else if (data.action === "reload" && run) read(run.run_id,++active,"",true);
    else if (data.action === "retry" && retry) retry();
  });
  box.oninput = () => {
    send.disabled = box.value.trim().length < 2;
    if (run) {
      box.rows = 1;
      box.rows = Math.max(1,Math.min(4,Math.ceil(box.scrollHeight/parseFloat(getComputedStyle(box).lineHeight)-0.05)));
    }
    note();
  };
  box.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!send.disabled) composer.requestSubmit();
    }
  });
  composer.onsubmit = e => {
    e.preventDefault();
    const query = box.value.trim();
    if (composer.hidden || send.disabled || query.length < 2) return;
    if (/\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){10,18}\d\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}/i.test(query))
      return note("请去掉证件号、长号码或邮箱，仅用模拟信息提问。");
    ask({query,client_request_id: "loan-"+crypto.randomUUID(),...(run ? {reply_to:run.run_id} : {})});
  };
  const params = new URLSearchParams(location.search);
  if (params.has("loan")) openRun(params.get("loan"));
  else reset();
})();
