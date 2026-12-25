"use strict";

// Pure projection of this run. An example, its position and its wording are
// deliberately absent from this file. Only completed, timed events become steps.
const LoanStory = (() => {
  const list = value => Array.isArray(value) ? value : [];
  const named = (key, table, fallback) => Object.hasOwn(table, key) ? table[key] : fallback;
  const timed = n => Number.isFinite(n) && n >= 0;
  function duration(n, fallback = "未单独计时") {
    if (!timed(n)) return fallback;
    if (n >= 1000) return (n / 1000).toFixed(2) + " 秒";
    if (n > 0 && n < 0.001) return "小于 0.001 毫秒";
    return Number(n.toFixed(n < 1 ? 3 : n < 10 ? 2 : 1)) + " 毫秒";
  }
  const elapsed = events => events.length && events.every(e => timed(e.elapsed_ms))
    ? events.reduce((sum, e) => sum + e.elapsed_ms, 0) : null;
  const docName = id => named(id, {"income-proof":"收入证明","identity-proof":"身份证明","tax-proof":"纳税证明"}, "其他材料");
  const getStage = key => named(key, {
    queued:"正在排队",normalize_input:"正在读取问题",understand_query:"正在理解你的问题",
    read_context:"正在核对这段对话的前文",explain_record:"正在对照之前查到的结果",
    route_domain:"正在确认服务范围",validate_task:"正在检查查询信息",select_execution:"正在确定查询方式",
    retrieve_policy:"正在查找相关历史政策",workflow:"正在核对模拟业务记录",verify_completion:"正在核对查询结果",
    compose_answer:"正在根据资料整理回答",verify_answer:"正在核对回答中的引用",risk_review:"正在检查答复",
    await_confirmation:"正在核对待确认的草稿",finalize:"正在返回结果"
  }, "正在读取处理进度");
  const labels = {
    queued:"排队中",running:"处理中",completed:"已答复",clarification:"需要补充",
    waiting_confirmation:"等你确认",cancelled:"草稿已取消",write_unknown:"提交待核实",
    unresolved:"尚未查清",safe_stop:"查询已停止",insufficient_evidence:"资料不足",failed:"查询中断"
  };
  const status = s => named(s,labels,"待核实");
  const goalNames = {ground_policy_guidance:"政策咨询",investigate_application_status:"进度查询",
                     investigate_loan_status:"异常处理"};
  const eventNames = {
    read_context:"读取本次会话",explain_record:"依据已核实的记录解释",
    draft_pause:"暂存草稿",draft_resume:"回到原草稿",
    normalize_input:"读取问题",understand_query:"识别需求",route_domain:"确定服务范围",validate_task:"检查查询条件",
    select_execution:"确定处理方式",retrieve_policy:"查询历史政策",workflow:"执行账户查询",
    verify_completion:"核对业务结果并整理回复",compose_answer:"整理回答",verify_answer:"核对引用与数字",
    risk_review:"检查答复风险",await_confirmation:"读取并核对草稿",finalize:"返回结果",
    confirmation_result:"处理本次选择",retrieve:"按关键词和语义查找",fuse:"合并并保留候选资料",
    rerank:"重排相关资料",evaluate_evidence:"选择参考资料",repair_query:"换个说法再查"
  };
  const toolNames = {policy_search:"历史资料查询",application_status:"模拟申请查询",loan_status:"模拟还款查询",
                     user_confirmation:"核对本人确认",support_ticket:"提交模拟工单"};
  const titleOf = e => named(e.node,eventNames,"处理记录");
  const toolName = t => named(t.name,toolNames,"业务操作");
  const stageLine = e => [titleOf(e), duration(e.elapsed_ms)];
  const toolLine = t => [toolName(t) + (t.attempts > 1 ? "（共 " + t.attempts + " 次尝试）" : ""), duration(t.latency_ms)];

  function clarification(r) {
    const i = r.intent || {};
    const missing = list(i.missing);
    if (i.scope_reason === "payment_kind") return "降低月供和查找已付的款项，处理方式不同。先了解你遇到的是哪一种。";
    if (i.scope_reason === "digits_only") return "还不清楚要查什么。请先用英文说明要查申请还是核对还款。";
    if (i.scope_reason === "application_format") return "仅有数字无法定位申请，需要带字母前缀的完整模拟申请号。";
    if (i.scope_reason === "unknown_id") return "没有编号就无法核对个人记录。你可以从「使用说明」中找到模拟编号。";
    if (i.scope_reason === "no_read") return "已按你的要求跳过个人记录查询。";
    if (i.scope_reason === "unsupported") return "这里无法办理这项操作，账户未做更改。";
    if (i.scope_reason === "topic") return "还不清楚你需要了解政策、查询申请，还是核对还款。";
    if (i.scope_reason === "language") return "请用英文提问。可以先选一个示例，再修改问题。";
    if (i.scope_reason === "multiple") return "有几件事需要分别处理。请先说要查哪一项，之后可以在这里继续。";
    if (i.scope_reason === "pending_draft") return "有一份还款调查草稿已暂存。请先返回原草稿，取消后再改账户或发起新的调查。";
    if (i.expired_reference) return "先前的个人信息已过期。请重新提供模拟编号，系统会核对查询权限。";
    if (i.scope_reason === "correct_number") return "已停止使用之前的编号。请提供正确的模拟编号。";
    if (i.scope_reason === "scope" || r.routing?.issue) return "这里只处理学生贷款政策、学生资助申请进度和还款异常。";
    if (missing.includes("application_id")) return "需要申请号才能找到对应记录。只需回复模拟申请号。";
    if (missing.includes("account_last4")) return "需要定位贷款账户，只需回复模拟尾号后四位，无需提供完整账号。";
    if (missing.includes("payment_kind")) return "请说明是月供有压力，还是已经还款却没有显示。";
    if (/one application/i.test(r.answer)) return "请一次只查一个模拟编号。";
    if (/shorten/i.test(r.answer)) return "请将政策问题缩短至 500 个字符以内。";
    if (/not supported/i.test(r.answer)) return "这里无法办理这项操作。账户未做更改。";
    return "请继续补充你需要帮助的事项。";
  }
  function failure(t) {
    if (t?.status_code === 403) return "当前模拟身份无权查看，已停止查询。";
    if (t?.status_code === 404) return "没查到相应记录，请核对模拟编号。";
    if (t?.status_code === 429) return "服务暂时繁忙，请稍后再查。";
    if (t?.error_code === "timeout" || t?.status_code === 504) return "服务未及时回复，本次无法核实。";
    return "没有获得可核对的结果。";
  }
  function ticketNumber(r) {
    const c = r.confirmation, receipt = c?.receipt, out = receipt?.output;
    if (r.status !== "completed" || c?.write_executed !== true || receipt?.status !== "success"
        || receipt.tool_name !== "support_ticket" || !c.draft?.case_id || out?.case_id !== c.draft.case_id
        || !c.payload_sha256 || out.payload_sha256 !== c.payload_sha256
        || typeof out.ticket_id !== "string" || !out.ticket_id.trim()) return "";
    return out.ticket_id;
  }
  function facts(r) {
    const tools = list(r.tools), intent = r.intent || {};
    const selected = new Map(list(r.evidence).filter(e => e.evidence_id).map(e => [e.evidence_id,e]));
    const cited = list(r.citations).filter(c => Number.isInteger(c.number) && selected.has(c.evidence_id));
    const source = r.context_source;
    const saved = !!(r.status==="completed" && r.path==="explain_record" && r.generator==="verified_context" &&
      source?.run_id && source.run_id===intent.source_run && list(source.request_ids).length &&
      source.turn===intent.source_turn && intent.field_source==="verified_receipt" && !tools.length);
    const oneRead = (name, key) => {
      if (saved && source.tool===name && intent[key] && r.facts?.[name]?.[key]===intent[key]) return r.facts[name];
      const hits = tools.filter(t => t.name === name);
      const item = hits.length === 1 && hits[0].success === true && hits[0].output;
      return item && intent[key] && item[key] === intent[key] ? item : null;
    };
    const primaryApp = oneRead("application_status", "application_id");
    const primaryLoan = oneRead("loan_status", "account_last4");
    const other = r.related_context?.source, otherFacts = r.related_context?.facts;
    const expected = primaryLoan ? "application_status" : primaryApp ? "loan_status" : "";
    const pair = r.status==="completed" && intent.relation && expected && other?.tool===expected &&
      other.run_id && Number.isInteger(other.turn) && other.turn===intent.related_turn &&
      other.run_id!==source?.run_id && list(other.request_ids).length &&
      otherFacts?.[expected]?.[primaryLoan ? "application_id" : "account_last4"] ? other : null;
    const app = primaryApp || (pair && otherFacts.application_status);
    const loan = primaryLoan || (pair && otherFacts.loan_status);
    const docs = [...new Set(list(app?.missing_document_ids))].map(docName);
    const problem = loan?.payment_status_code === "payment_issue";
    const unmatched = problem && /not been matched|payment is unmatched/i.test(loan.servicer_message || "");
    const payment = unmatched ? "最近一笔还款尚未匹配到账户" : problem ? "还款记录有待核实" :
      loan?.payment_status_code === "current" ? "还款状态正常" : "已取得还款记录";
    const progress = app && named(app.status_code, {waiting_materials:"等待补交材料",under_review:"审核中",
      approved:"申请已获批准",rejected:"申请未获批准"},"已查到申请记录");
    const ticket = ticketNumber(r);
    const draft = r.confirmation?.draft;
    const canSubmit = r.status === "waiting_confirmation" && !!draft?.case_id && problem
      && intent.ticket === true && list(draft.open_external_issues).includes("loan-payment-issue")
      && r.confirmation.write_executed === false && /^[a-f0-9]{64}$/.test(r.confirmation.payload_sha256)
      && timed(r.confirmation.expires_at_ms) && r.completion?.confirmation_failure === "confirmation_missing";
    const failed = tools.find(t => t.success === false && !["user_confirmation","support_ticket"].includes(t.name));
    const missingReceipt = r.confirmation && r.status === "completed" && !ticket;
    const category = pair ? "申请与还款" : list(intent.goals).length === 1
      ? named(intent.goals[0],goalNames,"") : "";
    const original = r.confirmation?.original_answer || list(r.trace).find(e => e.node === "await_confirmation")?.output?.answer;
    const answer = r.confirmation ? original || (r.status === "waiting_confirmation" ? r.answer : "") : r.answer;
    return {app,loan,pair,docs,progress,payment,problem,unmatched,cited,selected,draft,canSubmit,ticket,failed,saved,
            missingReceipt,category,answer};
  }
  const searchCounts = e => {
    const o = e.output || {};
    const count = n => Number.isFinite(n) ? n + " 段" : "未记录";
    return named(e.node, {
      retrieve:"关键词 " + count(o.sparse) + "，语义 " + count(o.dense),
      fuse:"合并后保留 " + count(o.candidates), rerank:"重新排序 " + count(o.scored),
      evaluate_evidence:"选出 " + count(o.selected), repair_query:"调整搜索词"
    },titleOf(e));
  };

  function steps(r, f = facts(r)) {
    const all = list(r.trace), main = all.filter(e => e.graph === "demo"), tools = list(r.tools);
    const pick = (...names) => main.filter(e => names.includes(e.node));
    const items = [];
    function add(events, title, text, actor, details = [], tone = "") {
      if (!events.length) return;
      const broken = events.some(e => e.error || e.output?.status === "failed");
      items.push({title, text:broken ? "处理没有完成，无法据此给出结论。" : text, actor,
                  ms:elapsed(events), tone:broken ? "bad" : tone, events, calls:list(r.model_calls),source:r.intent?.source,
                  generator:r.generator,confirmation:!!r.confirmation,
                  details:details.length ? details : events.map(stageLine)});
    }
    const i = r.intent || {};
    const intro = pick("normalize_input","understand_query","route_domain","validate_task","select_execution");
    const skippedSearch = r.path === "retrieve_policy" && r.status === "clarification" &&
      !tools.some(t=>t.name === "policy_search") && !list(r.retrieval).length;
    const early = r.status === "clarification" && (!r.path || skippedSearch);
    const taskModel = list(r.model_calls).some(c => c.purpose === "task_extraction") ||
      intro.some(e => list(e.model_calls).includes("task_extraction"));
    const actor = taskModel && i.source !== "rules_invalid_model_json" ? "AI 与规则" : "系统规则";
    const scope = i.application_id ? "从提问中找到了申请号 " + i.application_id + "，只查这份申请。"
      : i.account_last4 ? "提问中的贷款尾号是 " + i.account_last4 + (i.ticket ? "，你希望有异常时先拟好工单。" : "，只核查还款情况。")
      : r.path === "retrieve_policy" ? "这是一般政策问题，只查公开资料，无需访问个人账户。" : "根据问题检查需要哪些信息。";
    const field = i.application_id ? "申请号 " + i.application_id : i.account_last4 ? "账户尾号 " + i.account_last4 : "";
    const observed = list(i.missing)[0];
    const topics = {application:"申请进度",payment:"还款记录",policy:"还款政策"};
    const name = named(i.focus,topics,"当前问题");
    const source = Number.isInteger(i.source_turn) ? "第 "+i.source_turn+" 轮" : "此前";
    const returning = i.transition==="resume", switching = i.transition==="switch";
    const from = named(i.from_topic,topics,"上一个问题");
    const change = returning ? "从"+from+"回到"+name+"。" : switching ? "从"+from+"转到"+name+"。" : "";
    const evidence = i.reported_debit ? "你提到银行已扣款，这一点还没有银行回执佐证。" : "";
    const context = pick("read_context");
    const used = !!(i.source_turn || switching || returning || i.supersedes_turn || i.reuse_record);
    if (used && context.length) {
      // The context loader reads a bounded prefix. The next node decides what is relevant.
      const other = f.pair;
      const note = other && i.reuse_record ?
        "分别找到"+source+"的"+name+"和第 "+other.turn+" 轮的"+(i.focus==="payment"?"申请进度":"还款记录")+"。"
        : i.supersedes_turn ? "第 "+i.supersedes_turn+" 轮查过另一份记录。本轮按你更正的编号处理。"
        : i.focus==="policy" && i.source_turn ? "找到"+source+"介绍过的方案，不沿用个人账户信息。"
        : i.field_source==="verified_receipt" ? "找到"+source+"已核实的"+field+"，无需你重复提供。"
        : returning ? "这段对话里之前谈过"+name+"，只使用与本次问题有关的内容。"
        : "已分开保存不同事项的信息，未把"+from+"当作本轮的查询凭据。";
      add(context,other && i.reuse_record ? "找回两次查询结果" : returning ? "找回之前的"+name
          : switching ? "区分两件事" : "核对上文",other && i.reuse_record ? note : change+note,"会话记录");
    } else if (context.length) {
      intro.splice(1,0,...context);
    }
    if (early && observed && i.question_by && pick("validate_task").length) {
      const focus = named(i.focus,{application:"你想了解学生资助申请的进度。",
        payment:evidence || "你想核实已付的款项有没有记到账户上。",
        ambiguous:"还款遇到困难，可能是月供有压力，也可能是已还的款项没有显示。"},"还需要了解你想办理的事项。");
      const kind = named(observed,{application_id:"询问申请编号",account_last4:"只问账户后四位",
        payment_kind:"先问清还款困难的原因"},"请你补充情况");
      const missingNumber = ["application_format","invalid_number","correct_number","language","unknown_id"].includes(i.scope_reason);
      add(pick("normalize_input","understand_query",...(!used ? ["read_context"] : [])),missingNumber ? "核对补充的信息" :
          i.question_by === "model" ? "理解需求并拟好追问" : "理解你的需求",
          missingNumber ? clarification(r) : focus,actor);
      add(pick("route_domain","validate_task","finalize"),kind,
          missingNumber ? "信息还不完整，暂停查询，等待你更正。" : clarification(r),
          "系统规则",[], "warn");
    } else {
      const update = named(i.update,{
        supplement:["接上刚才的查询","你补充了" + field + "，用它继续查" + (i.application_id ? "申请进度。" : "还款记录。")],
        correction:["按更正后的信息重查","改用你刚提供的" + field + "，重新核对权限和记录。"],
        accept_draft:["确认你同意拟稿","沿用上次查到的" + field + "。拟稿前再查一次，确认异常仍在。"],
        recheck:i.refresh_reason==="stale" ? ["先前结果已过时","保留编号，重新核对权限和当前记录。"]
          : i.refresh_reason==="retry" ? ["重试上次未完成的查询","只重查未成功的事项，再次核对权限。"]
          : [i.refresh_reason==="lookup" ? "核对当前进度" : "按你的要求再查一次","使用上次的" + field + "，重新查询。"],
        follow_record:i.reuse_record ? ["理解这次追问",i.relation ? "你想知道两件事是否相关，需要分别看能证实什么。"
          : i.focus==="application" ? "你在追问之前的申请结果，无需再提交一次查询。"
          : "你想弄清还款结果的含义，无需再查同一份记录。"] :
          ["接着核对上次的记录","你的追问指向上次的" + field + "，再次核对权限和最新状态。"],
        decline:["按你的选择停止","本轮没有继续查询，也没有提交工单。"],
        clarified:["根据补充确定需求","结合前面的描述，确认需要查历史政策，无需个人账户信息。"],
        follow_up:["结合上文理解追问",i.personal_eligibility ? "可以解释政策条件，不能据此认定个人资格。" :
          "结合前面谈到的政策方案，查找能回答本轮问题的资料。"]
      },["理解问题",scope]);
      if (i.horizon && !early && r.path==="retrieve_policy") {
        const temporary = i.horizon==="temporary";
        add(intro,temporary ? "明确眼前的困难" : "明确长期的还款需求",
            temporary ? "你担心近期还款，重点查找短期缓解压力的办法。" : "你想持续降低每月负担，重点查找长期调整方案。",actor);
      } else if (i.notice && i.personal_eligibility) {
        add(pick("normalize_input","understand_query",...(!used ? ["read_context"] : [])),
          "识别个人资格问题","你想知道自己能否申请这项方案。",actor);
        add(pick("route_domain","validate_task","finalize"),"说明能核实的范围",
          "历史资料不能确定个人资格。没有查询账户，建议向贷款服务机构确认现行要求。","系统规则");
      } else {
        add(early || i.update === "decline" ? [...intro,...pick("finalize")] : intro,
            early ? "检查提问信息" : update[0], early ? clarification(r) : update[1], actor,[],early ? "warn" : "");
      }
    }

    if (pick("explain_record").length) {
      const app = f.app ? (f.docs.length ? "申请还缺"+f.docs.join("、")+"。" : "申请状态为"+f.progress+"。") : "";
      const loan = f.loan ? f.payment+"。"+(f.problem && !i.relation ?
        (i.reported_debit ? "你提到银行已扣款，但无法核实是否为同一笔。" : "不能认定付款失败。") : "") : "";
      const result = app+loan;
      add(pick("explain_record","risk_review","finalize"), f.pair ? "分别核对，避免误判" :
          result ? "解释已查到的结果" : "停止引用旧结果",
          result ? result+(i.relation ? "没有资料能证明两件事有因果关系。" : "本轮没有重新访问账户。")
          : "缺少匹配的有效记录，无法给出个人结论。","系统规则",[],result ? "" : "warn");
    }
    const search = pick("retrieve_policy");
    if (skippedSearch) {
      add(search,"检查提问长度", "问题过长，未开始查找资料。","系统规则",[],"warn");
    } else if (search.length) {
      const events = list(r.retrieval).flatMap(s => list(s.events));
      const ranked = events.filter(e => e.node === "rerank").at(-1)?.output?.scored;
      const rounds = events.filter(e => e.node === "retrieve").length;
      const count = r.selected_count ?? f.selected.size;
      const summary = f.failed ? failure(f.failed) : !count ? "没有选出足够相关的历史资料。"
        : (rounds > 1 ? "换词重查后，" : "") + (ranked != null ? "按相关性比较了 " + ranked + " 段资料，" : "")
          + "选出 " + count + " 段供回答参考。";
      add(search,"查找历史政策",summary,"资料库",events.map(e => [searchCounts(e),duration(e.elapsed_ms)]),
          f.failed ? "bad" : !count ? "warn" : "");
    }
    const work = pick("workflow");
    if (work.length) {
      const reads = tools.filter(t => ["loan_status","application_status"].includes(t.name));
      const result = f.app && i.application_id ? "你有权查看这份申请。当前状态为「" + f.progress + "」。"
        : f.loan ? "你有权查看该账户。" + f.payment + "。" + evidence : failure(f.failed);
      add(work, i.application_id ? "核实权限，查申请进度" : "核实权限，查还款记录",
          result, "模拟业务系统", reads.map(toolLine), !f.app && !f.loan ? "bad" : "");
    }
    const complete = pick("verify_completion","risk_review","finalize").filter(e =>
      e.node === "verify_completion" || (work.length && !pick("await_confirmation").length));
    if (pick("verify_completion").length) {
      const ok = r.completion?.task_completed || !!r.confirmation;
      const text = !ok ? "没有足够的业务记录，停止给出个人结论。"
        : i.relation ? "现有记录不能证明还款与申请进度之间有因果关系。"
        : f.app && f.docs.length ? "记录中列出" + f.docs.join("、") + "，据此提醒你补交。"
        : f.app ? "直接转述申请记录，未检查放款情况。"
        : r.offer_investigation ? "无法从账户记录判断银行是否扣款。先问你是否需要调查，尚未拟稿或提交。"
        : f.unmatched ? "还款记录没有银行扣款结果，无法确认扣款是否成功。"
        : f.loan ? "按服务方返回的还款信息答复。" : "未取得可用于回答的记录。";
      add(complete, i.relation ? "核实能否判断关联" : f.app && f.docs.length ? "列出待补材料" : r.offer_investigation ? "询问是否要进一步调查"
          : f.loan ? "判断还需核实什么" : "核对查询结果",text,"系统规则",[],ok && !r.offer_investigation ? "" : "warn");
    }
    const compose = pick("compose_answer");
    if (compose.length) {
      const sent = list(r.prompt?.evidence_ids).length;
      const model = list(r.model_calls).some(c => c.purpose === "policy_answer");
      const filtered = list(r.prompt?.excerpted_ids).length;
      const stopped = list(r.review?.blocked).includes("no_usable_excerpt");
      add(compose,stopped ? "筛查可用资料" : "根据资料整理回答",
          stopped ? "移除不宜用来回答的历史内容后，没有可引用的资料，未调用 AI 写答复。"
          : filtered && sent ? "先排除不宜直接套用的历史表述，AI 根据 "+sent+" 段资料中的可用内容作答。"
          : sent ? "AI 参考这 " + sent + " 段原文起草答复，为结论标注出处。"
          : "尝试根据查到的资料回答。",model ? filtered ? "AI 与规则" : "AI" : "系统");
    }
    if (pick("verify_answer").length) {
      const ok = r.status === "completed" && f.cited.length > 0;
      const text = ok ? "已检查引用编号、数字和用词。最终引用 " + f.cited.length + " 段原文。"+
          (i.ask_horizon ? "再了解你担心的是下一期还是长期负担。" : i.personal_eligibility ? "个人资格仍需另行核实。" : "")
        : list(r.review?.blocked).includes("no_usable_excerpt") ? "不根据缺少依据的内容推测个人结果。"
        : list(r.review?.blocked).includes("historical_emergency") ? "历史应急措施不能直接用来判断现在的还款安排，已停止展示这份答复。"
        : list(r.review?.blocked).includes("unverified_comparison") ? "资料没有直接说明不同方案的待遇差别，已拦下这项推断。"
        : list(r.review?.blocked).includes("historical_amount") ? "历史金额容易被理解成个人承诺，已停止展示这份答复。"
        : list(r.review?.blocked).includes("personal_promise") ? "资料无法保证个人结果，已拦下承诺性表述。"
        : list(r.review?.blocked).includes("personal_eligibility_not_verified")
          ? "历史政策无法证明你符合申请条件，已拦下个人资格判断。"
          : "资料或引用未通过检查，已保留无法确认的提示。";
      add(pick("verify_answer","risk_review","finalize"),list(r.review?.blocked).includes("no_usable_excerpt") ?
          "说明资料不足" : "核对回答出处",text,"系统规则",[],ok ? "" : "warn");
    }
    const waiting = pick("await_confirmation");
    if (waiting.length) {
      const pending = r.status === "waiting_confirmation";
      add(pick("risk_review","await_confirmation","finalize"),"核对调查草稿",
          pending ? "草稿需你确认才能提交。等待你决定的时间不计入用时。" : "系统在提交前暂停，交由本人决定。","系统规则",[],pending ? "warn" : "");
    }
    // Match later write attempts by their own receipt IDs. Never attach a
    // successful retry to a failed attempt, or add tool time to a parent.
    for (const event of all.filter(e => ["confirmation_result","draft_pause","draft_resume"].includes(e.node))) {
      if (event.node!=="confirmation_result") {
        add([event],titleOf(event),event.node==="draft_pause" ? "保留原草稿，可以先问其他事项。有效期不变。"
          : "回到同一份草稿，是否提交仍由你决定。","本人操作");
        continue;
      }
      const ids = new Set(list(event.request_ids));
      const linked = tools.filter(t => list(t.request_ids).some(id => ids.has(id)));
      const cancelled = event.status === "cancelled";
      const success = event.status === "completed" && f.ticket;
      add([event], cancelled ? "按你的选择取消草稿" : success ? "按你的确认提交工单" : "核实提交结果",
          cancelled ? "未提交工单，未更改还款状态。" : success ? "已收到模拟工单编号，实际还款仍需核实。"
          : "暂时没有可靠的提交结果，请先核对原记录。","本人操作",linked.map(toolLine),
          cancelled || success ? "" : "warn");
    }
    return items;
  }

  function timing(r, items) {
    const total = r.metrics?.elapsed_ms;
    if (!timed(total) || total <= 0 || items.length < 2 || items.some(i=>!timed(i.ms))) return null;
    const longest = items.reduce((a,b)=>a.ms >= b.ms ? a : b);
    if (longest.ms > total || longest.ms < 1) return null;
    const share = longest.ms / total * 100;
    const purposes = longest.events.flatMap(e=>list(e.model_calls));
    const model = list(longest.calls || r.model_calls).find(c=>purposes.includes(c.purpose));
    let note = "各步用时不计排队和等待你确认的时间。";
    if (model?.model_load_ms > 0) note = "其中首次加载模型用时 " + duration(model.model_load_ms) + "，已计入本次处理。";
    else if (r.generator==="verified_context") note = "本轮解释 5 分钟内查到的结果。要了解最新变化，可以请助手再查一次。";
    else if (model?.purpose === "task_extraction" && longest.source === "rules_invalid_model_json")
      note = "AI 的建议未能使用，系统根据提问内容和规则确定查询范围。";
    else if (model?.purpose === "task_extraction" && (longest.generator === "deterministic_receipt" || longest.confirmation))
      note = "AI 协助理解问题，个人状态由模拟业务记录提供。";
    else if (model?.purpose === "policy_answer") note = "AI 负责组织答复，依据来自历史资料。";
    return {name:longest.title, share:Number(share.toFixed(1)), note};
  }
  function turnSummary(r) {
    const f = facts(r), i = r.intent || {};
    if (f.ticket) return ["已登记调查申请","模拟工单已有回执，还款情况仍待核实。"];
    if (r.status === "cancelled") return ["已取消草稿","没有提交工单。"];
    if (i.notice && i.personal_eligibility) return ["解释资格核实范围","个人资格需要另行核实。"];
    if (r.status === "waiting_confirmation") return [r.confirmation?.paused ? "暂存调查草稿" : "等你确认调查草稿","尚未提交工单。"];
    if (r.status === "clarification") {
      if (i.scope_reason === "payment_kind") return ["先问清困难的原因","月供有压力和还款未显示，需要分别处理。"];
      if (i.scope_reason === "missing_field") {
        if (i.missing?.includes("application_id")) return ["询问申请编号","你想了解进度，需要编号才能找到对应申请。"];
        if (i.missing?.includes("account_last4")) return ["询问账户后四位","要核对还款，只需要贷款账户的后四位。"];
      }
      return ["请你补充信息",clarification(r)];
    }
    if (f.failed) return ["上次查询未完成",failure(f.failed)];
    if (f.saved && f.pair) return ["对照两份记录","第 "+r.context_source.turn+" 轮和第 "+f.pair.turn+" 轮的结果无法证明两件事有因果关系。"];
    if (f.saved) return ["解释第 "+r.context_source.turn+" 轮的结果","沿用已核实的"+(f.app ? "申请资料" : "还款记录")+"，没有重复查询。"];
    if (f.app) return ["查询申请 " + f.app.application_id, f.progress + (f.docs.length ? "，当时列出" + f.docs.join("、") : "") + "。"];
    if (f.loan) return ["查询尾号 " + f.loan.account_last4 + " 的账户",f.payment + (r.offer_investigation ? "，先询问是否需要调查。" : "。")];
    if (f.cited.length) return ["根据历史政策回答","上次答复引用了 " + f.cited.length + " 段资料。"];
    if (i.update === "decline") return ["按你的选择停止","没有继续办理。"];
    return [status(r.status), "打开这轮的记录查看处理情况。"];
  }

  // Each older turn occupies one row. Its real steps remain available in the
  // breakdown. The current turn is shown in full, even when it is still running.
  function previousSteps(turns) {
    return turns.map((r,index) => {
      const [title,text] = turnSummary(r), rows = steps(r);
      return {title,text,turn:index+1,actor:"",tone:r.status==="failed" ? "bad" : "past",
        ms:timed(r.metrics?.elapsed_ms) ? r.metrics.elapsed_ms : null,
        events:rows.flatMap(x=>x.events),
        details:rows.map(x=>[x.title+" · "+x.actor,duration(x.ms)])};
    });
  }
  function totals(turns) {
    const sum = k => turns.length && turns.every(r=>timed(r.metrics?.[k]))
      ? turns.reduce((n,r)=>n+r.metrics[k],0) : null;
    return {elapsed_ms:sum("elapsed_ms"),model_calls:sum("model_calls"),tool_calls:sum("tool_calls")};
  }
  return {facts, steps, timing, duration, clarification, failure, status, getStage, titleOf, toolName,
    ticketNumber, previousSteps, totals, turnSummary};
})();
if (typeof module !== "undefined" && module.exports) module.exports = LoanStory;
