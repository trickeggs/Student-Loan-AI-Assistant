"use strict";

const DemoTrace = (() => {
  const hiddenKey = /^(?:reasoning(?:_content)?|chain_of_thought|rationale|analysis|private_reasoning|hidden_reasoning|private_thoughts?|reasoning_text|reasoning_summary|thoughts?|thinking|raw_model_output|raw_model_plan|raw_model_action|raw_output|scratchpad|retrieval_trace)$/i;
  const privateKey = /^(?:x[-_])?(?:(?:user|session|tenant|owner)[_-]?id|authorization|headers?|cookie|set-cookie|api[-_]?key|idempotency_key|confirmation_request_id|(?:access|refresh|id)[_-]?token|token|secret|password|payload_sha256|confirmation_id|account_number|account_id|email|phone|ssn)$/i;

  // Show synthetic references and the simulated last four digits, never credentials,
  // raw planner prose, or reasoning fields. Prompts may themselves be encoded JSON.
  function screenText(s) {
    return String(s ?? "")
      .replace(/<(think|analysis|reasoning|thought)\b[^>]*>[\s\S]*?(?:<\/\1>|$)/gi,"")
      .replace(/[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}/g,"[邮箱已隐藏]")
      .replace(/\b\d{3}-\d{2}-\d{4}\b/g,"[证件号已隐藏]")
      .replace(/\b(?:\d[ -]?){10,18}\d\b/g,"[号码已隐藏]")
      .replace(/\b(?:authorization|api[-_]?key|access_token|session_id|user_id|password)\s*[:=]\s*(?:Bearer\s+)?[^\s,;]+/gi,"[字段已隐藏]")
      .replace(/\b(?:Bearer\s+|sk-)[\w.+/=-]{6,}/gi,"[凭据已隐藏]");
  }
  function safeData(value) {
    if (typeof value === "string") {
      if (/^\s*[\[{]/.test(value)) {
        try { return JSON.stringify(safeData(JSON.parse(value))); } catch { /* ordinary text */ }
      }
      return screenText(value);
    }
    if (Array.isArray(value)) return value.map(safeData);
    if (!value || typeof value !== "object") return value;
    return Object.fromEntries(Object.entries(value).filter(([k]) => !hiddenKey.test(k))
      .map(([k,v]) => [k, privateKey.test(k) ? "••••" : safeData(v)]));

  }
  return {screenText, safeData};
})();
