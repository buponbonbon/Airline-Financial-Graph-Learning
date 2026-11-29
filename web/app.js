"use strict";
const isBpi = globalThis.CLOSE_SOURCE === "bpi";
const version = isBpi ? "public-bpi-v1" : "demo-synthetic-v1";
const key = "period-close-review-" + version;
const $ = (id) => document.getElementById(id);
const money = (x) =>
  new Intl.NumberFormat("vi-VN", { style: "currency", currency: "EUR" }).format(
    x / 100,
  );
const policies = {
  ai: isBpi ? "Điểm fine-tune BPI" : "Điểm AI mô phỏng",
  confidence: "Độ tin cậy thấp",
  money: "Rủi ro tiền",
};
function fixtures(set) {
  return globalThis.CLOSE_FIXTURES?.[set] || [];
}
function assignedPolicy(person, set) {
  const hash = [...person].reduce(
    (h, c) => (Math.imul(h, 31) + c.codePointAt(0)) >>> 0,
    0,
  );
  return ["ai", "confidence", "money"][((hash % 3) + "ABC".indexOf(set)) % 3];
}
function planPilot(person) {
  const n =
    [...person.toUpperCase()].reduce(
      (h, c) => (Math.imul(h, 31) + c.codePointAt(0)) >>> 0,
      0,
    ) % 36;
  const perms = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ];
  const order = perms[n % 6],
    assignment = perms[Math.floor(n / 6)];
  return order.map((b, i) => ({
    set: "ABC"[b],
    policy: ["ai", "confidence", "money"][assignment[i]],
  }));
}
function makeRound(person, set, policy, budget, blind, allocation) {
  return {
    version,
    id: globalThis.crypto?.randomUUID?.() || String(Date.now()),
    person,
    set,
    policy,
    budget,
    blind,
    allocation,
    queue: rank(fixtures(set), policy, budget),
    logs: [],
    since: Date.now(),
  };
}
function rank(rows, method, budget) {
  const risk = (r) =>
    method === "ai"
      ? r.ai
      : method === "money"
        ? Math.abs(r.amount) * (1 - r.confidence)
        : 1 - r.confidence;
  return [...rows]
    .sort((a, b) => risk(b) - risk(a) || a.id.localeCompare(b.id))
    .slice(0, budget)
    .map((r) => r.id);
}
function metrics(rows, logs) {
  const changes = new Map(),
    before = {},
    after = {};
  let correct = 0,
    reviewedValue = 0;
  for (const log of logs) changes.set(log.id, log);
  function move(bucket, amount, from, to) {
    bucket[from] = (bucket[from] || 0) - amount;
    bucket[to] = (bucket[to] || 0) + amount;
  }
  for (const r of rows) {
    const a = changes.get(r.id);
    let result = r.prediction;
    if (a) {
      reviewedValue += Math.abs(r.amount);
      if (a.month === r.truth) correct++;
      if (a.month) result = a.month;
    }
    move(before, r.amount, r.truth, r.prediction);
    move(after, r.amount, r.truth, result);
  }
  const deviation = (x) =>
    Object.values(x).reduce((a, b) => a + Math.abs(b), 0);
  return {
    correct,
    before: deviation(before),
    after: deviation(after),
    periods: after,
    auto: 1 - reviewedValue / rows.reduce((a, r) => a + Math.abs(r.amount), 0),
    open: logs.filter((a) => !a.month).length,
  };
}
if (typeof module !== "undefined")
  module.exports = { fixtures, rank, metrics, assignedPolicy, planPilot };
if (typeof document !== "undefined") {
  if (isBpi) {
    $("source-tag").textContent = "BPI 2019 · Bản thử";
    $("source-note").textContent =
      "Điểm số tính trước trên dữ liệu BPI đã ẩn danh. Nhãn tham chiếu là tháng tạo hóa đơn.";
    $("bpi-link").hidden = false;
  }
  $("ai-option").textContent = policies.ai;
  let state;
  try {
    state = JSON.parse(localStorage.getItem(key));
  } catch {}
  function save() {
    try {
      localStorage.setItem(key, JSON.stringify(state));
    } catch {
      $("notice").textContent =
        "Trình duyệt không lưu được phiên. Hãy tải CSV khi hoàn tất.";
    }
  }
  function render() {
    const complete = !!state && state.logs.length >= state.queue.length;
    const between = complete && state.pilot && state.pilot.round < 2;
    $("setup").hidden = !!state;
    $("workspace").hidden = !state || complete;
    $("between").hidden = !between;
    $("summary").hidden = !complete || !!between;
    if (!state) {
      $("results").textContent = "";
      return;
    }
    if (between) {
      $("completed").textContent = state.pilot.round + 1 + "/3";
      return;
    }
    const rows = fixtures(state.set),
      n = state.logs.length;
    if (complete) {
      if (state.pilot) {
        const html = [...state.pilot.previous, state]
          .map((r) => {
            const m = metrics(fixtures(r.set), r.logs);
            return (
              "<tr><td>" +
              r.set +
              "</td><td>" +
              policies[r.policy] +
              "</td><td>" +
              money(m.before) +
              "</td><td>" +
              money(m.after) +
              "</td><td>" +
              m.correct +
              " / " +
              r.budget +
              "</td><td>" +
              m.open +
              "</td><td>" +
              Math.round(m.auto * 100) +
              "%</td><td>" +
              Math.round(r.logs.reduce((t, e) => t + e.elapsedMs, 0) / 1000) +
              " giây</td></tr>"
            );
          })
          .join("");
        $("results").innerHTML =
          '<h2>Kết quả ba phiên</h2><div class="comparison"><table><thead><tr><th>Bộ</th><th>Hàng đợi</th><th>Sai lệch trước</th><th>Sai lệch sau</th><th>Ca đúng</th><th>Ca mở</th><th>Giá trị tự động</th><th>Thời gian</th></tr></thead><tbody>' +
          html +
          "</tbody></table></div><p>Các phiên dùng bộ tình huống khác nhau. CSV chứa mã bộ và thứ tự phiên để phân tích.</p>";
        return;
      }
      const m = metrics(rows, state.logs);
      $("results").innerHTML =
        "<h2>Kết quả phiên</h2><p>" +
        policies[state.policy] +
        " · Bộ " +
        state.set +
        " · " +
        n +
        ' lượt kiểm</p><div class="stats">' +
        [
          ["Sai lệch trước kiểm", money(m.before)],
          ["Sai lệch sau kiểm", money(m.after)],
          ["Ca xác nhận đúng", m.correct + " / " + n],
          ["Giá trị tự động", Math.round(m.auto * 100) + "%"],
          ["Ca để mở", m.open],
          [
            "Thời gian trôi qua",
            Math.round(state.logs.reduce((s, a) => s + a.elapsedMs, 0) / 1000) +
              " giây",
          ],
        ]
          .map(([k, v]) => "<div>" + k + "<strong>" + v + "</strong></div>")
          .join("") +
        "</div><h3>Sai lệch theo tháng sau kiểm</h3><ul>" +
        Object.entries(m.periods)
          .sort()
          .map(([k, v]) => "<li>" + k + " · " + money(v) + "</li>")
          .join("") +
        "</ul>";
      return;
    }
    const row = rows.find((r) => r.id === state.queue[n]);
    $("progress").textContent =
      (state.pilot ? "Phiên " + (state.pilot.round + 1) + "/3 · " : "") +
      n +
      "/" +
      state.queue.length +
      " lượt đã ghi" +
      (state.blind ? "" : " · " + policies[state.policy]);
    $("queue").innerHTML = state.queue
      .map(
        (id, i) =>
          '<li class="' +
          (i === n ? "active" : "") +
          '">' +
          id +
          (i < n ? " ✓" : "") +
          "</li>",
      )
      .join("");
    const explanation = {
      ai: isBpi
        ? "Xếp theo điểm rủi ro từ mô hình fine-tune."
        : "Xếp theo điểm rủi ro mô phỏng.",
      confidence: "Ưu tiên dự đoán kỳ kém tin cậy.",
      money: "Ưu tiên rủi ro theo giá trị tuyệt đối và độ tin cậy.",
    };
    const evidence = row.evidence
      .map(
        (e) =>
          "<li><strong>" +
          e.month +
          "</strong> · " +
          (e.count
            ? e.count + " ứng viên, chênh gần nhất " + e.gap + " ngày"
            : "Kỳ nhận, chưa có ứng viên cùng kỳ") +
          "</li>",
      )
      .join("");
    const alternatives = row.candidates.filter((m) => m !== row.prediction);
    const support =
      row.evidence.find((e) => e.month === row.prediction)?.count ?? 0;
    const evidenceNote = support
      ? "Nhật ký có " +
        support +
        " ứng viên trong kỳ đề xuất. Ứng viên là manh mối cần xem xét."
      : "Nhật ký chưa tìm thấy ứng viên trong kỳ đề xuất. Kỳ này vẫn được hệ thống đưa ra.";
    const options = alternatives
      .map((m) => '<option value="' + m + '">' + m + "</option>")
      .join("");
    $("case").innerHTML =
      '<p class="eyebrow">GIAO DỊCH ' +
      row.id +
      "</p><h2>" +
      money(row.amount) +
      "</h2>" +
      '<p class="goal">Chọn <strong>tháng tạo hóa đơn</strong> dựa trên bằng chứng hiển thị.</p>' +
      '<div class="proposal"><span>Kỳ hệ thống đề xuất</span><strong>' +
      row.prediction +
      "</strong>" +
      "<p>" +
      evidenceNote +
      "</p><details><summary>Xem điểm dự đoán</summary>" +
      "<p>Điểm " +
      Math.round(row.confidence * 100) +
      "%. Điểm này chưa xác nhận kỳ.</p></details></div>" +
      (state.blind ? "" : "<p>" + explanation[state.policy] + "</p>") +
      '<div class="receipt"><strong>Bằng chứng từ nhật ký mua hàng</strong>' +
      "<p>Tháng nhận hóa đơn <strong>" +
      row.receipt +
      "</strong>. Kỳ cần chọn là tháng tạo hóa đơn.</p>" +
      "<ul>" +
      evidence +
      "</ul><p>Một tháng có nhiều ứng viên hoặc ngày gần hơn vẫn cần căn cứ để xác nhận.</p></div>" +
      '<div class="actions review-actions"><button id="accept">Xác nhận ' +
      row.prediction +
      "</button>" +
      '<button id="open" class="secondary">Để mở · chưa đủ căn cứ</button></div>' +
      '<div class="change-period"><label for="month">Chọn tháng khác nếu bằng chứng ủng hộ</label>' +
      '<select id="month"><option value="">Chọn tháng ứng viên</option>' +
      options +
      "</select>" +
      '<button id="correct" class="secondary" disabled>Lưu tháng đã chọn</button></div>';
    $("month").addEventListener("change", () => {
      const month = $("month").value;
      $("correct").disabled = !alternatives.includes(month);
      $("correct").textContent = alternatives.includes(month)
        ? "Lưu " + month
        : "Lưu tháng đã chọn";
    });
    function record(action, month) {
      if (state.logs.length !== n) return;
      const now = Date.now();
      state.logs.push({
        id: row.id,
        action,
        month,
        startedAt: new Date(state.since).toISOString(),
        endedAt: new Date(now).toISOString(),
        elapsedMs: Math.max(0, now - state.since),
      });
      state.since = now;
      save();
      render();
    }
    $("accept").onclick = () => record("confirm", row.prediction);
    $("correct").onclick = () => {
      const month = $("month").value;
      if (alternatives.includes(month)) record("revise", month);
    };
    $("open").onclick = () => record("open", "");
  }
  $("setup").onsubmit = (e) => {
    e.preventDefault();
    const person = $("participant").value.trim();
    if (!person) return;
    const set = $("dataset").value,
      allocation = $("policy").value,
      budget = Number($("budget").value);
    const policy =
      allocation === "auto" ? assignedPolicy(person, set) : allocation;
    if (fixtures(set).length < budget) {
      $("notice").textContent = "Không tải được bộ tình huống.";
      return;
    }
    $("notice").textContent = "";
    if (!Number.isInteger(budget) || budget < 1 || budget > 12) return;
    if ($("mode").value === "pilot") {
      const plan = planPilot(person);
      const first = plan[0];
      state = makeRound(person, first.set, first.policy, budget, true, "pilot");
      state.pilot = { id: state.id, round: 0, plan, previous: [] };
    } else {
      state = makeRound(
        person,
        set,
        policy,
        budget,
        $("blind").checked,
        allocation,
      );
    }
    save();
    render();
  };
  function showSetupMode() {
    document.querySelectorAll(".single-control").forEach((el) => {
      el.hidden = $("mode").value === "pilot";
    });
  }
  $("mode").addEventListener("change", showSetupMode);
  showSetupMode();
  $("resume").onclick = () => {
    if (
      !state?.pilot ||
      state.pilot.round >= 2 ||
      state.logs.length !== state.queue.length
    )
      return;
    const { pilot, ...current } = state;
    const next = pilot.plan[pilot.round + 1];
    state = makeRound(
      current.person,
      next.set,
      next.policy,
      current.budget,
      true,
      "pilot",
    );
    state.pilot = {
      ...pilot,
      round: pilot.round + 1,
      previous: [...pilot.previous, current],
    };
    save();
    render();
  };
  $("again").onclick = () => {
    state = null;
    $("csv-fallback").hidden = true;
    $("csv-text").value = "";
    $("notice").textContent = "";
    save();
    render();
  };
  function buildCsv() {
    if (!state) return "";

    const rounds = state.pilot ? [...state.pilot.previous, state] : [state];
    const csv = (x) =>
      '"' +
      (typeof x === "string"
        ? x.replace(/^[=+@\-\t\r]/, "'$&")
        : String(x ?? "")
      ).replaceAll('"', '""') +
      '"';
    const columns = [
      "experiment_version",
      "pilot_id",
      "round",
      "session",
      "participant",
      "fixture",
      "policy",
      "allocation",
      "blind",
      "budget",
      "position",
      "case",
      "amount_cents",
      "currency",
      "prediction",
      "truth",
      "action",
      "review_month",
      "started_at",
      "ended_at",
      "elapsed_ms",
      "session_error_before",
      "session_error_after",
      "auto_value_share",
    ];
    const result = rounds.flatMap((round, j) => {
      const rows = fixtures(round.set),
        stats = metrics(rows, round.logs);
      return round.logs.map((a, i) => {
        const r = rows.find((v) => v.id === a.id);
        return [
          round.version,
          state.pilot?.id ?? "",
          j + 1,
          round.id,
          round.person,
          round.set,
          round.policy,
          round.allocation,
          round.blind,
          round.budget,
          i + 1,
          a.id,
          r.amount,
          "EUR",
          r.prediction,
          r.truth,
          a.action,
          a.month,
          a.startedAt,
          a.endedAt,
          a.elapsedMs,
          stats.before,
          stats.after,
          stats.auto,
        ];
      });
    });
    return [columns, ...result]
      .map((row) => row.map(csv).join(","))
      .join("\r\n");
  }
  function showCsv(text) {
    $("csv-text").value = text;
    $("csv-fallback").hidden = false;
  }
  $("export").onclick = () => {
    const text = buildCsv();
    if (!text) return;
    showCsv(text);
    $("notice").textContent =
      "Nếu tệp chưa xuất hiện, hãy dùng Sao chép CSV hoặc ô nội dung CSV.";
    try {
      const url = URL.createObjectURL(
        new Blob(["\ufeff" + text], { type: "text/csv;charset=utf-8" }),
      );
      const link = document.createElement("a");
      link.href = url;
      link.download = "doi-soat-" + state.id + ".csv";
      document.body.append(link);
      try {
        link.click();
      } finally {
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 30000);
      }
    } catch {
      $("notice").textContent =
        "Không mở được trình tải. Nội dung CSV đã hiện bên trên.";
    }
  };
  $("copy").onclick = async () => {
    const text = buildCsv();
    if (!text) return;
    showCsv(text);
    try {
      await navigator.clipboard.writeText(text);
      $("notice").textContent = "Đã sao chép CSV.";
    } catch {
      $("csv-text").focus();
      $("csv-text").select();
      $("notice").textContent =
        "Nội dung CSV đã được chọn. Dùng Ctrl+C hoặc ⌘+C để sao chép.";
    }
  };
  render();
}
