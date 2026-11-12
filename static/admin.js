// 控制台前端邏輯：切換防禦、開賣、重置、看統計
const DEF = [
  ['rate_limit', '流量限制'],
  ['queue', '排隊系統'],
  ['captcha', '驗證碼'],
  ['real_name', '實名制／限購'],
];
let cfg = { defenses: {} };

async function load() {
  cfg = await (await fetch('/api/config')).json();
  const box = document.getElementById('defBox');
  box.innerHTML = '';
  DEF.forEach(([k, name]) => {
    box.innerHTML += `<div class="row"><span>${name}</span>
      <input type="checkbox" ${cfg.defenses[k] ? 'checked' : ''} onchange="toggle('${k}',this.checked)"></div>`;
  });
  ['total_tickets', 'max_per_account', 'rate_limit_per_sec', 'queue_release_per_sec'].forEach(k => {
    document.getElementById(k).value = cfg[k];
  });
  stats();
}

function toggle(k, v) { cfg.defenses[k] = v; save(); }

async function save() {
  const body = { defenses: cfg.defenses };
  ['total_tickets', 'max_per_account', 'rate_limit_per_sec', 'queue_release_per_sec'].forEach(k => {
    body[k] = document.getElementById(k).value;
  });
  await fetch('/api/config', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
}

async function start() { await fetch('/admin/start', { method: 'POST' }); stats(); }
async function reset() { await fetch('/admin/reset', { method: 'POST' }); load(); }

async function stats() {
  const d = await (await fetch('/api/stats')).json();
  document.getElementById('sold').textContent = d.sold;
  document.getElementById('total').textContent = d.total;
  document.getElementById('humanBuy').textContent = d.success_by_type['真人'] || 0;
  document.getElementById('botBuy').textContent = d.success_by_type['機器人'] || 0;
  let t = '<tr><th>原因</th><th>次數</th></tr>';
  for (const k in d.blocked) t += `<tr><td>${k}</td><td>${d.blocked[k]}</td></tr>`;
  document.getElementById('blockTbl').innerHTML = t;
}

load();
setInterval(stats, 1000);
