// 購票頁前端邏輯：多步驟流程 + 打後端 API
let ev = null, defenses = {}, capToken = null;
const V = ['event', 'select', 'captcha', 'wait', 'result'];

function go(v) {
  V.forEach(x => document.getElementById('v-' + x).style.display = (x === v ? 'block' : 'none'));
  if (v === 'captcha') prepConfirm();
}

// 載入虛構活動資訊
async function loadEvent() {
  ev = await (await fetch('/api/event')).json();
  document.getElementById('ev-title').textContent = ev.title;
  document.getElementById('ev-meta').innerHTML = `${ev.artist}｜${ev.date}｜${ev.venue}`;
  let t = '<tr><th>票區</th><th>票價</th></tr>';
  const zsel = document.getElementById('zone');
  ev.zones.forEach(z => {
    t += `<tr><td>${z.name}</td><td class="price">NT$ ${z.price}</td></tr>`;
    zsel.innerHTML += `<option>${z.name}</option>`;
  });
  document.getElementById('ev-zones').innerHTML = t;
}

// 監控：定時更新開賣狀態與剩餘票數
async function refresh() {
  const d = await (await fetch('/api/status')).json();
  defenses = d.defenses;
  document.getElementById('remain').textContent = d.remaining;
  document.getElementById('total').textContent = d.total;
  document.getElementById('clock').textContent = d.server_time;
  document.getElementById('saleState').textContent = d.sale_open ? '開賣中' : '尚未開賣';
  document.getElementById('dot').className = 'dot ' + (d.sale_open ? 'on' : 'off');
  document.getElementById('toBuy').disabled = !d.sale_open || d.remaining <= 0;
}

function prepConfirm() {
  const zone = document.getElementById('zone').value, qty = document.getElementById('qty').value;
  document.getElementById('confirm').textContent = `${ev.title}｜${zone}｜${qty} 張`;
  const need = defenses.captcha;
  document.getElementById('capBox').style.display = need ? 'block' : 'none';
  if (need) loadCaptcha();
}

async function loadCaptcha() {
  const d = await (await fetch('/api/captcha')).json();
  capToken = d.token;
  document.getElementById('cap').innerHTML = d.svg;
}

document.getElementById('toBuy').onclick = () => go('select');
document.getElementById('toNext').onclick = () => go('captcha');

document.getElementById('submit').onclick = async () => {
  go('wait');
  const body = {
    account: document.getElementById('account').value, client: 'human',
    zone: document.getElementById('zone').value, qty: document.getElementById('qty').value,
  };
  if (defenses.captcha) {
    body.captcha_token = capToken;
    body.captcha_answer = document.getElementById('capAns').value;
  }
  let d;
  try {
    d = await (await fetch('/api/purchase', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    })).json();
  } catch (e) {
    d = { ok: false, reason: '連線錯誤' };
  }
  setTimeout(() => {
    document.getElementById('resIcon').textContent = d.ok ? '✅' : '❌';
    document.getElementById('resIcon').className = 'big ' + (d.ok ? 'ok' : 'err');
    document.getElementById('resMsg').innerHTML = d.ok
      ? `搶票成功！訂單 #${d.order_no}<br>${d.zone} x${d.qty}`
      : d.reason;
    capToken = null;
    go('result');
    refresh();
  }, 700);
};

loadEvent();
refresh();
setInterval(refresh, 1000);
