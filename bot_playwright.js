// bot_playwright.js
// 瀏覽器模擬版搶票機器人（Node + Playwright，JavaScript）
// --------------------------------------------------
// 跟 Requests 版的對照組：驅動「真實瀏覽器」走真人流程
//   開頁 → 等開賣（購票鈕變亮）→ 填帳號 → 點購票 → 讀結果
// 重點不是比 Requests 快，而是展示「瀏覽器模擬」的特性：
//   走真人流程、帶完整瀏覽器指紋，但慢、吃資源、很難大量並發。
//
// 重要：預設只打 127.0.0.1 的模擬網站，不可對任何真實售票平台使用。
//
// 安裝與執行（先確定 app.py 在跑、到 /admin 按開賣）：
//   npm install playwright
//   npx playwright install chromium
//   node bot_playwright.js              // 預設 5 個瀏覽器機器人
//   node bot_playwright.js --bots 10
//   node bot_playwright.js --headful    // 想看到瀏覽器視窗就加這個

const { chromium } = require('playwright');

// ---- 讀命令列參數 ----
const args = process.argv.slice(2);
function getArg(name, def) {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : def;
}
const URL = getArg('--url', 'http://127.0.0.1:5000');
const N_BOTS = parseInt(getArg('--bots', '5'), 10);
const HEADFUL = args.includes('--headful');

// ---- 單一瀏覽器機器人：走完整購票流程 ----
async function grab(context, account) {
  const page = await context.newPage();
  try {
    await page.goto(URL, { waitUntil: 'domcontentloaded' });

    // 1. 填帳號（活動頁）
    await page.fill('#account', account);

    // 2. 監控：等「立即購票」鈕變亮（頁面 JS 在開賣且有票時才解鎖）
    await page.waitForFunction(
      () => { const b = document.querySelector('#toBuy'); return b && !b.disabled; },
      { timeout: 60000 }
    );
    await page.click('#toBuy');                                   // 進入選區頁

    // 3. 選區域／張數（用預設即可），下一步
    await page.waitForSelector('#toNext', { state: 'visible' });
    await page.click('#toNext');                                  // 進入確認／驗證碼頁

    // 註：若伺服器開了驗證碼，這裡刻意不填答案（本專案不寫破解、也不從 DOM 偷答案），
    //     直接送出 → 會被擋，和 Requests 版一樣卡在驗證碼。

    // 4. 送出訂單
    await page.waitForSelector('#submit', { state: 'visible' });
    await page.click('#submit');

    // 5. 等結果頁出現並讀結果
    await page.waitForFunction(
      () => {
        const r = document.querySelector('#v-result');
        const m = document.querySelector('#resMsg');
        return r && r.style.display === 'block' && m && m.textContent.trim().length > 0;
      },
      { timeout: 15000 }
    );
    const icon = (await page.textContent('#resIcon')).trim();
    const msg = (await page.textContent('#resMsg')).trim().replace(/\s+/g, ' ');
    return icon === '✅' ? '搶到票' : `被擋：${msg}`;
  } catch (e) {
    return `逾時或錯誤（${e.message.split('\n')[0]}）`;
  } finally {
    await page.close();
  }
}

(async () => {
  console.log(`🌐 啟動 ${N_BOTS} 個瀏覽器機器人（Playwright）…`);
  const browser = await chromium.launch({ headless: !HEADFUL });

  const t0 = Date.now();
  // 每個機器人用獨立 context（等於獨立瀏覽器環境，各自的指紋/cookie）
  const tasks = [];
  for (let i = 1; i <= N_BOTS; i++) {
    const account = `bot_pw_${String(i).padStart(2, '0')}`;
    tasks.push(
      browser.newContext().then(ctx =>
        grab(ctx, account).then(r => ctx.close().then(() => r))
      )
    );
  }
  const results = await Promise.all(tasks);
  const dt = ((Date.now() - t0) / 1000).toFixed(2);
  await browser.close();

  // ---- 統計 ----
  const tally = {};
  for (const r of results) {
    const key = r.startsWith('搶到票') ? '搶到票' : r.startsWith('被擋') ? r : r;
    tally[key] = (tally[key] || 0) + 1;
  }
  console.log('\n' + '='.repeat(40));
  console.log(`瀏覽器機器人：${N_BOTS} 個，耗時 ${dt} 秒`);
  console.log('-'.repeat(40));
  for (const [k, v] of Object.entries(tally)) console.log(`  ${k}  ×${v}`);
  console.log('='.repeat(40));
  console.log('對照 Requests 版：注意瀏覽器版明顯慢很多、也很難開到幾十個。');
})();
