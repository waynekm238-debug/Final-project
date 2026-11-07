import requests
from bs4 import BeautifulSoup
from datetime import datetime

# PTT 八卦版
url = "https://www.ptt.cc/bbs/Gossiping/index.html"

headers = {
    "User-Agent": "Mozilla/5.0"
}

# PTT 需要 18 歲以上驗證 cookie
cookies = {
    "over18": "1"
}

# 今天日期
today = datetime.now().strftime("%m/%d")

session = requests.Session()
session.headers.update(headers)
session.cookies.update(cookies)

print(f"PTT 八卦版 {today} 的文章標題")
print("=" * 50)

while True:
    response = session.get(url, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    articles = soup.select("div.r-ent")

    # 如果這一頁沒有文章就停止
    if not articles:
        break

    stop = False

    for article in articles:
        date_element = article.select_one("div.date")
        title_element = article.select_one("div.title a")

        if not date_element or not title_element:
            continue

        date = date_element.get_text(strip=True)

        # 遇到今天以前的文章就停止
        if date != today:
            stop = True
            break

        # 印出文章標題
        print(title_element.get_text(strip=True))

    if stop:
        break

    # 找上一頁連結
    prev_button = soup.select_one("a.btn.wide:has(i.fa-arrow-circle-left)")

    if not prev_button:
        break

    url = "https://www.ptt.cc" + prev_button["href"]
