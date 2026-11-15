
from playwright.sync_api import sync_playwright

URL = "https://tour.ibon.com.tw/"

def main():

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=False
        )

        page = browser.new_page()

        # 監聽網路請求
        def handle_request(request):
            url = request.url

            if any(word in url.lower() for word in [
                "api", "event", "activity",
                "ticket", "search"
            ]):
                print("\n[API REQUEST]")
                print(url)

        page.on("request", handle_request)

        # 監聽 API 回應
        def handle_response(response):
            url = response.url

            if any(word in url.lower() for word in [
                "api", "event", "activity",
                "ticket", "search"
            ]):
                print("\n[API RESPONSE]")
                print("Status:", response.status)
                print("URL:", url)

        page.on("response", handle_response)

        print("正在開啟 ibon...")

        page.goto(
            URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        # 等待 JavaScript 執行
        page.wait_for_timeout(10000)

        print("\n========== 網頁標題 ==========")
        print(page.title())

        print("\n========== 網頁文字 ==========")
        print(page.locator("body").inner_text()[:5000])

        print("\n========== 網頁連結 ==========")

        links = page.locator("a").all()

        for link in links[:100]:
            name = link.inner_text().strip()
            href = link.get_attribute("href")

            if name:
                print(name, "=>", href)

        input("\n按 Enter 關閉瀏覽器...")

        browser.close()


if __name__ == "__main__":
    main()
