from flask import Flask, jsonify, request
from flask_cors import CORS
import random
import time

app = Flask(__name__)
CORS(app)

ticket_stock = 100

@app.route('/api/status', methods=['GET'])
def get_status():
    global ticket_stock
    return jsonify({
        "status": "success",
        "remaining_tickets": ticket_stock
    })

@app.route('/api/grab', methods=['POST'])
def grab_ticket():
    global ticket_stock
    
    data = request.json or {}
    is_bot = data.get('is_bot', False)
    
    if ticket_stock <= 0:
        return jsonify({
            "status": "fail",
            "message": "已售罄",
            "remaining_tickets": 0
        }), 400

    current_time = time.strftime("%H:%M:%S", time.localtime())

    if is_bot:
        ticket_stock -= 1
        return jsonify({
            "status": "success",
            "message": f"[{current_time}] 🤖 黃牛機器人搶票成功！",
            "remaining_tickets": ticket_stock
        })
    else:
        time.sleep(0.2)
        if random.random() < 0.01:
            ticket_stock -= 1
            return jsonify({
                "status": "success",
                "message": f"[{current_time}] 🎉 奇蹟！一般人搶票成功！",
                "remaining_tickets": ticket_stock
            })
        else:
            return jsonify({
                "status": "fail",
                "message": f"[{current_time}] ❌ 系統繁忙，流量過大請稍後再試...",
                "remaining_tickets": ticket_stock
            })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
