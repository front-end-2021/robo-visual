# API & Khóa API (Keys)

> Mọi AI API đều hoạt động theo cùng một cách: gửi yêu cầu (request), nhận phản hồi (response). Chi tiết có thể thay đổi, nhưng mô hình chung thì không.


**Loại bài:** Thực hành xây dựng (Build)
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 0, Bài 01
**Thời gian:** ~30 phút

## Mục tiêu học tập

- Lưu trữ khóa API an toàn bằng biến môi trường và tệp `.env` 
- Thực hiện lệnh gọi LLM API bằng cả Anthropic Python SDK và HTTP thuần (raw HTTP) 
- So sánh định dạng yêu cầu/phản hồi giữa cách dùng SDK và HTTP thuần để phục vụ việc gỡ lỗi (debugging) 
- Nhận diện và xử lý các lỗi API phổ biến bao gồm lỗi xác thực và giới hạn tần suất (rate limits)

## Vấn đề đặt ra 

Bắt đầu từ Giai đoạn 11, bạn sẽ gọi các LLM API (Anthropic, OpenAI, Google). Trong Giai đoạn 13-16, bạn sẽ xây dựng các agent sử dụng những API này trong các vòng lặp. Bạn cần biết cách thức hoạt động của khóa API, cách lưu trữ chúng an toàn và cách thực hiện lệnh gọi API đầu tiên.

## Khái niệm

```mermaid
sequenceDiagram
    participant C as Your Code
    participant S as API Server
    C->>S: HTTP Request (with API key)
    S->>C: HTTP Response (JSON)
```

Mỗi lệnh gọi API đều có:
1. Một điểm cuối (endpoint / URL)
2. Một khóa API (xác thực)
3. Một nội dung yêu cầu (request body - thứ bạn muốn)
4. Một nội dung phản hồi (response body - thứ bạn nhận lại)

```figure
s0-secret-inject
```

## Thực hành xây dựng

### Bước 1: Lưu trữ khóa API an toàn

Không bao giờ đặt trực tiếp khóa API vào trong mã nguồn. Hãy sử dụng biến môi trường.

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."
```

Hoặc sử dụng tệp `.env` (nhớ thêm tệp này vào `.gitignore`):

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

### Bước 2: Lệnh gọi API đầu tiên (Python)

```python
import os

import anthropic

client = anthropic.Anthropic()

MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5")

response = client.messages.create(
    model=MODEL,
    max_tokens=256,
    messages=[{"role": "user", "content": "What is a neural network in one sentence?"}]
)

print(response.content[0].text)
```

Biến `LLM_MODEL` chọn ID mô hình của Anthropic, và giá trị mặc định là tên viết tắt (alias) không kèm ngày của Sonnet. Các nhà cung cấp khác (OpenAI, Google, v.v.) cũng tuân theo mô hình tương tự gồm một khóa và một ID mô hình, nhưng mỗi bên có SDK, điểm cuối và cấu trúc yêu cầu/phản hồi riêng.

### Bước 3: Lệnh gọi API đầu tiên (TypeScript)

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

const MODEL = process.env.LLM_MODEL ?? "claude-sonnet-5";

const response = await client.messages.create({
  model: MODEL,
  max_tokens: 256,
  messages: [{ role: "user", content: "What is a neural network in one sentence?" }],
});

console.log(response.content[0].text);
```

### Bước 4: HTTP thuần (không dùng SDK)

```python
import os
import urllib.request
import json

url = "https://api.anthropic.com/v1/messages"
headers = {
    "Content-Type": "application/json",
    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    "anthropic-version": "2023-06-01",
}
body = json.dumps({
    "model": os.environ.get("LLM_MODEL", "claude-sonnet-5"),
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is a neural network in one sentence?"}],
}).encode()

req = urllib.request.Request(url, data=body, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())
    print(result["content"][0]["text"])
```

Đây chính là những gì các SDK thực hiện ngầm bên dưới. Việc hiểu cách gọi HTTP thuần sẽ giúp ích rất nhiều khi bạn cần gỡ lỗi.

## Sử dụng

Đối với khóa học này:

| API | Khi nào bạn cần | Gói miễn phí |
|-----|-----------------|-----------|
| Anthropic (Claude) | Giai đoạn 11-16 (agents, tools) | Tặng $5 tín dụng khi đăng ký |
| OpenAI | Giai đoạn 11 (so sánh) | Tặng $5 tín dụng khi đăng ký |
| Hugging Face | Giai đoạn 4-10 (mô hình, bộ dữ liệu) | Free |

Bạn không cần thiết lập tất cả ngay bây giờ. Hãy cài đặt chúng khi bài học yêu cầu.

## Sản phẩm đầu ra (Ship It)

Bài học này tạo ra:
- `outputs/prompt-api-troubleshooter.md` - chẩn đoán các lỗi API phổ biến

## Bài tập

1. Lấy một khóa Anthropic API và thực hiện lệnh gọi API đầu tiên của bạn
2. Thử phiên bản HTTP thuần và so sánh định dạng phản hồi với phiên bản dùng SDK
3. Cố tình sử dụng sai khóa API và đọc thông báo lỗi

### Gợi ý

**Bài tập 1.** Tạo một khóa trong Anthropic Console, đưa nó vào biến `ANTHROPIC_API_KEY` như hướng dẫn trong bài học, và chạy tệp `code/first_api_call.py`. Lệnh gọi thành công khi script in ra câu trả lời của mô hình và không có lỗi.

**Bài tập 2.** Cả hai hàm trong `code/first_api_call.py` hiện chỉ in ra văn bản và số lượng token. Thêm `print(response)` vào hàm `call_with_sdk()` và `print(result)` vào hàm `call_raw_http()`, au đó chạy lại script để xem toàn bộ phản hồi của cả hai. So sánh tên các trường: dữ liệu JSON thuần cũng có các trường `content`, `usage`, và `stop_reason` giống như các thuộc tính đối tượng mà SDK chuyển đổi thành.

**Bài tập 3.** Đặt `ANTHROPIC_API_KEY` thành một giá trị giả trong một cửa sổ terminal duy nhất, sau đó chạy lại script. Tìm mã trạng thái HTTP (HTTP status code) và loại lỗi trong kết quả đầu ra; lỗi xác thực sẽ trả về mã trạng thái 401.

## Thuật ngữ chính

| Thuật ngữ | Cách mọi người hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| API key (Khóa API) | "Mật khẩu cho API" | Một chuỗi ký tự duy nhất giúp nhận diện tài khoản của bạn và cấp quyền cho các yêu cầu |
| Rate limit (Giới hạn tần suất) | "Họ đang bóp băng thông của tôi" | Số lượng yêu cầu tối đa mỗi phút/giờ nhằm ngăn chặn lạm dụng và đảm bảo sử dụng công bằng |
| Token | Một từ" (trong ngữ cảnh API) | Một đơn vị tính phí: token đầu vào và token đầu ra được đếm và tính phí riêng biệt |
| Streaming (Phát trực tuyến) | Phản hồi theo thời gian thực | Nhận phản hồi từng từ một thay vì phải chờ đợi toàn bộ câu trả lời hoàn tất |
