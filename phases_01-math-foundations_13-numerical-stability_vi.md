# Tính ổn định số học (Numerical Stability)

> Số dấu phẩy động là một lớp trừu tượng bị rò rỉ (leaky abstraction). Nó sẽ cắn bạn trong lúc huấn luyện, và bạn sẽ không kịp nhận ra.

**Loại:** Xây dựng
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 01-04
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Cài đặt softmax và log-sum-exp ổn định về số học bằng thủ thuật trừ giá trị lớn nhất (max-subtraction trick)
- Nhận biết tràn trên (overflow), tràn dưới (underflow) và triệt tiêu thảm khốc (catastrophic cancellation) trong các phép tính số dấu phẩy động
- Kiểm tra gradient giải tích bằng gradient số, sử dụng sai phân trung tâm (centered finite differences)
- Giải thích vì sao bfloat16 được ưu tiên hơn float16 khi huấn luyện, và loss scaling ngăn gradient bị tràn dưới như thế nào

## Vấn đề

Mô hình của bạn huấn luyện suốt ba giờ, rồi loss trở thành NaN. Bạn thêm một câu lệnh print. Các logits vẫn ổn ở bước 9,000. Đến bước 9,001 chúng thành `inf`. Sang bước 9,002, mọi gradient đều là `nan` và quá trình huấn luyện coi như đã chết.

Hoặc: mô hình huấn luyện xong nhưng độ chính xác thấp hơn con số bài báo công bố 2%. Bạn kiểm tra mọi thứ. Kiến trúc khớp. Siêu tham số khớp. Dữ liệu khớp. Vấn đề là bài báo dùng float32 còn bạn dùng float16 mà không có co giãn (scaling) phù hợp. Sai số làm tròn tích lũy (ở cỡ 32 bit) đã lặng lẽ ăn mòn độ chính xác của bạn.

Hoặc: bạn tự cài đặt hàm loss cross-entropy từ đầu. Nó chạy tốt với logits nhỏ. Khi logits vượt quá 100, nó trả về `inf`. Softmax bị tràn trên vì `exp(100)` lớn hơn mức float32 có thể biểu diễn. Mọi framework học máy đều xử lý việc này bằng một thủ thuật hai dòng. Bạn đã không biết thủ thuật đó tồn tại.

Tính ổn định số học không phải là mối lo mang tính lý thuyết. Nó là khác biệt giữa một lần huấn luyện thành công và một lần âm thầm thất bại. Mọi lỗi học máy nghiêm trọng mà bạn sẽ phải gỡ, cuối cùng đều quy về số dấu phẩy động.

## Khái niệm

### IEEE 754: Máy tính lưu trữ số thực như thế nào

Máy tính lưu số thực dưới dạng giá trị dấu phẩy động theo chuẩn IEEE 754. Một số float gồm ba phần: bit dấu, số mũ (exponent) và phần định trị (mantissa, hay significand).

```
Bố cục float32 (tổng cộng 32 bit):
[1 bit dấu] [8 bit số mũ] [23 bit định trị]

Value = (-1)^sign * 2^(exponent - 127) * 1.mantissa
```

Phần định trị quyết định độ chính xác (có bao nhiêu chữ số có nghĩa). Số mũ quyết định miền giá trị (một số có thể lớn hoặc nhỏ đến mức nào).

```
Định dạng  Số bit Số mũ     Định trị  Số chữ số       Miền giá trị (xấp xỉ)
float64    64     11        52        ~15-16          +/- 1.8e308
float32    32     8         23        ~7-8            +/- 3.4e38
float16    16     5         10        ~3-4            +/- 65,504
bfloat16   16     8         7         ~2-3            +/- 3.4e38
```

float32 cho bạn độ chính xác khoảng 7 chữ số thập phân. Điều đó có nghĩa là nó phân biệt được 1.0000001 và 1.0000002, nhưng không phân biệt được 1.00000001 và 1.00000002. Sau 7 chữ số, mọi thứ chỉ còn là nhiễu làm tròn.

float16 cho bạn khoảng 3 chữ số. Số lớn nhất nó có thể biểu diễn là 65,504. Con số này nhỏ đến mức đáng lo ngại đối với học máy, nơi logits, gradient và giá trị kích hoạt thường xuyên vượt qua mức đó.

bfloat16 là lời giải của Google cho bài toán miền giá trị của float16. Nó có số mũ 8 bit giống float32 (cùng miền giá trị, tới 3.4e38) nhưng chỉ có 7 bit định trị (độ chính xác thấp hơn float16). Khi huấn luyện mạng nơ-ron, miền giá trị quan trọng hơn độ chính xác, nên bfloat16 thường thắng thế.

### Vì sao 0.1 + 0.2 != 0.3

Số 0.1 không thể biểu diễn chính xác trong số dấu phẩy động nhị phân. Trong cơ số 2, nó là một phân số tuần hoàn:

```
0.1 trong nhị phân = 0.0001100110011001100110011... (lặp vô hạn)
```

Float32 cắt bớt biểu diễn này xuống 23 bit định trị. Giá trị được lưu xấp xỉ là 0.100000001490116. Tương tự, 0.2 được lưu xấp xỉ là 0.200000002980232. Tổng của chúng là 0.300000004470348, chứ không phải 0.3.

```
Trong Python:
>>> 0.1 + 0.2
0.30000000000000004

>>> 0.1 + 0.2 == 0.3
False
```

Điều này quan trọng với học máy vì:

1. So sánh loss như `if loss < threshold` có thể cho kết quả sai
2. Cộng dồn nhiều giá trị nhỏ (cập nhật gradient qua hàng nghìn bước) sẽ trôi dần khỏi tổng thực
3. Các bài kiểm tra checksum và khả năng tái lập sẽ thất bại nếu bạn so sánh số thực bằng `==`

Cách khắc phục: không bao giờ so sánh số thực bằng `==`. Hãy dùng `abs(a - b) < epsilon` hoặc `math.isclose()`.

### Triệt tiêu thảm khốc (Catastrophic Cancellation)

Khi bạn trừ hai số dấu phẩy động gần bằng nhau, các chữ số có nghĩa triệt tiêu lẫn nhau, và phần còn lại là nhiễu làm tròn bị đẩy lên thành các chữ số đầu tiên.

```
a = 1.0000001    (được lưu thành 1.00000011920929 trong float32)
b = 1.0000000    (được lưu thành 1.00000000000000 trong float32)

Hiệu thực sự:     0.0000001
Kết quả tính:     0.00000011920929

Sai số tương đối: 19.2%
```

Đó là sai số tương đối 19% chỉ từ một phép trừ. Trong học máy, điều này xảy ra khi bạn:

- Tính phương sai của dữ liệu có trung bình lớn: $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ khi $\mathbb{E}[x]$ lớn
- Trừ các log-xác suất gần bằng nhau
- Tính gradient bằng sai phân hữu hạn với epsilon quá nhỏ

Cách khắc phục: sắp xếp lại công thức để tránh trừ các số lớn gần bằng nhau. Với phương sai, dùng thuật toán Welford hoặc trừ trung bình để căn giữa dữ liệu trước. Với log-xác suất, hãy làm việc trong không gian log xuyên suốt.

### Tràn trên và tràn dưới (Overflow and Underflow)

Tràn trên (overflow) xảy ra khi kết quả quá lớn để biểu diễn. Tràn dưới (underflow) xảy ra khi kết quả quá nhỏ (gần 0 hơn số dương nhỏ nhất có thể biểu diễn).

```
Giới hạn của float32:
  Lớn nhất:  3.4028235e+38
  Dương nhỏ nhất (chuẩn hóa): 1.175e-38
  Dương nhỏ nhất (dạng denorm): 1.401e-45
  Tràn trên:  mọi giá trị > 3.4e38 trở thành inf
  Tràn dưới: mọi giá trị < 1.4e-45 trở thành 0.0
```

Hàm `exp()` là nguồn gây tràn trên chính trong học máy:

```
exp(88.7)  = 3.40e+38   (vừa khít trong float32)
exp(89.0)  = inf         (tràn trên)
exp(-87.3) = 1.18e-38   (vừa trên ngưỡng tràn dưới)
exp(-104)  = 0.0         (tràn dưới về 0)
```

Hàm `log()` đi theo hướng ngược lại:

```
log(0.0)   = -inf
log(-1.0)  = nan
log(1e-45) = -103.3      (ổn)
log(1e-46) = -inf        (đầu vào bị tràn dưới về 0, rồi log(0) = -inf)
```

Trong học máy, `exp()` xuất hiện trong softmax, sigmoid và các phép tính xác suất. `log()` xuất hiện trong cross-entropy, log-likelihood và KL divergence. Tổ hợp `log(exp(x))` là một bãi mìn nếu không có các thủ thuật phù hợp.

### Thủ thuật Log-Sum-Exp

Tính trực tiếp `log(sum(exp(x_i)))` rất nguy hiểm về mặt số học. Nếu có bất kỳ `x_i` nào lớn, `exp(x_i)` sẽ tràn trên. Nếu tất cả `x_i` đều rất âm, mọi `exp(x_i)` sẽ tràn dưới về 0 và `log(0)` là `-inf`.

Thủ thuật: trừ giá trị lớn nhất trước khi lấy mũ.

```math
\log\left(\sum_i \exp(x_i)\right) = \max(x) + \log\left(\sum_i \exp(x_i - \max(x))\right)
```

Vì sao cách này hiệu quả: sau khi trừ `max(x)`, số mũ lớn nhất là `exp(0) = 1`. Không thể tràn trên. Ít nhất một số hạng trong tổng bằng 1, nên tổng ít nhất bằng 1, và `log(1) = 0`. Không thể xảy ra tràn dưới dẫn tới `-inf`.

Chứng minh:

```math
\begin{aligned}
& \log\left(\sum_i \exp(x_i)\right) \\
&= \log\left(\sum_i \exp(x_i - c + c)\right) && \text{(cộng và trừ } c\text{)} \\
&= \log\left(\sum_i \exp(x_i - c) \cdot \exp(c)\right) && (\exp(a+b) = \exp(a) \cdot \exp(b)) \\
&= \log\left(\exp(c) \cdot \sum_i \exp(x_i - c)\right) && \text{(đưa } \exp(c)\text{ ra ngoài)} \\
&= c + \log\left(\sum_i \exp(x_i - c)\right) && (\log(a \cdot b) = \log(a) + \log(b))
\end{aligned}
```

Đặt `c = max(x)` thì tràn trên được loại bỏ.

Thủ thuật này xuất hiện khắp nơi trong học máy:
- Chuẩn hóa softmax
- Tính loss cross-entropy
- Cộng dồn log-xác suất trong các mô hình chuỗi
- Mô hình hỗn hợp Gaussian
- Suy diễn biến phân (variational inference)

### Vì sao softmax cần thủ thuật trừ giá trị lớn nhất

Softmax chuyển logits thành xác suất:

```math
\mathop{\mathrm{softmax}}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}
```

Nếu không có thủ thuật, logits [100, 101, 102] gây tràn:

```
exp(100) = 2.69e43
exp(101) = 7.31e43
exp(102) = 1.99e44
sum      = 2.99e44

2.69e43 > 3.4e38, giới hạn lớn nhất của float32, nên mọi số hạng đều tràn.
exp(88.7) đã chạm giới hạn của float32.
exp(100) = inf trong float32.
```

Với thủ thuật, trừ max(x) = 102:

```
exp(100 - 102) = exp(-2) = 0.135
exp(101 - 102) = exp(-1) = 0.368
exp(102 - 102) = exp(0)  = 1.000
sum = 1.503

softmax = [0.090, 0.245, 0.665]
```

Các xác suất giống hệt nhau. Phép tính an toàn. Đây không phải là một cách tối ưu hóa. Đây là yêu cầu bắt buộc để đảm bảo tính đúng đắn.

### NaN và Inf: Phát hiện và phòng tránh

`nan` (Not a Number) và `inf` (vô cực) lan truyền như virus qua quá trình tính toán. Một `nan` trong một bản cập nhật gradient sẽ làm trọng số thành `nan`, và điều đó khiến mọi đầu ra về sau cũng thành `nan`. Huấn luyện chết chỉ trong một bước.

`inf` xuất hiện khi:
- `exp()` của một số dương lớn
- Chia cho 0: `1.0 / 0.0`
- Tràn trên `float32` khi cộng dồn

`nan` xuất hiện khi:
- `0.0 / 0.0`
- `inf - inf`
- `inf * 0`
- `sqrt()` của một số âm
- `log()` của một số âm
- Mọi phép tính có chứa một `nan` sẵn có

Phát hiện:

```python
import math

math.isnan(x)       # True nếu x là nan
math.isinf(x)       # True nếu x là +inf hoặc -inf
math.isfinite(x)    # True nếu x không phải nan và cũng không phải inf
```

Các chiến lược phòng tránh:

1. Giới hạn (clamp) đầu vào của `exp()`: `exp(clamp(x, -80, 80))`
2. Cộng epsilon vào mẫu số: `x / (y + 1e-8)`
3. Cộng epsilon bên trong `log()`: `log(x + 1e-8)`
4. Dùng các cài đặt ổn định (log-sum-exp, softmax ổn định)
5. Cắt gradient (gradient clipping) để ngăn trọng số bùng nổ
6. Kiểm tra `nan`/`inf` sau mỗi lần lan truyền xuôi khi gỡ lỗi

### Kiểm tra gradient bằng số (Numerical Gradient Checking)

Gradient giải tích (từ lan truyền ngược) có thể chứa lỗi. Kiểm tra gradient bằng số xác minh chúng bằng cách tính gradient theo sai phân hữu hạn.

Công thức sai phân trung tâm:

```math
\frac{df}{dx} \approx \frac{f(x + h) - f(x - h)}{2h}
```

Công thức này chính xác ở bậc $O(h^2)$, tốt hơn nhiều so với sai phân tiến $(f(x+h) - f(x)) / h$ chỉ đạt $O(h)$.

Chọn $h$: quá lớn thì xấp xỉ sai. Quá nhỏ thì triệt tiêu thảm khốc sẽ phá hủy kết quả. Thông thường `h = 1e-5` đến `1e-7`.

Cách kiểm tra: tính sai khác tương đối giữa gradient giải tích và gradient số.

```math
\text{relative\_error} = \frac{\lvert \text{grad}_{\text{analytical}} - \text{grad}_{\text{numerical}} \rvert}{\max(\lvert \text{grad}_{\text{analytical}} \rvert, \lvert \text{grad}_{\text{numerical}} \rvert, 10^{-8})}
```

Quy tắc kinh nghiệm:
- relative_error < 1e-7: hoàn hảo, gradient đúng
- relative_error < 1e-5: chấp nhận được, nhiều khả năng đúng
- relative_error > 1e-3: có gì đó sai
- relative_error > 1: gradient hoàn toàn sai

Luôn kiểm tra gradient khi cài đặt một lớp mới hoặc một hàm loss mới. PyTorch cung cấp `torch.autograd.gradcheck()` cho việc này.

### Huấn luyện hỗn hợp độ chính xác (Mixed Precision Training)

GPU hiện đại có phần cứng chuyên dụng (Tensor Cores) tính phép nhân ma trận float16 nhanh hơn float32 từ 2-8 lần. Huấn luyện mixed precision khai thác điều này:

```
1. Giữ một bản sao chính float32 của trọng số
2. Lan truyền xuôi bằng float16 (nhanh)
3. Tính loss bằng float32 (ngăn tràn)
4. Lan truyền ngược bằng float16 (nhanh)
5. Chuyển gradient về float32
6. Cập nhật trọng số chính float32
```

Vấn đề của huấn luyện thuần float16: gradient thường rất nhỏ (1e-8 hoặc nhỏ hơn). Float16 làm tràn dưới mọi giá trị nhỏ hơn khoảng 6e-8 thành 0. Mô hình ngừng học vì mọi bản cập nhật gradient đều bằng 0.

Cách khắc phục là loss scaling:

```
1. Nhân loss với một hệ số tỉ lệ lớn (ví dụ 1024)
2. Lan truyền ngược tính gradient của (loss * 1024)
3. Mọi gradient đều lớn gấp 1024 lần (được đẩy lên trên ngưỡng tràn dưới của float16)
4. Chia gradient cho 1024 trước khi cập nhật trọng số
5. Kết quả thực: cùng một bản cập nhật, nhưng không bị tràn dưới
```

Loss scaling động tự điều chỉnh hệ số tỉ lệ. Bắt đầu với một giá trị lớn (65536). Nếu gradient tràn trên thành `inf`, giảm một nửa. Nếu qua $N$ bước mà không tràn, nhân đôi nó.

### bfloat16 so với float16: vì sao bfloat16 thắng khi huấn luyện

```
float16:   [1 dấu] [5 số mũ]  [10 định trị]
bfloat16:  [1 dấu] [8 số mũ]  [7 định trị]
```

float16 có độ chính xác cao hơn (10 bit định trị so với 7) nhưng miền giá trị hạn chế (tối đa khoảng 65,504). bfloat16 có độ chính xác thấp hơn nhưng cùng miền giá trị với float32 (tối đa khoảng 3.4e38).

Khi huấn luyện mạng nơ-ron:

- Giá trị kích hoạt và logits thường xuyên vượt quá 65,504 khi huấn luyện có đột biến. float16 bị tràn; bfloat16 xử lý được.
- Loss scaling là bắt buộc với float16 nhưng thường không cần với bfloat16, vì miền giá trị của nó bao phủ toàn bộ phổ độ lớn của gradient.
- bfloat16 về cơ bản là float32 bị cắt bớt: bỏ 16 bit thấp của phần định trị. Việc chuyển đổi rất đơn giản và không mất mát ở phần số mũ.

float16 được ưu tiên cho suy luận (inference) khi các giá trị bị chặn và độ chính xác quan trọng hơn. bfloat16 được ưu tiên cho huấn luyện khi miền giá trị quan trọng hơn. Đó là lý do TPU và GPU NVIDIA hiện đại (A100, H100) có hỗ trợ bfloat16 gốc.

### Cắt gradient (Gradient Clipping)

Gradient bùng nổ (exploding gradients) xảy ra khi gradient tăng theo cấp số nhân qua nhiều lớp (phổ biến trong RNN, mạng sâu và transformer). Chỉ một gradient lớn cũng có thể làm hỏng toàn bộ trọng số chỉ trong một bước.

Có hai kiểu cắt:

**Cắt theo giá trị (clip by value):** giới hạn (clamp) từng phần tử gradient một cách độc lập.

```
grad = clamp(grad, -max_val, max_val)
```

Đơn giản nhưng có thể làm thay đổi hướng của vectơ gradient.

**Cắt theo chuẩn (clip by norm):** co giãn toàn bộ vectơ gradient sao cho chuẩn của nó không vượt quá một ngưỡng.

```
if ||grad|| > max_norm:
    grad = grad * (max_norm / ||grad||)
```

Giữ nguyên hướng của gradient. Đây chính là việc `torch.nn.utils.clip_grad_norm_()` làm. Đây là lựa chọn tiêu chuẩn.

Giá trị thường dùng: `max_norm=1.0` cho transformer, `max_norm=0.5` cho RL, `max_norm=5.0` cho các mạng đơn giản hơn.

Cắt gradient không phải là một thủ thuật tạm bợ. Đó là một cơ chế an toàn. Nếu không có nó, một batch ngoại lai cũng có thể tạo ra gradient đủ lớn để phá hỏng nhiều tuần huấn luyện.

### Lớp chuẩn hóa như bộ ổn định số học

Batch normalization, layer normalization và RMS normalization thường được trình bày như những bộ điều chuẩn (regularizer) giúp quá trình huấn luyện hội tụ. Chúng cũng là các bộ ổn định số học.

Nếu không có chuẩn hóa, các giá trị kích hoạt có thể tăng hoặc giảm theo cấp số nhân qua các lớp:

```
Lớp 1: giá trị trong [0, 1]
Lớp 5: giá trị trong [0, 100]
Lớp 10: giá trị trong [0, 10,000]
Lớp 50: giá trị trong [0, inf]
```

Chuẩn hóa căn giữa lại và co giãn lại các giá trị kích hoạt ở mọi lớp:

```math
\mathop{\mathrm{LayerNorm}}(x) = \frac{x - \mathop{\mathrm{mean}}(x)}{\mathop{\mathrm{std}}(x) + \epsilon} \cdot \gamma + \beta
```

`epsilon` (thường là 1e-5) ngăn chia cho 0 khi mọi giá trị kích hoạt đều giống nhau. Các tham số học được `gamma` và `beta` cho phép mạng khôi phục bất kỳ tỉ lệ nào mà nó cần.

Điều này giữ các giá trị trong một miền an toàn về số học xuyên suốt mạng, ngăn cả tràn trên trong lan truyền xuôi lẫn gradient bùng nổ trong lan truyền ngược.

### Các lỗi số học thường gặp trong học máy

**Lỗi: Loss thành NaN sau vài epoch.**
Nguyên nhân: logits tăng quá lớn, softmax bị tràn. Hoặc learning rate quá cao làm trọng số phân kỳ.
Cách sửa: dùng softmax ổn định (trừ giá trị lớn nhất), giảm learning rate, thêm cắt gradient.

**Lỗi: Loss bị kẹt ở log(num_classes).**
Nguyên nhân: đầu ra mô hình gần như là phân phối xác suất đều. Thường có nghĩa là gradient đang biến mất hoặc mô hình hoàn toàn không học.
Cách sửa: kiểm tra nhãn dữ liệu có đúng không, xác minh hàm loss, kiểm tra ReLU chết (dead ReLU).

**Lỗi: Độ chính xác trên tập validation thấp hơn kỳ vọng 1-3%.**
Nguyên nhân: dùng mixed precision mà không có loss scaling đúng cách. Gradient tràn dưới âm thầm đưa các cập nhật nhỏ về 0.
Cách sửa: bật loss scaling động, hoặc chuyển sang bfloat16.

**Lỗi: Chuẩn gradient bằng 0.0 ở một số lớp.**
Nguyên nhân: các nơ-ron ReLU chết (mọi đầu vào đều âm), hoặc float16 tràn dưới.
Cách sửa: dùng LeakyReLU hoặc GELU, dùng co giãn gradient, kiểm tra khởi tạo trọng số.

**Lỗi: Mô hình chạy tốt trên GPU này nhưng cho kết quả khác trên GPU kia.**
Nguyên nhân: thứ tự cộng dồn số dấu phẩy động không có tính xác định. Các phép rút gọn song song trên GPU cộng theo thứ tự khác nhau trên phần cứng khác nhau, và phép cộng số dấu phẩy động không có tính kết hợp.
Cách sửa: chấp nhận sai khác nhỏ (1e-6), hoặc đặt `torch.use_deterministic_algorithms(True)` và chấp nhận bị chậm đi.

**Lỗi: `exp()` trả về `inf` trong quá trình tính loss.**
Nguyên nhân: logits thô được truyền vào `exp()` mà không dùng thủ thuật trừ giá trị lớn nhất.
Cách sửa: dùng `torch.nn.functional.log_softmax()`, hàm này cài đặt log-sum-exp ở bên trong.

**Lỗi: Huấn luyện phân kỳ sau khi chuyển từ float32 sang float16.**
Nguyên nhân: float16 không biểu diễn được độ lớn gradient dưới 6e-8 hoặc giá trị kích hoạt trên 65,504.
Cách sửa: dùng mixed precision với loss scaling (AMP), hoặc dùng bfloat16 thay thế.

```figure
logsumexp-stability
```

## Xây dựng

### Bước 1: Minh họa giới hạn độ chính xác của số dấu phẩy động

```python
print("=== Floating Point Precision ===")
print(f"0.1 + 0.2 = {0.1 + 0.2}")
print(f"0.1 + 0.2 == 0.3? {0.1 + 0.2 == 0.3}")
print(f"Difference: {(0.1 + 0.2) - 0.3:.2e}")
```

### Bước 2: Cài đặt softmax thô so với softmax ổn định

```python
import math

def softmax_naive(logits):
    exps = [math.exp(z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def softmax_stable(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

safe_logits = [2.0, 1.0, 0.1]
print(f"Naive:  {softmax_naive(safe_logits)}")
print(f"Stable: {softmax_stable(safe_logits)}")

dangerous_logits = [100.0, 101.0, 102.0]
print(f"Stable: {softmax_stable(dangerous_logits)}")
# softmax_naive(dangerous_logits) sẽ trả về [nan, nan, nan]
```

### Bước 3: Cài đặt log-sum-exp ổn định

```python
def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    c = max(values)
    return c + math.log(sum(math.exp(v - c) for v in values))

safe = [1.0, 2.0, 3.0]
print(f"Naive:  {logsumexp_naive(safe):.6f}")
print(f"Stable: {logsumexp_stable(safe):.6f}")

large = [500.0, 501.0, 502.0]
print(f"Stable: {logsumexp_stable(large):.6f}")
# logsumexp_naive(large) trả về inf
```

### Bước 4: Cài đặt cross-entropy ổn định

```python
def cross_entropy_naive(true_class, logits):
    probs = softmax_naive(logits)
    return -math.log(probs[true_class])

def cross_entropy_stable(true_class, logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = math.log(sum(math.exp(s) for s in shifted))
    log_prob = shifted[true_class] - log_sum_exp
    return -log_prob

logits = [2.0, 5.0, 1.0]
true_class = 1
print(f"Naive:  {cross_entropy_naive(true_class, logits):.6f}")
print(f"Stable: {cross_entropy_stable(true_class, logits):.6f}")
```

### Bước 5: Kiểm tra gradient

```python
def numerical_gradient(f, x, h=1e-5):
    grad = []
    for i in range(len(x)):
        x_plus = x[:]
        x_minus = x[:]
        x_plus[i] += h
        x_minus[i] -= h
        grad.append((f(x_plus) - f(x_minus)) / (2 * h))
    return grad

def check_gradient(analytical, numerical, tolerance=1e-5):
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        denom = max(abs(a), abs(n), 1e-8)
        rel_error = abs(a - n) / denom
        status = "OK" if rel_error < tolerance else "FAIL"
        print(f"  param {i}: analytical={a:.8f} numerical={n:.8f} "
              f"rel_error={rel_error:.2e} [{status}]")

def f(params):
    x, y = params
    return x**2 + 3*x*y + y**3

def f_grad(params):
    x, y = params
    return [2*x + 3*y, 3*x + 3*y**2]

point = [2.0, 1.0]
analytical = f_grad(point)
numerical = numerical_gradient(f, point)
check_gradient(analytical, numerical)
```

## Sử dụng

### Mô phỏng mixed precision

```python
import struct

def float32_to_float16_round(x):
    packed = struct.pack('f', x)
    f32 = struct.unpack('f', packed)[0]
    packed16 = struct.pack('e', f32)
    return struct.unpack('e', packed16)[0]

def simulate_bfloat16(x):
    packed = struct.pack('f', x)
    as_int = int.from_bytes(packed, 'little')
    truncated = as_int & 0xFFFF0000
    repacked = truncated.to_bytes(4, 'little')
    return struct.unpack('f', repacked)[0]
```

### Cắt gradient

```python
def clip_by_norm(gradients, max_norm):
    total_norm = math.sqrt(sum(g**2 for g in gradients))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        return [g * scale for g in gradients]
    return gradients

grads = [10.0, 20.0, 30.0]
clipped = clip_by_norm(grads, max_norm=5.0)
print(f"Original norm: {math.sqrt(sum(g**2 for g in grads)):.2f}")
print(f"Clipped norm:  {math.sqrt(sum(g**2 for g in clipped)):.2f}")
print(f"Direction preserved: {[c/clipped[0] for c in clipped]} == {[g/grads[0] for g in grads]}")
```

### Phát hiện NaN/Inf

```python
def check_tensor(name, values):
    has_nan = any(math.isnan(v) for v in values)
    has_inf = any(math.isinf(v) for v in values)
    if has_nan or has_inf:
        print(f"WARNING {name}: nan={has_nan} inf={has_inf}")
        return False
    return True

check_tensor("good", [1.0, 2.0, 3.0])
check_tensor("bad",  [1.0, float('nan'), 3.0])
check_tensor("ugly", [1.0, float('inf'), 3.0])
```

Xem `code/numerical.py` để có các cài đặt đầy đủ với mọi trường hợp biên được minh họa. File `code/numerical.ts` là bản port sang TypeScript với cùng các hàm và bản demo.

## Triển khai

Bài học này tạo ra:
- `code/numerical.py` gồm softmax ổn định, log-sum-exp, cross-entropy, kiểm tra gradient và mô phỏng mixed precision
- `outputs/prompt-numerical-debugger.md` để chẩn đoán NaN/Inf và các vấn đề số học trong huấn luyện

Các cài đặt ổn định này sẽ xuất hiện lại ở Giai đoạn 3 khi xây dựng vòng lặp huấn luyện, và ở Giai đoạn 4 khi cài đặt cơ chế attention.

## Bài tập

1. **Triệt tiêu thảm khốc.** Tính phương sai của [1000000.0, 1000001.0, 1000002.0] bằng công thức thô $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ trong float32. Sau đó tính bằng thuật toán trực tuyến Welford. So sánh sai số với phương sai thực (0.6667).

2. **Săn độ chính xác.** Tìm giá trị float32 dương nhỏ nhất `x` sao cho `1.0 + x == 1.0` trong Python. Đây chính là epsilon máy (machine epsilon). Kiểm tra xem nó có khớp với `numpy.finfo(numpy.float32).eps` không.

3. **Các trường hợp biên của log-sum-exp.** Kiểm thử hàm `logsumexp_stable` với: (a) tất cả giá trị bằng nhau, (b) một giá trị lớn hơn hẳn các giá trị còn lại, (c) tất cả giá trị rất âm (-1000). Kiểm tra xem nó cho kết quả đúng ở những chỗ mà phiên bản thô bị lỗi.

4. **Kiểm tra gradient cho một lớp mạng nơ-ron.** Cài đặt một lớp tuyến tính đơn `y = Wx + b` và lan truyền ngược giải tích của nó. Dùng `numerical_gradient` để kiểm tra tính đúng đắn với ma trận trọng số kích thước 3x2.

5. **Thí nghiệm loss scaling.** Mô phỏng huấn luyện với float16: tạo các gradient ngẫu nhiên trong khoảng [1e-9, 1e-3], chuyển sang float16 và đo tỉ lệ phần tử trở thành 0. Sau đó áp dụng loss scaling (nhân với 1024), chuyển sang float16, đưa về tỉ lệ cũ và đo lại tỉ lệ phần tử 0.

### Gợi ý

**Bài tập 1.** Chuyển ba giá trị sang `np.float32` trước khi bình phương, rồi gọi `variance_naive` và `welford_variance`. Một giá trị gần $10^{12}$ trong float32 có khoảng cách giữa các số biểu diễn lớn hơn 1 rất nhiều, nên hãy kỳ vọng kết quả thô sẽ xa 0.6667 còn kết quả Welford thì gần.

**Bài tập 2.** Bắt đầu với `x = np.float32(1.0)` và chia đôi nó trong khi `np.float32(1.0) + x != np.float32(1.0)`. Giữ mọi giá trị ở float32, rồi so sánh giá trị cuối cùng vẫn làm thay đổi tổng với `numpy.finfo(numpy.float32).eps`, tức là $2^{-23}$.

**Bài tập 3.** Hãy dự đoán từng kết quả trước. Với $n$ giá trị bằng nhau $c$, kết quả là $c + \ln n$. Với một giá trị lớn, kết quả gần bằng giá trị đó. Với các giá trị gần -1000, kết quả gần $-1000 + \ln n$, trong khi `logsumexp_naive` trả về `-inf` vì mỗi số mũ đều tràn dưới về 0.

**Bài tập 4.** Với $y = Wx + b$ và hàm loss $L$, gradient theo $W$ là tích ngoài của gradient từ phía trên (upstream) và $x$. Bọc loss thành một hàm của $W$ đã được làm phẳng, gọi `numerical_gradient`, rồi truyền cả hai kết quả vào `check_gradient`.

**Bài tập 5.** Lấy mẫu các độ lớn theo thang log bằng `10 ** np.random.uniform(-9, -3, n)` rồi chuyển đổi bằng `np.float16`. Float16 không thể giữ các giá trị dưới khoảng $6 \times 10^{-8}$, nên hãy kỳ vọng khoảng một phần tư số giá trị sẽ thành 0 trước khi co giãn, và gần như không còn số nào thành 0 sau khi nhân với 1024.

## Thuật ngữ chính

| Thuật ngữ | Cách người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| IEEE 754 | "Chuẩn về float" | Chuẩn quốc tế định nghĩa các định dạng số dấu phẩy động nhị phân, quy tắc làm tròn và các giá trị đặc biệt (inf, nan). Mọi CPU và GPU hiện đại đều cài đặt nó. |
| Epsilon máy (machine epsilon) | "Giới hạn độ chính xác" | Giá trị nhỏ nhất $e$ sao cho $1.0 + e \ne 1.0$ trong một định dạng float cho trước. Với float32, nó khoảng 1.19e-7. |
| Triệt tiêu thảm khốc (catastrophic cancellation) | "Mất độ chính xác khi trừ" | Khi trừ hai số dấu phẩy động gần bằng nhau, các chữ số có nghĩa triệt tiêu lẫn nhau và nhiễu làm tròn chiếm ưu thế trong kết quả. |
| Tràn trên (overflow) | "Số quá lớn" | Kết quả vượt quá giá trị lớn nhất có thể biểu diễn và trở thành inf. exp(89) bị tràn trên float32. |
| Tràn dưới (underflow) | "Số quá nhỏ" | Kết quả gần 0 hơn số dương nhỏ nhất có thể biểu diễn và trở thành 0.0. exp(-104) bị tràn dưới trên float32. |
| Thủ thuật log-sum-exp | "Trừ giá trị lớn nhất trước" | Tính $\log(\sum \exp(x))$ bằng cách đưa $\exp(\max(x))$ ra ngoài để tránh tràn trên và tràn dưới. Được dùng trong softmax, cross-entropy và các phép tính log-xác suất. |
| Softmax ổn định | "Softmax không bị bùng nổ" | Trừ $\max(\text{logits})$ trước khi lấy mũ. Kết quả giống hệt về mặt số học, không thể tràn trên. |
| Kiểm tra gradient (gradient checking) | "Kiểm tra lại lan truyền ngược" | So sánh gradient giải tích từ lan truyền ngược với gradient số theo sai phân hữu hạn để phát hiện lỗi cài đặt. |
| Mixed precision (độ chính xác hỗn hợp) | "Float16 khi xuôi, float32 khi ngược" | Dùng số dấu phẩy động độ chính xác thấp cho các phép toán cần tốc độ và độ chính xác cao cho các phép toán nhạy cảm về số học. Tốc độ tăng thường gặp là 2-3 lần. |
| Loss scaling | "Ngăn gradient bị tràn dưới" | Nhân loss với một hằng số lớn trước khi lan truyền ngược để gradient nằm trong miền float16 biểu diễn được, rồi chia cho cùng hằng số đó trước khi cập nhật trọng số. |
| bfloat16 | "Brain floating point" | Định dạng 16 bit của Google với 8 bit số mũ (cùng miền giá trị với float32) và 7 bit định trị (độ chính xác thấp hơn float16). Được ưu tiên dùng khi huấn luyện. |
| Cắt gradient (gradient clipping) | "Giới hạn chuẩn gradient" | Co giãn vectơ gradient sao cho chuẩn của nó không vượt quá một ngưỡng. Ngăn gradient bùng nổ làm hỏng trọng số. |
| NaN | "Not a Number" | Giá trị float đặc biệt sinh ra từ các phép toán không xác định (0/0, inf-inf, sqrt(-1)). Lan truyền qua mọi phép tính tiếp theo. |
| Inf | "Vô cực" | Giá trị float đặc biệt sinh ra từ tràn trên hoặc chia cho 0. Có thể kết hợp để tạo ra NaN (inf - inf, inf * 0). |
| Gradient số (numerical gradient) | "Đạo hàm vét cạn" | Xấp xỉ đạo hàm bằng cách tính $f(x+h)$ và $f(x-h)$ rồi chia cho $2h$. Chậm nhưng đáng tin cậy để kiểm tra. |

## Tài liệu đọc thêm

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg 1991)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) -- tài liệu tham khảo chuẩn mực, đặc và chi tiết nhưng đầy đủ
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) -- bài báo của NVIDIA giới thiệu loss scaling cho huấn luyện float16
- [AMP: Automatic Mixed Precision (PyTorch docs)](https://pytorch.org/docs/stable/amp.html) -- hướng dẫn thực hành về mixed precision trong PyTorch
- [bfloat16 format (Google Cloud TPU docs)](https://cloud.google.com/tpu/docs/bfloat16) -- vì sao Google chọn định dạng này cho TPU
- [Kahan Summation (Wikipedia)](https://en.wikipedia.org/wiki/Kahan_summation_algorithm) -- thuật toán giảm sai số làm tròn khi cộng các số dấu phẩy động
