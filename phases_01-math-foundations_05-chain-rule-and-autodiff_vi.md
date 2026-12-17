# Quy tắc dây chuyền & Vi phân tự động

> Quy tắc dây chuyền là động cơ đằng sau mọi mạng nơ-ron biết học.

**Loại:** Xây dựng
**Ngôn ngữ:** Python
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 04 (Đạo hàm & Gradient)
**Thời gian:** ~90 phút

## Mục tiêu bài học

- Xây dựng một engine autograd tối giản (lớp Value) ghi lại các phép toán và tính gradient bằng vi phân tự động chế độ ngược (reverse-mode autodiff)
- Cài đặt lượt truyền xuôi (forward pass) và lượt truyền ngược (backward pass) qua đồ thị tính toán bằng sắp xếp tô-pô
- Xây dựng và huấn luyện một perceptron nhiều lớp (MLP) trên bài toán XOR chỉ bằng engine autograd tự viết
- Kiểm chứng tính đúng đắn của autodiff bằng kiểm tra gradient (gradient checking) so với sai phân hữu hạn số học

## Vấn đề

Bạn đã biết tính đạo hàm của các hàm đơn giản. Nhưng mạng nơ-ron không phải là một hàm đơn giản. Nó là hàng trăm hàm hợp lại với nhau: nhân ma trận, cộng bias, áp dụng hàm kích hoạt, nhân ma trận lần nữa, softmax, hàm mất mát cross-entropy. Đầu ra là hàm của hàm của hàm.

Để huấn luyện mạng, bạn cần gradient của hàm mất mát theo từng trọng số một. Làm việc này bằng tay là bất khả thi với hàng triệu tham số. Làm bằng phương pháp số (sai phân hữu hạn) thì quá chậm.

Quy tắc dây chuyền cho bạn phần toán. Vi phân tự động cho bạn thuật toán. Kết hợp lại, chúng cho phép bạn tính gradient chính xác qua bất kỳ tổ hợp hàm nào, với thời gian tỉ lệ với một lượt truyền xuôi duy nhất.

Đây chính là cách PyTorch, TensorFlow và JAX hoạt động. Bạn sẽ tự xây dựng một phiên bản thu nhỏ từ đầu.

## Khái niệm

### Quy tắc dây chuyền

Nếu $y = f(g(x))$, đạo hàm của $y$ theo $x$ là:

```math
\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx} = f'(g(x)) \cdot g'(x)
```

Nhân các đạo hàm dọc theo chuỗi. Mỗi mắt xích đóng góp đạo hàm cục bộ của nó.

Ví dụ: $y = \sin(x^2)$

```math
\begin{aligned}
g(x) &= x^2 \qquad & g'(x) &= 2x \\
f(g) &= \sin(g) \qquad & f'(g) &= \cos(g) \\[4pt]
\frac{dy}{dx} &= \cos(x^2) \cdot 2x
\end{aligned}
```

Với các hàm hợp sâu hơn, chuỗi kéo dài thêm:

```math
\begin{aligned}
y &= f(g(h(x))) \\[4pt]
\frac{dy}{dx} &= f'(g(h(x))) \cdot g'(h(x)) \cdot h'(x)
\end{aligned}
```

Mỗi lớp trong mạng nơ-ron là một mắt xích trong chuỗi này.

### Đồ thị tính toán

Đồ thị tính toán giúp hình dung quy tắc dây chuyền. Mỗi phép toán trở thành một nút. Dữ liệu chảy xuôi qua đồ thị. Gradient chảy ngược lại.

**Lượt truyền xuôi (tính giá trị):**

```mermaid
graph TD
    x1["x1 = 2"] --> mul["* (nhân)"]
    x2["x2 = 3"] --> mul
    mul -->|"a = 6"| add["+ (cộng)"]
    b["b = 1"] --> add
    add -->|"c = 7"| relu["relu"]
    relu -->|"y = 7"| y["đầu ra y"]
```

**Lượt truyền ngược (tính gradient):**

```mermaid
graph TD
    dy["dy/dy = 1"] -->|"relu'(c)=1 vì c>0"| dc["dy/dc = 1"]
    dc -->|"dc/da = 1"| da["dy/da = 1"]
    dc -->|"dc/db = 1"| db["dy/db = 1"]
    da -->|"da/dx1 = x2 = 3"| dx1["dy/dx1 = 3"]
    da -->|"da/dx2 = x1 = 2"| dx2["dy/dx2 = 2"]
```

Lượt truyền ngược áp dụng quy tắc dây chuyền tại mọi nút, lan truyền gradient từ đầu ra về các đầu vào.

### Chế độ xuôi và chế độ ngược

Có hai cách áp dụng quy tắc dây chuyền qua một đồ thị.

**Chế độ xuôi (forward mode)** bắt đầu từ đầu vào và đẩy đạo hàm về phía trước. Nó tính $dx/dx = 1$ và lan truyền qua từng phép toán. Phù hợp khi có ít đầu vào và nhiều đầu ra.

```
Chế độ xuôi: khởi tạo dx/dx = 1, lan truyền xuôi

  x = 2       (dx/dx = 1)
  a = x^2     (da/dx = 2x = 4)
  y = sin(a)  (dy/dx = cos(a) * da/dx = cos(4) * 4 = -2.615)
```

**Chế độ ngược (reverse mode)** bắt đầu từ đầu ra và kéo gradient ngược về. Nó tính $dy/dy = 1$ và lan truyền qua từng phép toán theo thứ tự ngược. Phù hợp khi có nhiều đầu vào và ít đầu ra.

```
Chế độ ngược: khởi tạo dy/dy = 1, lan truyền ngược

  y = sin(a)  (dy/dy = 1)
  a = x^2     (dy/da = cos(a) = cos(4) = -0.654)
  x = 2       (dy/dx = dy/da * da/dx = -0.654 * 4 = -2.615)
```

Mạng nơ-ron có hàng triệu đầu vào (trọng số) và một đầu ra (hàm mất mát). Chế độ ngược tính toàn bộ gradient chỉ trong một lượt truyền ngược. Đó là lý do lan truyền ngược (backpropagation) dùng chế độ ngược.

| Chế độ | Giá trị khởi tạo | Hướng | Tốt nhất khi |
|------|------|-----------|-----------|
| Xuôi | $dx_i/dx_i = 1$ | Từ đầu vào đến đầu ra | Ít đầu vào, nhiều đầu ra |
| Ngược | $dy/dy = 1$ | Từ đầu ra về đầu vào | Nhiều đầu vào, ít đầu ra (mạng nơ-ron) |

### Số đối ngẫu cho chế độ xuôi

Chế độ xuôi có thể được cài đặt rất gọn gàng bằng số đối ngẫu (dual numbers). Một số đối ngẫu có dạng $a + b\epsilon$ với $\epsilon^2 = 0$.

```
Số đối ngẫu: (giá trị, đạo hàm)

(2, 1) nghĩa là: giá trị bằng 2, đạo hàm theo x bằng 1

Quy tắc số học:
  (a, a') + (b, b') = (a+b, a'+b')
  (a, a') * (b, b') = (a*b, a'*b + a*b')
  sin(a, a')         = (sin(a), cos(a)*a')
```

Khởi tạo biến đầu vào với đạo hàm bằng 1. Đạo hàm sẽ tự động lan truyền qua mọi phép toán.

### Xây dựng một engine autograd

Một engine autograd cần ba thứ:

1. **Bọc giá trị.** Bọc mỗi con số trong một đối tượng lưu giá trị và gradient của nó.
2. **Ghi lại đồ thị.** Mỗi phép toán ghi lại các đầu vào của nó và hàm tính gradient cục bộ.
3. **Lượt truyền ngược.** Sắp xếp tô-pô đồ thị, rồi duyệt ngược lại, áp dụng quy tắc dây chuyền tại mỗi nút.

Đây chính xác là những gì `autograd` của PyTorch làm. Lớp `torch.Tensor` bọc các giá trị, ghi lại phép toán khi `requires_grad=True`, và tính gradient khi bạn gọi `.backward()`.

### PyTorch Autograd hoạt động bên trong như thế nào

Khi bạn viết code PyTorch:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()
print(x.grad)  # 7.0 = 2*x + 3 = 2*2 + 3
```

Bên trong, PyTorch:

1. Tạo một nút `Tensor` cho `x` với `requires_grad=True`
2. Mỗi phép toán (`**`, `*`, `+`) tạo ra một nút mới và ghi lại hàm backward
3. `y.backward()` kích hoạt vi phân tự động chế độ ngược qua đồ thị đã ghi
4. `grad_fn` của mỗi nút tính gradient cục bộ và truyền cho các nút cha
5. Gradient được cộng dồn vào thuộc tính `.grad` (cộng thêm, không thay thế)

Đồ thị là động (define-by-run — định nghĩa khi chạy). Một đồ thị mới được xây dựng ở mỗi lượt truyền xuôi. Đây là lý do PyTorch hỗ trợ luồng điều khiển (if/else, vòng lặp) bên trong mô hình.

```figure
chain-rule
```

## Xây dựng

### Bước 1: Lớp Value

```python
class Value:
    def __init__(self, data, children=(), op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
```

Mỗi `Value` lưu dữ liệu số, gradient (ban đầu bằng 0), một hàm backward, và con trỏ tới các nút con đã tạo ra nó.

### Bước 2: Các phép toán số học có theo dõi gradient

```python
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')
        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out
```

Mỗi phép toán tạo ra một closure biết cách tính gradient cục bộ và nhân với gradient từ phía trên (`out.grad`). Phép `+=` xử lý trường hợp một giá trị được dùng trong nhiều phép toán.

### Bước 3: Lượt truyền ngược

```python
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
```

Sắp xếp tô-pô đảm bảo gradient của mỗi nút được tính đầy đủ trước khi lan truyền tới các nút con. Gradient khởi tạo là 1.0 ($dy/dy = 1$).

### Bước 4: Thêm phép toán để có engine hoàn chỉnh

Lớp Value cơ bản xử lý phép cộng, phép nhân và relu. Một engine autograd thực sự cần nhiều hơn thế. Đây là các phép toán bạn cần để xây dựng mạng nơ-ron:

```python
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        out = Value(self.data ** n, (self,), f'**{n}')
        def _backward():
            self.grad += n * (self.data ** (n - 1)) * out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        return self * (other ** -1) if isinstance(other, Value) else self * (Value(other) ** -1)

    def exp(self):
        import math
        e = math.exp(self.data)
        out = Value(e, (self,), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        import math
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        import math
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out
```

**Vì sao mỗi phép toán quan trọng:**

| Phép toán | Quy tắc backward | Dùng trong |
|-----------|--------------|---------|
| `__sub__` | Tái sử dụng add + neg | Tính hàm mất mát (pred - target) |
| `__pow__` | $n \cdot x^{n-1}$ | Hàm kích hoạt đa thức, MSE ($\text{error}^2$) |
| `__truediv__` | Tái sử dụng mul + pow(-1) | Chuẩn hóa, điều chỉnh learning rate |
| `exp` | $\exp(x) \cdot \text{upstream}$ | Softmax, log-likelihood |
| `log` | $(1/x) \cdot \text{upstream}$ | Hàm mất mát cross-entropy, log xác suất |
| `tanh` | $(1 - \tanh^2) \cdot \text{upstream}$ | Hàm kích hoạt kinh điển |

Điểm thông minh: `__sub__` và `__truediv__` được định nghĩa dựa trên các phép toán có sẵn. Chúng có gradient đúng một cách "miễn phí" vì quy tắc dây chuyền tự kết hợp qua các phép add/mul/pow bên dưới.

### Bước 5: MLP mini từ đầu

Với lớp Value hoàn chỉnh, bạn có thể xây dựng một mạng nơ-ron. Không PyTorch. Không NumPy. Chỉ có Value và quy tắc dây chuyền.

```python
import random

class Neuron:
    def __init__(self, n_inputs):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, n_inputs, n_outputs):
        self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, sizes):
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

Một `Neuron` tính `tanh(w1*x1 + w2*x2 + ... + b)`. Một `Layer` là danh sách các nơ-ron. Một `MLP` xếp chồng các lớp. Mỗi trọng số là một `Value`, nên gọi `loss.backward()` sẽ lan truyền gradient tới mọi tham số.

**Huấn luyện trên XOR:**

```python
random.seed(42)
model = MLP([2, 4, 1])  # 2 đầu vào, 4 nơ-ron ẩn, 1 đầu ra

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [-1, 1, 1, -1]  # mẫu XOR (dùng -1/1 cho tanh)

for step in range(100):
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    lr = 0.05
    for p in model.parameters():
        p.data -= lr * p.grad

    if step % 20 == 0:
        print(f"step {step:3d}  loss = {loss.data:.4f}")

print("\nPredictions after training:")
for x, y in zip(xs, ys):
    print(f"  input={x}  target={y:2d}  pred={model(x).data:6.3f}")
```

Đây chính là micrograd. Một vòng lặp huấn luyện mạng nơ-ron hoàn chỉnh bằng Python thuần với vi phân tự động. Mọi framework deep learning thương mại đều làm điều tương tự ở quy mô khổng lồ.

### Bước 6: Kiểm tra gradient

Làm sao biết autodiff của bạn đúng? So sánh nó với đạo hàm số. Đây gọi là kiểm tra gradient (gradient checking).

```python
def gradient_check(build_expr, x_val, h=1e-7):
    x = Value(x_val)
    y = build_expr(x)
    y.backward()
    autodiff_grad = x.grad

    y_plus = build_expr(Value(x_val + h)).data
    y_minus = build_expr(Value(x_val - h)).data
    numerical_grad = (y_plus - y_minus) / (2 * h)

    diff = abs(autodiff_grad - numerical_grad)
    return autodiff_grad, numerical_grad, diff
```

Thử nghiệm trên một biểu thức phức tạp:

```python
def expr(x):
    return (x ** 3 + x * 2 + 1).tanh()

ad, num, diff = gradient_check(expr, 0.5)
print(f"Autodiff:  {ad:.8f}")
print(f"Numerical: {num:.8f}")
print(f"Difference: {diff:.2e}")
# Độ chênh lệch nên < 1e-5
```

Kiểm tra gradient là thiết yếu khi cài đặt phép toán mới. Nếu lượt truyền ngược của bạn có lỗi, kiểm tra số học sẽ phát hiện ra. Mọi cài đặt deep learning nghiêm túc đều chạy kiểm tra gradient trong quá trình phát triển.

**Khi nào nên kiểm tra gradient:**

| Tình huống | Có kiểm tra gradient không? |
|-----------|-------------------|
| Thêm phép toán mới vào autograd | Có, luôn luôn |
| Gỡ lỗi vòng lặp huấn luyện không hội tụ | Có, kiểm tra gradient trước tiên |
| Huấn luyện trong môi trường production | Không, quá chậm (2 lượt truyền xuôi cho mỗi tham số) |
| Unit test cho code autograd | Có, hãy tự động hóa |

### Bước 7: Đối chiếu với tính toán thủ công

```python
x1 = Value(2.0)
x2 = Value(3.0)
a = x1 * x2          # a = 6.0
b = a + Value(1.0)    # b = 7.0
y = b.relu()          # y = 7.0

y.backward()

print(f"y = {y.data}")          # 7.0
print(f"dy/dx1 = {x1.grad}")   # 3.0 (= x2)
print(f"dy/dx2 = {x2.grad}")   # 2.0 (= x1)
```

Kiểm tra thủ công: `y = relu(x1*x2 + 1)`. Vì `x1*x2 + 1 = 7 > 0`, relu là hàm đồng nhất.
`dy/dx1 = x2 = 3`. `dy/dx2 = x1 = 2`. Engine cho kết quả khớp.

## Sử dụng

### Đối chiếu với PyTorch

```python
import torch

x1 = torch.tensor(2.0, requires_grad=True)
x2 = torch.tensor(3.0, requires_grad=True)
a = x1 * x2
b = a + 1.0
y = torch.relu(b)
y.backward()

print(f"PyTorch dy/dx1 = {x1.grad.item()}")  # 3.0
print(f"PyTorch dy/dx2 = {x2.grad.item()}")  # 2.0
```

Gradient giống hệt nhau. Engine của bạn cho cùng kết quả với PyTorch vì phần toán là như nhau: vi phân tự động chế độ ngược thông qua quy tắc dây chuyền.

### Một biểu thức phức tạp hơn

```python
a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
f = (a * b + c).relu()  # relu(2*(-3) + 10) = relu(4) = 4

f.backward()
print(f"df/da = {a.grad}")  # -3.0 (= b)
print(f"df/db = {b.grad}")  #  2.0 (= a)
print(f"df/dc = {c.grad}")  #  1.0
```

## Đưa vào sử dụng

Bài học này tạo ra:
- `outputs/skill-autodiff.md` -- một skill để xây dựng và gỡ lỗi các hệ thống autograd
- `code/autodiff.py` -- một engine autograd tối giản mà bạn có thể mở rộng

Lớp Value xây dựng ở đây là nền tảng cho vòng lặp huấn luyện mạng nơ-ron ở Giai đoạn 3.

## Bài tập

1. Thêm `__pow__` vào lớp Value để bạn có thể tính `x ** n`. Kiểm chứng rằng $\frac{d}{dx}(x^3)$ tại $x=2$ bằng `12.0`.

2. Thêm `tanh` làm hàm kích hoạt. Kiểm chứng rằng $\tanh'(0) = 1$ và $\tanh'(2) = 0.0707$ (xấp xỉ).

3. Xây dựng đồ thị tính toán cho một nơ-ron đơn: `y = relu(w1*x1 + w2*x2 + b)`. Tính cả năm gradient và đối chiếu với PyTorch.

4. Cài đặt vi phân tự động chế độ xuôi bằng số đối ngẫu. Tạo lớp `Dual` và kiểm chứng rằng nó cho cùng đạo hàm với engine chế độ ngược của bạn.

### Gợi ý

**Bài 1.** `Value` đã định nghĩa sẵn `__pow__`. Đọc `_backward` của nó và xác nhận rằng nó áp dụng $n x^{n-1}$ cho gradient truyền tới. Chạy `x = Value(2.0)`, `y = x ** 3`, `y.backward()`; `x.grad` phải bằng 12.0.

**Bài 2.** Dùng $\tanh'(x) = 1 - \tanh(x)^2$ trong `_backward`. Đối chiếu với sai phân hữu hạn do bạn tự tính: $\frac{\tanh(x + h) - \tanh(x - h)}{2h}$ phải khớp tại $x = 0$ và $x = 2$.

**Bài 3.** Xây dựng `w1*x1 + w2*x2 + b` từ các đối tượng `Value`, áp dụng `relu`, rồi gọi `backward`. Trước khi so sánh với PyTorch, hãy kiểm tra bằng tay: nếu đầu vào của `relu` dương, gradient của `w1` bằng `x1`; nếu âm, cả năm gradient đều bằng 0.

**Bài 4.** Lưu một giá trị và một đạo hàm trong mỗi `Dual`, và dùng quy tắc nhân $(a, a')(b, b') = (ab, a'b + ab')$ cho phép nhân. Khởi tạo đầu vào với đạo hàm bằng 1 và so sánh kết quả với `x.grad` từ engine chế độ ngược cho cùng một hàm.

## Thuật ngữ chính

| Thuật ngữ | Cách nói thông thường | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Quy tắc dây chuyền (Chain rule) | "Nhân các đạo hàm lại" | Đạo hàm của hàm hợp bằng tích các đạo hàm cục bộ của từng hàm, được tính tại đúng điểm |
| Đồ thị tính toán (Computational graph) | "Sơ đồ mạng" | Đồ thị có hướng không chu trình, trong đó các nút là phép toán và các cạnh mang giá trị (chiều xuôi) hoặc gradient (chiều ngược) |
| Chế độ xuôi (Forward mode) | "Đẩy đạo hàm về phía trước" | Autodiff lan truyền đạo hàm từ đầu vào đến đầu ra. Một lượt cho mỗi biến đầu vào. |
| Chế độ ngược (Reverse mode) | "Lan truyền ngược" | Autodiff lan truyền gradient từ đầu ra về đầu vào. Một lượt cho mỗi biến đầu ra. |
| Autograd | "Gradient tự động" | Hệ thống ghi lại các phép toán trên giá trị, xây dựng đồ thị, và tính gradient chính xác bằng quy tắc dây chuyền |
| Số đối ngẫu (Dual numbers) | "Giá trị kèm đạo hàm" | Các số có dạng $a + b\epsilon$ ($\epsilon^2 = 0$) mang thông tin đạo hàm qua các phép tính số học |
| Sắp xếp tô-pô (Topological sort) | "Thứ tự phụ thuộc" | Sắp xếp các nút đồ thị sao cho mỗi nút đứng sau tất cả các nút mà nó phụ thuộc. Bắt buộc để lan truyền gradient đúng. |
| Cộng dồn gradient (Gradient accumulation) | "Cộng thêm, đừng thay thế" | Khi một giá trị đi vào nhiều phép toán, gradient của nó là tổng tất cả các đóng góp gradient truyền tới |
| Đồ thị động (Dynamic graph) | "Định nghĩa khi chạy" | Đồ thị tính toán được xây dựng lại ở mỗi lượt truyền xuôi, cho phép dùng luồng điều khiển Python bên trong mô hình (kiểu PyTorch) |
| Kiểm tra gradient (Gradient checking) | "Kiểm chứng bằng số" | So sánh gradient từ autodiff với gradient tính bằng sai phân hữu hạn để kiểm chứng tính đúng đắn. Thiết yếu khi gỡ lỗi. |
| MLP | "Perceptron nhiều lớp" | Mạng nơ-ron có một hoặc nhiều lớp ẩn gồm các nơ-ron. Mỗi nơ-ron tính tổng có trọng số cộng bias, rồi áp dụng hàm kích hoạt. |
| Nơ-ron (Neuron) | "Tổng có trọng số + hàm kích hoạt" | Đơn vị cơ bản: $\text{output} = \text{activation}(w_1 x_1 + w_2 x_2 + \cdots + b)$. Trọng số và bias là các tham số học được. |

## Tài liệu đọc thêm

- [3Blue1Brown: Backpropagation calculus](https://www.youtube.com/watch?v=tIeHLnjs5U8) -- giải thích trực quan quy tắc dây chuyền trong mạng nơ-ron
- [PyTorch Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) -- cách hệ thống thực tế hoạt động
- [Baydin et al., Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) -- tài liệu tham khảo toàn diện
