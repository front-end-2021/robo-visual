# Tối ưu hóa

> Huấn luyện mạng nơ-ron chẳng qua là tìm đáy của một thung lũng.

**Loại:** Thực hành xây dựng
**Ngôn ngữ:** Python
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 04–05 (Đạo hàm, Gradient)
**Thời lượng:** khoảng 75 phút

## Mục tiêu học tập

- Tự triển khai thuật toán gradient descent cơ bản, SGD có momentum và Adam từ đầu
- So sánh khả năng hội tụ của các bộ tối ưu trên hàm Rosenbrock và giải thích vì sao Adam điều chỉnh tốc độ học cho từng trọng số
- Phân biệt bề mặt hàm mất mát lồi và không lồi, đồng thời giải thích vai trò của các điểm yên ngựa trong không gian nhiều chiều
- Cấu hình lịch trình tốc độ học (giảm theo bước, làm nguội cosine, warmup) để quá trình huấn luyện ổn định

## Vấn đề

Bạn có một hàm mất mát. Nó cho biết mô hình của bạn sai lệch đến mức nào. Bạn có các gradient. Chúng cho biết hướng nào khiến hàm mất mát tăng lên. Bây giờ bạn cần một chiến lược để đi xuống phía đáy.

Cách tiếp cận đơn giản nhất là đi ngược hướng gradient. Nhân bước di chuyển với một đại lượng gọi là tốc độ học (learning rate). Sau đó lặp lại. Đây là thuật toán gradient descent và nó hoạt động hiệu quả. Tuy nhiên, chữ "hiệu quả" đi kèm một số điều kiện. Tốc độ học quá lớn khiến bạn vượt hẳn qua thung lũng và bật qua bật lại giữa hai bên. Tốc độ học quá nhỏ khiến bạn tiến về đáp án một cách chậm chạp qua hàng nghìn bước không cần thiết. Nếu gặp điểm yên ngựa, bạn có thể ngừng di chuyển dù vẫn chưa tìm được điểm cực tiểu.

Mọi bộ tối ưu trong học sâu đều là một lời giải cho cùng câu hỏi: làm thế nào để đến đáy thung lũng nhanh hơn và đáng tin cậy hơn?

## Khái niệm

### Tối ưu hóa có nghĩa là gì

Tối ưu hóa là quá trình tìm các giá trị đầu vào làm cực tiểu (hoặc cực đại) một hàm số. Trong học máy, hàm số đó là hàm mất mát. Các giá trị đầu vào là trọng số của mô hình. Huấn luyện chính là quá trình tối ưu hóa.

```
minimize L(w) where:
  L = loss function
  w = model weights (could be millions of parameters)
```

### Gradient descent (phiên bản cơ bản)

Đây là bộ tối ưu đơn giản nhất. Tính gradient của hàm mất mát theo từng trọng số. Di chuyển mỗi trọng số theo hướng ngược với gradient của nó. Điều chỉnh độ dài bước bằng tốc độ học.

```math
w = w - \text{lr} \cdot \text{gradient}
```

Toàn bộ thuật toán chỉ có vậy. Một dòng.

```mermaid
graph TD
    A["* Starting point (high loss)"] --> B["Moving downhill, against the gradient"]
    B --> C["Approaching minimum"]
    C --> D["o Minimum (low loss)"]
```

### Tốc độ học: siêu tham số quan trọng nhất

Tốc độ học kiểm soát độ dài của mỗi bước cập nhật. Nó quyết định hầu hết đặc điểm của quá trình hội tụ.

```mermaid
graph LR
    subgraph TooLarge["Too Large (lr = 1.0)"]
        A1["Step 1"] -->|overshoot| A2["Step 2"]
        A2 -->|overshoot| A3["Step 3"]
        A3 -->|diverging| A4["..."]
    end
    subgraph TooSmall["Too Small (lr = 0.0001)"]
        B1["Step 1"] -->|tiny step| B2["Step 2"]
        B2 -->|tiny step| B3["Step 3"]
        B3 -->|10,000 steps later| B4["Minimum"]
    end
    subgraph JustRight["Just Right (lr = 0.01)"]
        C1["Start"] --> C2["..."] --> C3["Converged in ~100 steps"]
    end
```

Không có công thức xác định tốc độ học tối ưu. Bạn cần tìm giá trị phù hợp bằng thực nghiệm. Các giá trị khởi đầu thường dùng: 0.001 cho Adam và 0.01 cho SGD có momentum.

### SGD, batch và mini-batch

Gradient descent cơ bản tính gradient trên toàn bộ tập dữ liệu trước khi thực hiện một bước cập nhật. Cách này được gọi là batch gradient descent. Nó ổn định nhưng chậm.

Stochastic gradient descent (SGD) tính gradient trên một mẫu ngẫu nhiên duy nhất rồi cập nhật ngay. Phương pháp này có độ nhiễu cao nhưng nhanh.

Mini-batch gradient descent là phương pháp trung gian. Nó tính gradient trên một lô nhỏ (32, 64, 128 hoặc 256 mẫu), sau đó cập nhật. Đây là phương pháp được sử dụng phổ biến trong thực tế.

| Biến thể | Kích thước batch | Chất lượng gradient | Tốc độ mỗi bước | Độ nhiễu |
|---------|-----------|-----------------|---------------|-------|
| Batch GD | Toàn bộ tập dữ liệu | Chính xác | Chậm | Không có |
| SGD | 1 mẫu | Rất nhiễu | Nhanh | Cao |
| Mini-batch | 32–256 | Ước lượng tốt | Cân bằng | Trung bình |

Độ nhiễu trong SGD và mini-batch không phải lỗi. Nó giúp thuật toán thoát khỏi các cực tiểu cục bộ nông và các điểm yên ngựa.

### Momentum: quả bóng lăn xuống dốc

Gradient descent cơ bản chỉ xét gradient hiện tại. Nếu gradient đổi hướng liên tục (điều thường gặp trong các thung lũng hẹp), tiến độ sẽ chậm. Momentum khắc phục điều này bằng cách tích lũy các gradient trước đó vào một thành phần vận tốc.

```math
\begin{aligned}
v &= \beta \cdot v + \text{gradient} \\
w &= w - \text{lr} \cdot v
\end{aligned}
```

Hãy hình dung một quả bóng lăn xuống dốc. Nó không dừng lại rồi khởi động lại sau mỗi chỗ gồ ghề. Nó tăng tốc theo những hướng nhất quán và làm giảm dao động.

```mermaid
graph TD
    subgraph Without["Without Momentum (zigzag, slow)"]
        W1["Start"] -->|left| W2[" "]
        W2 -->|right| W3[" "]
        W3 -->|left| W4[" "]
        W4 -->|right| W5[" "]
        W5 -->|left| W6[" "]
        W6 --> W7["Minimum"]
    end
    subgraph With["With Momentum (smooth, fast)"]
        M1["Start"] --> M2[" "] --> M3[" "] --> M4["Minimum"]
    end
```

`beta` (thường là 0.9) kiểm soát lượng thông tin quá khứ được giữ lại. Beta càng cao thì momentum càng lớn, đường đi càng mượt, nhưng phản ứng với thay đổi hướng càng chậm.

### Adam: tốc độ học thích ứng

Các trọng số khác nhau cần tốc độ học khác nhau. Một trọng số hiếm khi nhận gradient lớn nên thực hiện bước cập nhật lớn hơn khi điều đó xảy ra. Một trọng số thường xuyên nhận gradient rất lớn nên thực hiện các bước nhỏ hơn.

Adam (Adaptive Moment Estimation – Ước lượng moment thích ứng) theo dõi hai đại lượng cho mỗi trọng số:

1. Moment thứ nhất ($m$): trung bình trượt của gradient (tương tự momentum)
2. Moment thứ hai ($v$): trung bình trượt của bình phương gradient (độ lớn gradient)

```math
\begin{aligned}
m &= \beta_1 \cdot m + (1 - \beta_1) \cdot \text{gradient} \\
v &= \beta_2 \cdot v + (1 - \beta_2) \cdot \text{gradient}^2 \\[4pt]
\hat{m} &= m / (1 - \beta_1^t) \quad \text{bias correction} \\
\hat{v} &= v / (1 - \beta_2^t) \quad \text{bias correction} \\[4pt]
w &= w - \text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)
\end{aligned}
```

Phép chia cho `sqrt(v_hat)` là ý tưởng then chốt. Trọng số có gradient lớn sẽ được chia cho một số lớn (bước cập nhật hiệu dụng nhỏ). Trọng số có gradient nhỏ sẽ được chia cho một số nhỏ (bước cập nhật hiệu dụng lớn). Mỗi trọng số có tốc độ học thích ứng riêng.

Các siêu tham số mặc định: `lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8`. Những giá trị mặc định này hoạt động tốt với phần lớn bài toán.

### Lịch trình tốc độ học

Tốc độ học cố định là một sự thỏa hiệp. Ở giai đoạn đầu huấn luyện, bạn muốn các bước lớn để tiến triển nhanh. Ở giai đoạn cuối, bạn muốn các bước nhỏ để tinh chỉnh gần điểm cực tiểu.

Các lịch trình thường dùng:

| Lịch trình | Công thức | Trường hợp sử dụng |
|----------|---------|----------|
| Giảm theo bước | $\text{lr} = \text{lr} \cdot \text{factor}$ sau mỗi $N$ epoch | Đơn giản, dễ kiểm soát thủ công |
| Giảm theo hàm mũ | $\text{lr} = \text{lr}_0 \cdot \text{decay}^t$ | Giảm mượt mà |
| Làm nguội cosine | $\text{lr} = \text{lr} _{\min} + 0.5 \cdot (\text{lr} _{\max} - \text{lr} _{\min}) \cdot (1 + \cos(\pi t / T))$ | Transformer, huấn luyện hiện đại |
| Warmup + giảm dần | Tăng tuyến tính, sau đó giảm | Mô hình lớn, tránh mất ổn định ở giai đoạn đầu |

### Hàm lồi và không lồi

Hàm lồi không có cực tiểu cục bộ bất lợi: mọi cực tiểu cục bộ đều là cực tiểu toàn cục. Với một hàm lồi trơn có điểm cực tiểu, gradient descent với tốc độ học đủ nhỏ sẽ hội tụ về điểm đó. Hàm bậc hai như $f(x) = x^2$ là hàm lồi và chỉ có một điểm cực tiểu duy nhất.

Các hàm mất mát của mạng nơ-ron là hàm không lồi. Chúng có nhiều cực tiểu cục bộ, điểm yên ngựa và vùng phẳng.

```mermaid
graph LR
    subgraph Convex["Convex: One valley, one answer"]
        direction TB
        CV1["High loss"] --> CV2["Global minimum"]
    end
    subgraph NonConvex["Non-convex: Multiple valleys, saddle points"]
        direction TB
        NC1["Start"] --> NC2["Local minimum"]
        NC1 --> NC3["Saddle point"]
        NC1 --> NC4["Global minimum"]
    end
```

Trong thực tế, các cực tiểu cục bộ trong mạng nơ-ron nhiều chiều hiếm khi là vấn đề. Phần lớn các cực tiểu cục bộ có giá trị hàm mất mát gần với cực tiểu toàn cục. Điểm yên ngựa (phẳng theo một số hướng và cong theo các hướng khác) mới là trở ngại thực sự. Momentum và độ nhiễu từ mini-batch giúp thuật toán thoát khỏi chúng.

### Trực quan hóa bề mặt hàm mất mát

Hàm mất mát là hàm của tất cả trọng số. Với mô hình có 1 triệu trọng số, bề mặt hàm mất mát nằm trong không gian 1.000.001 chiều. Ta trực quan hóa nó bằng cách chọn hai hướng ngẫu nhiên trong không gian trọng số và vẽ hàm mất mát theo hai hướng đó, tạo thành một bề mặt 2D.

```mermaid
graph TD
    HL["High loss region"] --> SP["Saddle point"]
    HL --> LM["Local minimum"]
    SP --> LM
    SP --> GM["Global minimum"]
    LM -.->|"shallow barrier"| GM
    style HL fill:#ff6666,color:#000
    style SP fill:#ffcc66,color:#000
    style LM fill:#66ccff,color:#000
    style GM fill:#66ff66,color:#000
```

Các cực tiểu sắc thường có khả năng khái quát hóa kém. Các cực tiểu phẳng thường khái quát hóa tốt. Đây là một trong những lý do SGD có momentum thường đạt độ chính xác kiểm thử cuối cùng cao hơn Adam: độ nhiễu của nó ngăn mô hình ổn định tại các cực tiểu sắc.

```figure
gradient-descent
```

## Xây dựng

### Bước 1: Định nghĩa hàm kiểm thử

Hàm Rosenbrock là một bài toán chuẩn kinh điển để đánh giá thuật toán tối ưu. Điểm cực tiểu của nó nằm tại (1, 1), bên trong một thung lũng cong và hẹp. Ta có thể dễ tìm thấy thung lũng này nhưng khó đi theo nó.

```math
f(x, y) = (1 - x)^2 + 100 \cdot (y - x^2)^2
```

```python
def rosenbrock(params):
    x, y = params
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_gradient(params):
    x, y = params
    df_dx = -2 * (1 - x) + 200 * (y - x ** 2) * (-2 * x)
    df_dy = 200 * (y - x ** 2)
    return [df_dx, df_dy]
```

### Bước 2: Gradient descent cơ bản

```python
class GradientDescent:
    def __init__(self, lr=0.001):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]
```

### Bước 3: SGD có momentum

```python
class SGDMomentum:
    def __init__(self, lr=0.001, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [0.0] * len(params)
        self.velocity = [
            self.momentum * v + g
            for v, g in zip(self.velocity, grads)
        ]
        return [p - self.lr * v for p, v in zip(params, self.velocity)]
```

### Bước 4: Adam

```python
class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [0.0] * len(params)
            self.v = [0.0] * len(params)

        self.t += 1

        self.m = [
            self.beta1 * m + (1 - self.beta1) * g
            for m, g in zip(self.m, grads)
        ]
        self.v = [
            self.beta2 * v + (1 - self.beta2) * g ** 2
            for v, g in zip(self.v, grads)
        ]

        m_hat = [m / (1 - self.beta1 ** self.t) for m in self.m]
        v_hat = [v / (1 - self.beta2 ** self.t) for v in self.v]

        return [
            p - self.lr * mh / (vh ** 0.5 + self.epsilon)
            for p, mh, vh in zip(params, m_hat, v_hat)
        ]
```

### Bước 5: Chạy và so sánh

```python
def optimize(optimizer, func, grad_func, start, steps=5000):
    params = list(start)
    history = [params[:]]
    for _ in range(steps):
        grads = grad_func(params)
        params = optimizer.step(params, grads)
        history.append(params[:])
    return history

start = [-1.0, 1.0]

gd_history = optimize(GradientDescent(lr=0.0005), rosenbrock, rosenbrock_gradient, start)
sgd_history = optimize(SGDMomentum(lr=0.0001, momentum=0.9), rosenbrock, rosenbrock_gradient, start)
adam_history = optimize(Adam(lr=0.01), rosenbrock, rosenbrock_gradient, start)

for name, history in [("GD", gd_history), ("SGD+M", sgd_history), ("Adam", adam_history)]:
    final = history[-1]
    loss = rosenbrock(final)
    print(f"{name:6s} -> x={final[0]:.6f}, y={final[1]:.6f}, loss={loss:.8f}")
```

Kết quả kỳ vọng: Adam hội tụ nhanh nhất. SGD có momentum đi theo quỹ đạo mượt hơn. GD cơ bản tiến triển chậm dọc theo thung lũng hẹp.

## Sử dụng

Trong thực tế, hãy sử dụng các bộ tối ưu của PyTorch hoặc JAX. Chúng xử lý các nhóm tham số, weight decay, gradient clipping và tăng tốc bằng GPU.

```python
import torch

model = torch.nn.Linear(784, 10)

sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = torch.optim.Adam(model.parameters(), lr=0.001)
adamw = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=100)
```

Một số quy tắc kinh nghiệm:

- Bắt đầu với Adam (lr=0.001). Thuật toán này hoạt động tốt với phần lớn bài toán mà không cần tinh chỉnh.
- Chuyển sang SGD có momentum (lr=0.01, momentum=0.9) khi bạn cần độ chính xác cuối cùng tốt nhất và có thể dành thêm thời gian tinh chỉnh.
- Sử dụng AdamW (Adam với weight decay tách rời) cho các mô hình Transformer.
- Luôn sử dụng lịch trình tốc độ học cho các phiên huấn luyện kéo dài hơn vài epoch.
- Nếu quá trình huấn luyện không ổn định, hãy giảm tốc độ học. Nếu huấn luyện quá chậm, hãy tăng tốc độ học.

## Triển khai

Bài học này tạo ra một prompt hướng dẫn lựa chọn bộ tối ưu phù hợp. Xem `outputs/prompt-optimizer-guide.md`.

Các lớp bộ tối ưu được xây dựng ở đây sẽ xuất hiện lại trong Giai đoạn 3, khi chúng ta huấn luyện một mạng nơ-ron từ đầu.

## Bài tập

1. **Khảo sát tốc độ học.** Chạy gradient descent cơ bản trên hàm Rosenbrock với các tốc độ học [0.0001, 0.0005, 0.001, 0.005, 0.01]. Vẽ biểu đồ hoặc in hàm mất mát cuối cùng sau 5000 bước cho từng giá trị. Tìm tốc độ học lớn nhất mà thuật toán vẫn hội tụ.

2. **So sánh momentum.** Chạy SGD với các giá trị momentum [0.0, 0.5, 0.9, 0.99] trên hàm Rosenbrock. Theo dõi hàm mất mát ở mỗi bước. Giá trị momentum nào hội tụ nhanh nhất? Giá trị nào khiến thuật toán vượt quá điểm cần đến?

3. **Thoát khỏi điểm yên ngựa.** Định nghĩa hàm $f(x, y) = x^2 - y^2$ (có điểm yên ngựa tại gốc tọa độ). Bắt đầu tại (0.01, 0.01). So sánh hành vi của GD cơ bản, SGD có momentum và Adam. Thuật toán nào thoát khỏi điểm yên ngựa?

4. **Triển khai giảm tốc độ học.** Thêm lịch trình giảm theo hàm mũ vào lớp GradientDescent: `lr = lr_0 * 0.999^step`. So sánh khả năng hội tụ khi có và không có giảm tốc độ học trên hàm Rosenbrock.

### Gợi ý

**Bài tập 1.** Duyệt qua các tốc độ học, tạo một `GradientDescent(lr=...)` cho mỗi giá trị, rồi truyền nó vào `optimize` cùng với `rosenbrock` và `rosenbrock_gradient`. Một lần chạy phân kỳ sẽ có hàm mất mát tăng lên hoặc trở thành `nan`; điểm cực tiểu nằm tại $(1, 1)$ với hàm mất mát bằng 0.

**Bài tập 2.** Tạo `SGDMomentum(momentum=m)` cho mỗi giá trị và ghi lại hàm mất mát sau từng bước. Sử dụng `find_convergence_step` để so sánh tốc độ, đồng thời tìm những trường hợp hàm mất mát tăng giảm thất thường để nhận biết hiện tượng vượt quá điểm cần đến.

**Bài tập 3.** Viết gradient $(2x, -2y)$ và chạy ba bộ tối ưu từ điểm (0.01, 0.01). In giá trị $y$ sau mỗi 100 bước: bộ tối ưu thoát được khỏi điểm yên ngựa là bộ khiến $\lvert y \rvert$ tăng lớn.

**Bài tập 4.** Lưu `lr_0` và bộ đếm bước trong `GradientDescent`, rồi tính `lr = lr_0 * 0.999 ** step` bên trong `step`. In tốc độ học tại bước 0 và bước 1000; giá trị phải giảm từ `lr_0` xuống còn khoảng $0.37 \times \text{lr}_0$.

## Thuật ngữ chính

| Thuật ngữ | Cách hiểu thông thường | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Gradient descent | "Đi xuống dốc" | Cập nhật trọng số bằng cách trừ đi gradient đã được nhân với tốc độ học. Đây là bộ tối ưu cơ bản nhất. |
| Tốc độ học (Learning rate) | "Độ dài bước" | Một đại lượng vô hướng kiểm soát khoảng cách trọng số di chuyển trong mỗi lần cập nhật. Quá lớn gây phân kỳ; quá nhỏ gây lãng phí tài nguyên tính toán. |
| Momentum | "Tiếp tục lăn" | Tích lũy các gradient trước đó thành một vector vận tốc. Giảm dao động và tăng tốc chuyển động theo những hướng nhất quán. |
| SGD | "Lấy mẫu ngẫu nhiên" | Stochastic gradient descent. Tính gradient trên một tập con ngẫu nhiên thay vì toàn bộ tập dữ liệu. Trong thực tế, thuật ngữ này hầu như luôn chỉ SGD theo mini-batch. |
| Mini-batch | "Một phần dữ liệu" | Một tập con nhỏ của dữ liệu huấn luyện (32–256 mẫu), được dùng để ước lượng gradient. Phương pháp này cân bằng giữa tốc độ và độ chính xác của gradient. |
| Adam | "Bộ tối ưu mặc định" | Adaptive Moment Estimation. Theo dõi trung bình trượt của gradient và bình phương gradient cho từng trọng số, nhờ đó mỗi trọng số có tốc độ học riêng. |
| Hiệu chỉnh độ chệch (Bias correction) | "Khắc phục khởi tạo ban đầu" | Moment thứ nhất và thứ hai của Adam được khởi tạo bằng 0. Phép hiệu chỉnh độ chệch chia cho $(1 - \beta^t)$ để bù sai lệch trong các bước đầu. |
| Lịch trình tốc độ học | "Thay đổi lr theo thời gian" | Một hàm điều chỉnh tốc độ học trong quá trình huấn luyện: bước lớn ở giai đoạn đầu và bước nhỏ ở giai đoạn cuối. |
| Hàm lồi (Convex function) | "Một thung lũng" | Hàm mà mọi cực tiểu cục bộ đều là cực tiểu toàn cục. Gradient descent có thể tìm được cực tiểu này nếu đáp ứng các điều kiện hội tụ. Hàm mất mát của mạng nơ-ron không lồi. |
| Điểm yên ngựa (Saddle point) | "Phẳng nhưng không phải cực tiểu" | Điểm mà gradient bằng 0, nhưng là cực tiểu theo một số hướng và cực đại theo các hướng khác. Điểm này phổ biến trong không gian nhiều chiều. |
| Bề mặt hàm mất mát (Loss landscape) | "Địa hình" | Hàm mất mát được biểu diễn trên không gian trọng số. Có thể trực quan hóa bằng cách lấy lát cắt theo hai hướng ngẫu nhiên. |
| Hội tụ (Convergence) | "Đã đến đích" | Bộ tối ưu đã đạt đến điểm mà các bước tiếp theo không còn làm giảm đáng kể hàm mất mát. |

## Tài liệu đọc thêm

- [Sebastian Ruder: Tổng quan về các thuật toán tối ưu gradient descent](https://ruder.io/optimizing-gradient-descent/) - Khảo sát toàn diện các bộ tối ưu chính
- [Vì sao Momentum thực sự hiệu quả (Distill)](https://distill.pub/2017/momentum/) - Trực quan hóa tương tác động lực học của momentum
- [Adam: Phương pháp tối ưu ngẫu nhiên (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980) - Bài báo gốc giới thiệu Adam, ngắn gọn và dễ đọc
- [Trực quan hóa bề mặt hàm mất mát của mạng nơ-ron (Li và cộng sự, 2018)](https://arxiv.org/abs/1712.09913) - Bài báo trình bày sự khác biệt giữa cực tiểu sắc và cực tiểu phẳng
