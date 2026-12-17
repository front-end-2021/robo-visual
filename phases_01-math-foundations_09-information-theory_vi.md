# Lý thuyết thông tin

> Lý thuyết thông tin đo lường mức độ bất ngờ. Các hàm mất mát được xây dựng dựa trên nó.

**Loại:** Học
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 06 (Xác suất)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Tính entropy, cross-entropy và KL divergence từ đầu và giải thích mối quan hệ giữa chúng
- Chứng minh vì sao việc cực tiểu hóa cross-entropy loss tương đương với cực đại hóa log-likelihood
- Tính thông tin tương hỗ (mutual information) giữa các đặc trưng và biến mục tiêu để xếp hạng mức độ quan trọng của đặc trưng
- Giải thích perplexity như kích thước từ vựng hiệu dụng mà một mô hình ngôn ngữ lựa chọn

## Vấn đề

Bạn gọi `CrossEntropyLoss()` trong mọi mô hình phân loại mà bạn huấn luyện. Bạn thấy "perplexity" trong mọi bài báo về mô hình ngôn ngữ. Bạn đọc về KL divergence trong VAE, distillation và RLHF. Đây không phải những khái niệm rời rạc. Chúng đều là cùng một ý tưởng khoác những chiếc áo khác nhau.

Lý thuyết thông tin cho bạn ngôn ngữ để suy luận về sự bất định, nén dữ liệu và dự đoán. Claude Shannon phát minh ra nó vào năm 1948 để giải quyết các bài toán truyền thông. Hóa ra, huấn luyện một mạng nơ-ron cũng là một bài toán truyền thông: mô hình đang cố truyền nhãn đúng qua một kênh nhiễu là các trọng số đã học.

Bài học này xây dựng mọi công thức từ đầu để bạn thấy chúng đến từ đâu và vì sao chúng hoạt động.

## Khái niệm

### Lượng thông tin (Mức độ bất ngờ)

Khi một điều khó xảy ra lại xảy ra, nó mang nhiều thông tin hơn. Đồng xu rơi mặt ngửa? Không có gì bất ngờ. Trúng xổ số? Rất bất ngờ.

Lượng thông tin của một sự kiện có xác suất $p$ là:

```math
I(x) = -\log(p(x))
```

Dùng log cơ số 2 cho ra đơn vị bit. Dùng log tự nhiên cho ra đơn vị nat. Cùng một ý tưởng, khác đơn vị.

```
Sự kiện                 Xác suất    Mức bất ngờ (bit)
Xu cân đối ra mặt ngửa  0.5         1.0
Tung xúc xắc ra số 6    0.167       2.58
Sự kiện 1/1000          0.001       9.97
Sự kiện chắc chắn       1.0         0.0
```

Các sự kiện chắc chắn mang lượng thông tin bằng không. Bạn đã biết chúng sẽ xảy ra.

### Entropy (Mức bất ngờ trung bình)

Entropy là mức bất ngờ kỳ vọng trên tất cả các kết quả có thể có của một phân phối.

```math
H(P) = -\sum_{x} p(x) \log(p(x))
```

Một đồng xu cân đối có entropy cực đại đối với biến nhị phân: 1 bit. Một đồng xu lệch (99% ngửa) có entropy thấp: 0.08 bit. Bạn đã biết điều gì sẽ xảy ra, nên mỗi lần tung gần như không cho bạn biết thêm gì.

```math
\begin{aligned}
\text{Đồng xu cân đối:} \quad & H = -(0.5 \log_2(0.5) + 0.5 \log_2(0.5)) = 1.0 \text{ bit} \\
\text{Đồng xu lệch:} \quad & H = -(0.99 \log_2(0.99) + 0.01 \log_2(0.01)) = 0.08 \text{ bit}
\end{aligned}
```

Entropy đo lường sự bất định không thể giảm bớt của một phân phối. Bạn không thể nén dữ liệu xuống dưới mức đó.

### Cross-Entropy (Hàm mất mát bạn dùng mỗi ngày)

Cross-entropy đo mức bất ngờ trung bình khi bạn dùng phân phối $Q$ để mã hóa các sự kiện thực chất đến từ phân phối $P$.

```math
H(P, Q) = -\sum_{x} p(x) \log(q(x))
```

$P$ là phân phối thật (các nhãn). $Q$ là các dự đoán của mô hình. Nếu $Q$ khớp hoàn hảo với $P$, cross-entropy bằng entropy. Bất kỳ sự sai lệch nào cũng làm nó lớn hơn.

Trong bài toán phân loại, $P$ là một vector one-hot (lớp đúng có xác suất 1, mọi lớp khác bằng 0). Điều này đơn giản hóa cross-entropy thành:

```math
H(P, Q) = -\log(q(\text{true\_class}))
```

Đó là toàn bộ công thức cross-entropy loss cho bài toán phân loại. Hãy cực đại hóa xác suất dự đoán của lớp đúng.

### KL Divergence (Khoảng cách giữa các phân phối)

KL divergence đo lượng bất ngờ dư thêm mà bạn phải chịu khi dùng $Q$ thay cho $P$.

```math
\begin{aligned}
D_{KL}(P \,\|\, Q) &= \sum_{x} p(x) \log(p(x) / q(x)) \\
&= H(P, Q) - H(P)
\end{aligned}
```

Cross-entropy bằng entropy cộng KL divergence. Vì entropy của phân phối thật là hằng số trong quá trình huấn luyện, nên cực tiểu hóa cross-entropy cũng giống như cực tiểu hóa KL divergence. Bạn đang đẩy phân phối của mô hình tiến về phía phân phối thật.

KL divergence không đối xứng: $D_{KL}(P \Vert Q) \ne D_{KL}(Q \Vert P)$. Nó không phải là một metric khoảng cách đúng nghĩa.

### Thông tin tương hỗ (Mutual Information)

Thông tin tương hỗ đo việc biết một biến cho bạn biết được bao nhiêu về biến kia.

```math
\begin{aligned}
I(X; Y) &= H(X) - H(X \mid Y) \\
&= H(X) + H(Y) - H(X, Y)
\end{aligned}
```

Nếu $X$ và $Y$ độc lập, thông tin tương hỗ bằng không. Biết biến này không cho bạn biết gì về biến kia. Nếu chúng tương quan hoàn hảo, thông tin tương hỗ bằng entropy của một trong hai biến.

Trong lựa chọn đặc trưng, thông tin tương hỗ cao giữa một đặc trưng và biến mục tiêu nghĩa là đặc trưng đó hữu ích. Thông tin tương hỗ thấp nghĩa là nó chỉ là nhiễu.

### Entropy có điều kiện (Conditional Entropy)

$H(Y \mid X)$ đo mức bất định còn lại về $Y$ sau khi bạn quan sát $X$.

```math
H(Y \mid X) = H(X,Y) - H(X)
```

Hai trường hợp cực đoan:
- Nếu $X$ hoàn toàn xác định $Y$, thì $H(Y \mid X) = 0$. Biết $X$ loại bỏ toàn bộ sự bất định về $Y$. Ví dụ: $X$ = nhiệt độ theo độ C, $Y$ = nhiệt độ theo độ F.
- Nếu $X$ không cho bạn biết gì về $Y$, thì $H(Y \mid X) = H(Y)$. Biết $X$ không làm giảm sự bất định của bạn chút nào. Ví dụ: $X$ = kết quả tung đồng xu, $Y$ = thời tiết ngày mai.

Entropy có điều kiện luôn không âm và không bao giờ vượt quá $H(Y)$:

```math
0 \le H(Y \mid X) \le H(Y)
```

Trong học máy, entropy có điều kiện xuất hiện trong cây quyết định. Ở mỗi lần phân tách, thuật toán chọn đặc trưng $X$ làm cực tiểu $H(Y \mid X)$ -- tức là đặc trưng loại bỏ được nhiều sự bất định nhất về nhãn $Y$.

### Entropy đồng thời (Joint Entropy)

$H(X,Y)$ là entropy của phân phối đồng thời của $X$ và $Y$ cùng nhau.

```math
H(X,Y) = -\sum_{x} \sum_{y} p(x,y) \log(p(x,y))
```

Tính chất quan trọng:

```math
H(X,Y) \le H(X) + H(Y)
```

Dấu bằng xảy ra khi $X$ và $Y$ độc lập. Nếu chúng chia sẻ thông tin, entropy đồng thời nhỏ hơn tổng các entropy riêng lẻ. Phần entropy "bị thiếu" chính xác là thông tin tương hỗ.

```mermaid
graph TD
    subgraph "Biểu đồ Venn thông tin"
        direction LR
        HX["H(X)"]
        HY["H(Y)"]
        MI["I(X;Y)<br/>Thông tin<br/>tương hỗ"]
        HXgY["H(X|Y)<br/>= H(X) - I(X;Y)"]
        HYgX["H(Y|X)<br/>= H(Y) - I(X;Y)"]
        HXY["H(X,Y) = H(X) + H(Y) - I(X;Y)"]
    end

    HXgY --- MI
    MI --- HYgX
    HX -.- HXgY
    HX -.- MI
    HY -.- MI
    HY -.- HYgX
    HXY -.- HXgY
    HXY -.- MI
    HXY -.- HYgX
```

Các mối quan hệ:
- $H(X,Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)$
- $I(X;Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$
- $H(X,Y) = H(X) + H(Y) - I(X;Y)$

### Thông tin tương hỗ (Đi sâu)

Thông tin tương hỗ $I(X;Y)$ định lượng mức độ mà việc biết một biến làm giảm sự bất định về biến kia.

```math
\begin{aligned}
I(X;Y) &= H(X) - H(X \mid Y) \\
&= H(Y) - H(Y \mid X) \\
&= H(X) + H(Y) - H(X,Y) \\
&= \sum_{x} \sum_{y} p(x,y) \log\left(\frac{p(x,y)}{p(x) \, p(y)}\right)
\end{aligned}
```

Các tính chất:
- $I(X;Y) \ge 0$ luôn luôn đúng. Bạn không bao giờ mất thông tin khi quan sát một điều gì đó.
- $I(X;Y) = 0$ khi và chỉ khi $X$ và $Y$ độc lập.
- $I(X;Y) = I(Y;X)$. Nó đối xứng, không giống KL divergence.
- $I(X;X) = H(X)$. Một biến chia sẻ toàn bộ thông tin của nó với chính nó.

**Thông tin tương hỗ cho việc lựa chọn đặc trưng.** Trong ML, bạn muốn những đặc trưng mang nhiều thông tin về biến mục tiêu. Thông tin tương hỗ cho bạn một cách có nguyên tắc để xếp hạng các đặc trưng:

1. Với mỗi đặc trưng $X_i$, tính $I(X_i; Y)$ trong đó $Y$ là biến mục tiêu.
2. Xếp hạng các đặc trưng theo điểm MI.
3. Giữ lại $k$ đặc trưng hàng đầu.

Cách này áp dụng được cho mọi kiểu quan hệ giữa đặc trưng và biến mục tiêu -- tuyến tính, phi tuyến, đơn điệu hay không. Hệ số tương quan Pearson chỉ bắt được các quan hệ tuyến tính. MI bắt được mọi kiểu phụ thuộc, nhưng với dữ liệu hữu hạn, ước lượng của nó cần đủ số mẫu và cách chia khoảng (binning) hợp lý.

| Phương pháp | Phát hiện | Chi phí tính toán | Xử lý biến phân loại? |
|--------|---------|-------------------|---------------------|
| Tương quan Pearson | Quan hệ tuyến tính | $O(n)$ | Không |
| Tương quan Spearman | Quan hệ đơn điệu | $O(n \log n)$ | Không |
| Thông tin tương hỗ | Mọi sự phụ thuộc thống kê | $O(n \log n)$ khi dùng binning | Có |

### Làm mượt nhãn (Label Smoothing) và Cross-Entropy

Phân loại chuẩn dùng các mục tiêu cứng (hard target): [0, 0, 1, 0]. Lớp đúng nhận xác suất 1, mọi lớp khác nhận 0. Làm mượt nhãn thay chúng bằng các mục tiêu mềm (soft target):

```math
\text{soft\_target} = (1 - \epsilon) \cdot \text{hard\_target} + \epsilon / \text{num\_classes}
```

Với $\epsilon = 0.1$ và 4 lớp:
- Mục tiêu cứng:  [0, 0, 1, 0]
- Mục tiêu mềm:   [0.025, 0.025, 0.925, 0.025]

Từ góc nhìn lý thuyết thông tin, làm mượt nhãn làm tăng entropy của phân phối mục tiêu. Các mục tiêu one-hot cứng có entropy 0 -- không có sự bất định nào. Các mục tiêu mềm có entropy dương.

Vì sao điều này hữu ích:
- Ngăn mô hình đẩy các logit đến giá trị cực đoan (cần logit vô hạn để khớp hoàn hảo với mục tiêu one-hot dưới cross-entropy)
- Đóng vai trò điều chuẩn (regularization): mô hình không thể tự tin 100%
- Cải thiện hiệu chuẩn (calibration): xác suất dự đoán phản ánh sự bất định thực tế tốt hơn
- Giảm khoảng cách giữa hành vi lúc huấn luyện và lúc suy luận

Cross-entropy loss khi có làm mượt nhãn trở thành:

```math
L = (1 - \epsilon) \cdot \text{CE}(\text{hard\_target}, \text{prediction}) + \epsilon \cdot H_{\text{uniform}}(\text{prediction})
```

Số hạng thứ hai phạt các dự đoán lệch xa phân phối đều -- một sự điều chuẩn trực tiếp lên mức độ tự tin.

### Vì sao Cross-Entropy là hàm mất mát phân loại

Ba góc nhìn, cùng một kết luận.

**Góc nhìn lý thuyết thông tin.** Cross-entropy đo bạn lãng phí bao nhiêu bit khi dùng phân phối của mô hình thay cho phân phối thật. Cực tiểu hóa nó khiến mô hình của bạn trở thành bộ mã hóa hiệu quả nhất của thực tại.

**Góc nhìn cực đại hóa likelihood (maximum likelihood).** Với $N$ mẫu huấn luyện có các lớp thật $y_i$:

```math
\begin{aligned}
\text{Likelihood} &= \prod_i q(y_i) \\
\text{Log-likelihood} &= \sum_i \log(q(y_i)) \\
\text{Negative log-likelihood} &= -\sum_i \log(q(y_i))
\end{aligned}
```

Dòng cuối cùng đó chính là cross-entropy loss. Cực tiểu hóa cross-entropy = cực đại hóa likelihood của dữ liệu huấn luyện dưới mô hình của bạn.

**Góc nhìn gradient.** Gradient của cross-entropy theo các logit đơn giản là (dự đoán - thật). Gọn gàng, ổn định và tính toán nhanh. Đây là lý do nó kết hợp hoàn hảo với softmax.

### Bit và Nat

Điểm khác biệt duy nhất là cơ số của log.

```
log cơ số 2   -> bit      (truyền thống của lý thuyết thông tin)
log cơ số e   -> nat      (quy ước trong học máy)
log cơ số 10  -> hartley  (hiếm khi dùng)
```

1 nat = $1/\ln(2)$ bit = 1.4427 bit. PyTorch và TensorFlow mặc định dùng log tự nhiên (nat).

### Perplexity

Perplexity là hàm mũ của cross-entropy. Nó cho bạn biết số lựa chọn hiệu dụng, có khả năng như nhau, mà mô hình đang phân vân giữa chúng.

```math
\begin{aligned}
\text{Perplexity} &= 2^{H(P,Q)} \quad \text{(nếu dùng bit)} \\
\text{Perplexity} &= e^{H(P,Q)} \quad \text{(nếu dùng nat)}
\end{aligned}
```

Một mô hình ngôn ngữ có perplexity 50 thì, tính trung bình, bối rối như thể nó phải chọn đồng đều trong 50 token tiếp theo có thể có. Càng thấp càng tốt.

GPT-2 đạt perplexity ~30 trên các bộ benchmark phổ biến. Các mô hình hiện đại ở mức một chữ số đối với các miền được biểu diễn tốt.

```figure
entropy-kl
```

## Xây dựng

### Bước 1: Lượng thông tin và entropy

```python
import math

def information_content(p, base=2):
    if p <= 0 or p > 1:
        return float('inf') if p <= 0 else 0.0
    return -math.log(p) / math.log(base)

def entropy(probs, base=2):
    return sum(
        p * information_content(p, base)
        for p in probs if p > 0
    )

fair_coin = [0.5, 0.5]
biased_coin = [0.99, 0.01]
fair_die = [1/6] * 6

print(f"Fair coin entropy:   {entropy(fair_coin):.4f} bits")
print(f"Biased coin entropy: {entropy(biased_coin):.4f} bits")
print(f"Fair die entropy:    {entropy(fair_die):.4f} bits")
```

### Bước 2: Cross-entropy và KL divergence

```python
def cross_entropy(p, q, base=2):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            total += pi * (-math.log(qi) / math.log(base))
    return total

def kl_divergence(p, q, base=2):
    return cross_entropy(p, q, base) - entropy(p, base)

true_dist = [0.7, 0.2, 0.1]
good_model = [0.6, 0.25, 0.15]
bad_model = [0.1, 0.1, 0.8]

print(f"Entropy of true dist:     {entropy(true_dist):.4f} bits")
print(f"CE (good model):          {cross_entropy(true_dist, good_model):.4f} bits")
print(f"CE (bad model):           {cross_entropy(true_dist, bad_model):.4f} bits")
print(f"KL divergence (good):     {kl_divergence(true_dist, good_model):.4f} bits")
print(f"KL divergence (bad):      {kl_divergence(true_dist, bad_model):.4f} bits")
```

### Bước 3: Cross-entropy làm hàm mất mát phân loại

```python
def softmax(logits):
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def cross_entropy_loss(true_class, logits):
    probs = softmax(logits)
    return -math.log(probs[true_class])

logits = [2.0, 1.0, 0.1]
true_class = 0

probs = softmax(logits)
loss = cross_entropy_loss(true_class, logits)

print(f"Logits:      {logits}")
print(f"Softmax:     {[f'{p:.4f}' for p in probs]}")
print(f"True class:  {true_class}")
print(f"Loss:        {loss:.4f} nats")
print(f"Perplexity:  {math.exp(loss):.2f}")
```

### Bước 4: Cross-entropy bằng negative log-likelihood

```python
import random

random.seed(42)

n_samples = 1000
n_classes = 3
true_labels = [random.randint(0, n_classes - 1) for _ in range(n_samples)]
model_logits = [[random.gauss(0, 1) for _ in range(n_classes)] for _ in range(n_samples)]

ce_loss = sum(
    cross_entropy_loss(label, logits)
    for label, logits in zip(true_labels, model_logits)
) / n_samples

nll = -sum(
    math.log(softmax(logits)[label])
    for label, logits in zip(true_labels, model_logits)
) / n_samples

print(f"Cross-entropy loss:      {ce_loss:.6f}")
print(f"Negative log-likelihood: {nll:.6f}")
print(f"Difference:              {abs(ce_loss - nll):.2e}")
```

### Bước 5: Thông tin tương hỗ

```python
def mutual_information(joint_probs, base=2):
    rows = len(joint_probs)
    cols = len(joint_probs[0])

    margin_x = [sum(joint_probs[i][j] for j in range(cols)) for i in range(rows)]
    margin_y = [sum(joint_probs[i][j] for i in range(rows)) for j in range(cols)]

    mi = 0.0
    for i in range(rows):
        for j in range(cols):
            pxy = joint_probs[i][j]
            if pxy > 0:
                mi += pxy * math.log(pxy / (margin_x[i] * margin_y[j])) / math.log(base)
    return mi

independent = [[0.25, 0.25], [0.25, 0.25]]
dependent = [[0.45, 0.05], [0.05, 0.45]]

print(f"MI (independent): {mutual_information(independent):.4f} bits")
print(f"MI (dependent):   {mutual_information(dependent):.4f} bits")
```

## Ứng dụng

Các khái niệm tương tự dùng NumPy, theo cách bạn sẽ dùng chúng trong thực tế:

```python
import numpy as np

def np_entropy(p):
    p = np.asarray(p, dtype=float)
    mask = p > 0
    result = np.zeros_like(p)
    result[mask] = p[mask] * np.log(p[mask])
    return -result.sum()

def np_cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return -(p[mask] * np.log(q[mask])).sum()

def np_kl_divergence(p, q):
    return np_cross_entropy(p, q) - np_entropy(p)

true = np.array([0.7, 0.2, 0.1])
pred = np.array([0.6, 0.25, 0.15])
print(f"Entropy:    {np_entropy(true):.4f} nats")
print(f"Cross-ent:  {np_cross_entropy(true, pred):.4f} nats")
print(f"KL div:     {np_kl_divergence(true, pred):.4f} nats")
```

Bạn vừa tự xây dựng từ đầu những gì `torch.nn.CrossEntropyLoss()` thực hiện bên trong. Giờ bạn đã hiểu vì sao hàm mất mát giảm trong quá trình huấn luyện: phân phối dự đoán của mô hình đang tiến gần hơn đến phân phối thật, được đo bằng nat thông tin bị lãng phí.

## Bài tập

1. Tính entropy của bảng chữ cái tiếng Anh với giả định phân phối đều (26 chữ cái). Sau đó ước lượng nó bằng tần suất chữ cái thực tế. Giá trị nào cao hơn và vì sao?

2. Một mô hình xuất ra các logit [5.0, 2.0, 0.5] cho một mẫu có lớp thật là 1. Hãy tính cross-entropy loss bằng tay, rồi kiểm chứng bằng hàm `cross_entropy_loss` của bạn. Những logit nào sẽ cho loss bằng không?

3. Chứng minh rằng KL divergence không đối xứng. Chọn hai phân phối $P$ và $Q$ rồi tính $D_{KL}(P \Vert Q)$ và $D_{KL}(Q \Vert P)$. Giải thích vì sao chúng khác nhau.

4. Xây dựng một hàm tính perplexity cho một chuỗi các dự đoán token. Với một danh sách các cặp (true_token_index, predicted_logits), hãy trả về perplexity của chuỗi đó.

### Gợi ý

**Bài tập 1.** Gọi `entropy` với 26 xác suất bằng nhau; kết quả phải là $\log_2 26 \approx 4.70$ bit. Tần suất chữ cái thực tế không đều, nên entropy khi dùng chúng phải thấp hơn.

**Bài tập 2.** Tính `softmax` của các logit, sau đó lấy $-\ln$ của xác suất tại chỉ số 1, rồi so sánh với `cross_entropy_loss(1, logits)`; cả hai đều phải xấp xỉ 3.06. Loss chỉ tiến về 0 khi logit của lớp 1 lớn hơn nhiều so với hai logit còn lại.

**Bài tập 3.** Dùng hai phân phối nhỏ có hình dạng khác nhau, ví dụ $P = [0.9, 0.1]$ và $Q = [0.5, 0.5]$, rồi gọi `kl_divergence` theo cả hai thứ tự. Hai giá trị phải khác nhau, vì mỗi chiều gán trọng số cho tỉ số log bằng một phân phối khác nhau.

**Bài tập 4.** Với mỗi cặp, tính `cross_entropy_loss(true_token_index, predicted_logits)`, lấy trung bình, rồi truyền vào `perplexity`. Kiểm tra với các logit đều trên $V$ token: perplexity phải bằng $V$.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Thực chất nó có nghĩa là |
|------|----------------|----------------------|
| Information content (lượng thông tin) | "Mức bất ngờ" | Số bit (hoặc nat) cần để mã hóa một sự kiện: $-\log(p)$ |
| Entropy | "Độ ngẫu nhiên" | Mức bất ngờ trung bình trên tất cả các kết quả của một phân phối. Đo sự bất định không thể giảm bớt. |
| Cross-entropy | "Hàm mất mát" | Mức bất ngờ trung bình khi dùng phân phối mô hình $Q$ để mã hóa các sự kiện từ phân phối thật $P$. |
| KL divergence | "Khoảng cách giữa các phân phối" | Số bit dư thừa bị lãng phí khi dùng $Q$ thay cho $P$. Bằng cross-entropy trừ entropy. Không đối xứng. |
| Mutual information (thông tin tương hỗ) | "X và Y liên quan với nhau đến mức nào" | Mức giảm sự bất định về $X$ khi biết $Y$. Bằng không nghĩa là độc lập. |
| Softmax | "Biến logit thành xác suất" | Lấy hàm mũ rồi chuẩn hóa. Ánh xạ mọi vector giá trị thực thành một phân phối xác suất hợp lệ. |
| Perplexity | "Mô hình đang bối rối đến mức nào" | Hàm mũ của cross-entropy. Kích thước từ vựng hiệu dụng mà mô hình đang chọn ở mỗi bước. |
| Bit | "Đơn vị của Shannon" | Thông tin được đo bằng log cơ số 2. Một bit giải quyết một lần tung đồng xu cân đối. |
| Nat | "Đơn vị của ML" | Thông tin được đo bằng log tự nhiên. PyTorch và TensorFlow mặc định dùng đơn vị này. |
| Negative log-likelihood | "NLL loss" | Giống hệt cross-entropy loss đối với nhãn one-hot. Cực tiểu hóa nó là cực đại hóa xác suất của các dự đoán đúng. |

## Đọc thêm

- [Shannon 1948: A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) - bài báo gốc, đến nay vẫn dễ đọc
- [Visual Information Theory (Chris Olah)](https://colah.github.io/posts/2015-09-Visual-Information/) - lời giải thích trực quan tốt nhất về entropy và KL divergence
- [PyTorch CrossEntropyLoss docs](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) - cách framework triển khai những gì bạn vừa xây dựng
