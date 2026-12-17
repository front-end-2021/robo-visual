# Xác suất và Phân phối

> Xác suất là ngôn ngữ mà AI dùng để diễn đạt sự bất định.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 01-04
**Thời gian:** ~75 phút

## Mục tiêu bài học

- Tự cài đặt PMF và PDF cho các phân phối Bernoulli, categorical (phân loại), Poisson, đều và chuẩn
- Tính kỳ vọng, phương sai, và dùng Định lý Giới hạn Trung tâm để giải thích vì sao phân phối Gauss xuất hiện khắp nơi
- Xây dựng hàm softmax và log-softmax với mẹo ổn định số học (trừ đi logit lớn nhất)
- Tính hàm mất mát cross-entropy từ logits và liên hệ nó với negative log-likelihood

## Vấn đề

Một bộ phân loại trả về `[0.03, 0.91, 0.06]`. Một mô hình ngôn ngữ chọn từ tiếp theo trong 50.000 ứng viên. Một mô hình khuếch tán (diffusion) tạo ảnh bằng cách lấy mẫu từ các phân phối đã học. Tất cả đều là xác suất trong thực tế.

Mọi dự đoán mà mô hình đưa ra đều là một phân phối xác suất. Mọi hàm mất mát đều đo xem phân phối dự đoán cách phân phối thật bao xa. Mọi bước huấn luyện đều điều chỉnh tham số để một phân phối trông giống phân phối kia hơn. Không có xác suất, bạn không thể đọc nổi một bài báo ML, gỡ lỗi một mô hình, hay hiểu vì sao loss huấn luyện của bạn bị NaN.

## Khái niệm

### Biến cố, Không gian mẫu và Xác suất

Không gian mẫu $S$ là tập hợp tất cả các kết quả có thể xảy ra. Một biến cố là một tập con của không gian mẫu. Xác suất ánh xạ các biến cố tới các số nằm giữa 0 và 1.

```
Tung đồng xu:
  S = {H, T}
  P(H) = 0.5,  P(T) = 0.5

Gieo một con xúc xắc:
  S = {1, 2, 3, 4, 5, 6}
  P(chẵn) = P({2, 4, 6}) = 3/6 = 0.5
```

Ba tiên đề định nghĩa toàn bộ lý thuyết xác suất:
1. $P(A) \ge 0$ với mọi biến cố $A$
2. $P(S) = 1$ (luôn có điều gì đó xảy ra)
3. $P(A \text{ or } B) = P(A) + P(B)$ khi $A$ và $B$ không thể cùng xảy ra

Mọi thứ khác (định lý Bayes, kỳ vọng, phân phối) đều suy ra từ ba quy tắc này.

### Xác suất có điều kiện và Tính độc lập

$P(A \mid B)$ là xác suất của $A$ khi biết $B$ đã xảy ra.

```
P(A|B) = P(A và B) / P(B)

Ví dụ: bộ bài
  P(Già | Lá hình) = P(Già và Lá hình) / P(Lá hình)
                   = (4/52) / (12/52)
                   = 4/12 = 1/3
```

Hai biến cố độc lập khi biết biến cố này không cho bạn thông tin gì về biến cố kia:

```math
\begin{aligned}
\text{Độc lập:} \quad & P(A \mid B) = P(A) \\
\text{Tương đương với:} \quad & P(A \text{ and } B) = P(A) \cdot P(B)
\end{aligned}
```

Các lần tung đồng xu là độc lập. Rút bài không hoàn lại thì không.

### Hàm khối xác suất và Hàm mật độ xác suất

Biến ngẫu nhiên rời rạc có hàm khối xác suất (PMF — probability mass function). Mỗi kết quả có một xác suất cụ thể mà bạn có thể đọc trực tiếp.

```
PMF: P(X = k)

Xúc xắc cân đối:
  P(X = 1) = 1/6
  P(X = 2) = 1/6
  ...
  P(X = 6) = 1/6

  Tổng tất cả xác suất = 1
```

Biến ngẫu nhiên liên tục có hàm mật độ xác suất (PDF — probability density function). Mật độ tại một điểm đơn lẻ không phải là xác suất. Xác suất có được khi lấy tích phân mật độ trên một khoảng.

```
PDF: f(x)

P(a <= X <= b) = tích phân của f(x) từ a đến b

f(x) có thể lớn hơn 1 (là mật độ, không phải xác suất)
tích phân từ -inf đến +inf của f(x) dx = 1
```

Sự phân biệt này quan trọng trong ML. Đầu ra của bài toán phân loại là PMF (lựa chọn rời rạc). Không gian ẩn của VAE dùng PDF (liên tục).

### Các phân phối thường gặp

**Bernoulli:** một phép thử, hai kết quả. Mô hình hóa phân loại nhị phân.

```math
\begin{aligned}
P(X = 1) &= p \\
P(X = 0) &= 1 - p \\
\text{Kỳ vọng} = p, &\quad \text{Phương sai} = p(1-p)
\end{aligned}
```

**Categorical (phân loại):** một phép thử, $k$ kết quả. Mô hình hóa phân loại đa lớp (đầu ra softmax).

```math
\begin{aligned}
& P(X = i) = p_i, \quad \text{với } \textstyle\sum_i p_i = 1 \\
& \text{Ví dụ: } P(\text{mèo}) = 0.7, \quad P(\text{chó}) = 0.2, \quad P(\text{chim}) = 0.1
\end{aligned}
```

**Đều (Uniform):** mọi kết quả có khả năng như nhau. Dùng cho khởi tạo ngẫu nhiên.

```math
\begin{aligned}
\text{Rời rạc:} \quad & P(X = k) = 1/n \text{ với } k \in \lbrace 1, \ldots, n \rbrace \\
\text{Liên tục:} \quad & f(x) = 1/(b-a) \text{ với } x \in [a, b]
\end{aligned}
```

**Chuẩn (Gauss):** đường cong hình chuông. Được tham số hóa bởi kỳ vọng ($\mu$) và phương sai ($\sigma^2$).

```
f(x) = (1 / sqrt(2*pi*sigma^2)) * exp(-(x - mu)^2 / (2*sigma^2))

Phân phối chuẩn tắc: mu = 0, sigma = 1
  68% dữ liệu nằm trong khoảng 1 sigma
  95% trong khoảng 2 sigma
  99.7% trong khoảng 3 sigma
```

**Poisson:** số lần xảy ra của các biến cố hiếm trong một khoảng cố định. Mô hình hóa tần suất biến cố.

```math
\begin{aligned}
P(X = k) &= \frac{\lambda^k e^{-\lambda}}{k!} \\
\text{Kỳ vọng} = \lambda, &\quad \text{Phương sai} = \lambda
\end{aligned}
```

### Kỳ vọng và Phương sai

Kỳ vọng là kết quả trung bình có trọng số.

```math
\begin{aligned}
\text{Rời rạc:} \quad & \mathbb{E}[X] = \sum_i x_i \, P(X = x_i) \\
\text{Liên tục:} \quad & \mathbb{E}[X] = \int x \, f(x) \, dx
\end{aligned}
```

Phương sai đo độ phân tán quanh giá trị trung bình.

```math
\begin{aligned}
\mathrm{Var}(X) &= \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 \\
\text{Độ lệch chuẩn} &= \sqrt{\mathrm{Var}(X)}
\end{aligned}
```

Trong ML, kỳ vọng xuất hiện dưới dạng hàm mất mát (loss trung bình trên phân phối dữ liệu). Phương sai cho biết độ ổn định của mô hình. Phương sai gradient cao nghĩa là quá trình huấn luyện nhiễu.

### Phân phối đồng thời và Phân phối biên

Phân phối đồng thời (joint distribution) $P(X, Y)$ mô tả hai biến ngẫu nhiên cùng nhau.

Ví dụ PMF đồng thời ($X$ = thời tiết, $Y$ = ô):

| | $Y=0$ (không mang ô) | $Y=1$ (mang ô) | Biên $P(X)$ |
|---|---|---|---|
| $X=0$ (nắng) | 0.40 | 0.10 | $P(X=0) = 0.50$ |
| $X=1$ (mưa) | 0.05 | 0.45 | $P(X=1) = 0.50$ |
| **Biên $P(Y)$** | $P(Y=0) = 0.45$ | $P(Y=1) = 0.55$ | 1.00 |

Phân phối biên (marginal distribution) lấy tổng theo biến còn lại:

```math
P(X = x) = \sum_{y} P(X = x, Y = y)
```

Tổng hàng và tổng cột trong bảng trên chính là các phân phối biên.

### Vì sao phân phối chuẩn xuất hiện ở khắp nơi

Định lý Giới hạn Trung tâm (CLT): trung bình của nhiều biến ngẫu nhiên độc lập có cùng phân phối, sau khi được quy tâm và co giãn theo $\sqrt{n}$, sẽ tiến tới phân phối chuẩn, bất kể hình dạng của phân phối gốc, miễn là phương sai của nó hữu hạn. Điều tương tự cũng đúng với tổng đã được quy tâm và co giãn.

```
Gieo 1 xúc xắc:  phân phối đều (phẳng)
Trung bình 2 xúc xắc:  hình tam giác (có đỉnh)
Trung bình 30 xúc xắc: gần như đường cong chuông hoàn hảo

Điều này đúng với BẤT KỲ phân phối ban đầu nào có phương sai hữu hạn.
```

Đây là lý do:
- Sai số đo lường xấp xỉ phân phối chuẩn (nhiều nguồn nhỏ độc lập)
- Khởi tạo trọng số trong mạng nơ-ron dùng phân phối chuẩn
- Nhiễu gradient trong SGD xấp xỉ phân phối chuẩn (tổng của nhiều gradient mẫu)
- Phân phối chuẩn là phân phối có entropy cực đại với kỳ vọng và phương sai cho trước

### Log xác suất

Xác suất thô gây ra vấn đề số học. Nhân nhiều xác suất nhỏ với nhau sẽ nhanh chóng bị tràn dưới (underflow) về 0.

```math
\begin{aligned}
P(\text{câu}) &= P(\text{từ}_1) \cdot P(\text{từ}_2) \cdot \ldots \cdot P(\text{từ}_n) \\
&= 0.01 \cdot 0.003 \cdot 0.02 \cdot \ldots \\
&\to 0.0 \quad \text{(tràn dưới sau } \sim 30 \text{ số hạng)}
\end{aligned}
```

Log xác suất khắc phục điều này. Phép nhân trở thành phép cộng.

```math
\begin{aligned}
\log P(\text{câu}) &= \log P(\text{từ}_1) + \log P(\text{từ}_2) + \ldots + \log P(\text{từ}_n) \\
&= -4.6 + -5.8 + -3.9 + \ldots \\
&\to \text{số hữu hạn (không tràn dưới)}
\end{aligned}
```

Quy tắc:
- $\log(a \cdot b) = \log(a) + \log(b)$
- log xác suất luôn $\le 0$ (vì $0 < P \le 1$)
- Càng âm = càng ít khả năng xảy ra
- Hàm mất mát cross-entropy là log xác suất âm của lớp đúng

### Softmax như một phân phối xác suất

Mạng nơ-ron trả về điểm số thô (logits). Softmax chuyển chúng thành một phân phối xác suất hợp lệ.

```
softmax(z_i) = exp(z_i) / sum(exp(z_j) với mọi j)

Tính chất:
  - Mọi đầu ra nằm trong (0, 1)
  - Tổng mọi đầu ra bằng 1
  - Giữ nguyên thứ tự tương đối của đầu vào
  - exp() khuếch đại chênh lệch giữa các logit
```

Mẹo softmax: trừ đi logit lớn nhất trước khi lấy mũ để tránh tràn số (overflow).

```
z = [100, 101, 102]
exp(102) = tràn số

z_shifted = z - max(z) = [-2, -1, 0]
exp(0) = 1  (an toàn)

Cùng kết quả, không tràn số.
```

Log-softmax kết hợp softmax và log để ổn định số học. PyTorch dùng nó bên trong cho hàm mất mát cross-entropy.

### Lấy mẫu

Lấy mẫu (sampling) nghĩa là rút các giá trị ngẫu nhiên từ một phân phối. Trong ML:
- Dropout lấy mẫu ngẫu nhiên những nơ-ron sẽ bị đặt về 0
- Tăng cường dữ liệu (data augmentation) lấy mẫu các phép biến đổi ngẫu nhiên
- Mô hình ngôn ngữ lấy mẫu token tiếp theo từ phân phối dự đoán
- Mô hình khuếch tán lấy mẫu nhiễu rồi khử nhiễu dần dần

Lấy mẫu từ các phân phối bất kỳ đòi hỏi các kỹ thuật như lấy mẫu biến đổi ngược (inverse transform sampling), lấy mẫu loại bỏ (rejection sampling), hoặc mẹo tái tham số hóa (reparameterization trick, dùng trong VAE).

```figure
gaussian-pdf
```

## Xây dựng

### Bước 1: Xác suất cơ bản

```python
import math
import random

def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def combinations(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k))

def conditional_probability(p_a_and_b, p_b):
    return p_a_and_b / p_b

p_king_given_face = conditional_probability(4/52, 12/52)
print(f"P(King | Face card) = {p_king_given_face:.4f}")
```

### Bước 2: Tự cài đặt PMF và PDF

```python
def bernoulli_pmf(k, p):
    return p if k == 1 else (1 - p)

def categorical_pmf(k, probs):
    return probs[k]

def poisson_pmf(k, lam):
    return (lam ** k) * math.exp(-lam) / factorial(k)

def uniform_pdf(x, a, b):
    if a <= x <= b:
        return 1.0 / (b - a)
    return 0.0

def normal_pdf(x, mu, sigma):
    coeff = 1.0 / (sigma * math.sqrt(2 * math.pi))
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * math.exp(exponent)
```

### Bước 3: Kỳ vọng và phương sai

```python
def expected_value(values, probabilities):
    return sum(v * p for v, p in zip(values, probabilities))

def variance(values, probabilities):
    mu = expected_value(values, probabilities)
    return sum(p * (v - mu) ** 2 for v, p in zip(values, probabilities))

die_values = [1, 2, 3, 4, 5, 6]
die_probs = [1/6] * 6
mu = expected_value(die_values, die_probs)
var = variance(die_values, die_probs)
print(f"Die: E[X] = {mu:.4f}, Var(X) = {var:.4f}, SD = {var**0.5:.4f}")
```

### Bước 4: Lấy mẫu từ các phân phối

```python
def sample_bernoulli(p, n=1):
    return [1 if random.random() < p else 0 for _ in range(n)]

def sample_categorical(probs, n=1):
    cumulative = []
    total = 0
    for p in probs:
        total += p
        cumulative.append(total)
    samples = []
    for _ in range(n):
        r = random.random()
        for i, c in enumerate(cumulative):
            if r <= c:
                samples.append(i)
                break
    return samples

def sample_normal_box_muller(mu, sigma, n=1):
    samples = []
    for _ in range(n):
        u1 = random.random()
        u2 = random.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        samples.append(mu + sigma * z)
    return samples
```

### Bước 5: Softmax và log xác suất

```python
def softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    exps = [math.exp(z) for z in shifted]
    total = sum(exps)
    return [e / total for e in exps]

def log_softmax(logits):
    max_logit = max(logits)
    shifted = [z - max_logit for z in logits]
    log_sum_exp = max_logit + math.log(sum(math.exp(z) for z in shifted))
    return [z - log_sum_exp for z in logits]

def cross_entropy_loss(logits, target_index):
    log_probs = log_softmax(logits)
    return -log_probs[target_index]
```

### Bước 6: Minh họa Định lý Giới hạn Trung tâm

```python
def demonstrate_clt(dist_fn, n_samples, n_averages):
    averages = []
    for _ in range(n_averages):
        samples = [dist_fn() for _ in range(n_samples)]
        averages.append(sum(samples) / len(samples))
    return averages
```

### Bước 7: Trực quan hóa

```python
import matplotlib.pyplot as plt

xs = [mu + sigma * (i - 500) / 100 for i in range(1001)]
ys = [normal_pdf(x, mu, sigma) for x, mu, sigma in ...]
plt.plot(xs, ys)
```

Bản cài đặt đầy đủ kèm mọi hình trực quan nằm trong `code/probability.py`.

## Sử dụng

Với NumPy và SciPy, mọi thứ ở trên chỉ cần một dòng:

```python
import numpy as np
from scipy import stats

normal = stats.norm(loc=0, scale=1)
samples = normal.rvs(size=10000)
print(f"Mean: {np.mean(samples):.4f}, Std: {np.std(samples):.4f}")
print(f"P(X < 1.96) = {normal.cdf(1.96):.4f}")

logits = np.array([2.0, 1.0, 0.1])
from scipy.special import softmax, log_softmax
probs = softmax(logits)
log_probs = log_softmax(logits)
print(f"Softmax: {probs}")
print(f"Log-softmax: {log_probs}")
```

Bạn đã tự xây dựng những thứ này từ đầu. Giờ bạn biết các lời gọi thư viện đang làm gì.

## Bài tập

1. Cài đặt lấy mẫu biến đổi ngược cho phân phối mũ. Kiểm chứng bằng cách lấy mẫu 10.000 giá trị và so sánh histogram với PDF thật.

2. Xây dựng bảng phân phối đồng thời cho hai con xúc xắc không cân đối. Tính các phân phối biên và kiểm tra xem hai con xúc xắc có độc lập không.

3. Tính hàm mất mát cross-entropy cho một bộ phân loại 5 lớp trả về logits `[2.0, 0.5, -1.0, 3.0, 0.1]` khi lớp đúng có chỉ số 3. Sau đó kiểm chứng đáp án bằng `nn.CrossEntropyLoss` của PyTorch.

4. Viết một hàm nhận vào danh sách log xác suất và trả về chuỗi có khả năng cao nhất, tổng log xác suất, và xác suất thô tương ứng. Thử nghiệm với một câu 50 từ, trong đó mỗi từ có xác suất 0.01.

### Gợi ý

**Bài 1.** Rút `u` từ phân phối đều và trả về $-\ln(1 - u) / \lambda$. Kiểm tra rằng trung bình mẫu gần với $1/\lambda$ và các cột histogram bám theo $\lambda e^{-\lambda x}$.

**Bài 2.** Điền một bảng 6x6 trong đó mỗi ô là một xác suất và tổng tất cả các ô bằng 1, rồi gọi `joint_to_marginals`. Dùng `check_independence`: hai con xúc xắc chỉ độc lập khi mọi ô đều bằng tích của hai phân phối biên tương ứng.

**Bài 3.** Áp dụng `softmax` lên các logit và lấy $-\ln$ của xác suất tại chỉ số 3. Kết quả phải gần 0.421, là giá trị mà `nn.CrossEntropyLoss` cho ra với cùng logits và nhãn đích.

**Bài 4.** Cộng các log xác suất; đừng nhân các xác suất thô. Với 50 từ có xác suất 0.01, tổng phải bằng $50 \ln(0.01) \approx -230.26$, và xác suất thô là $10^{-100}$.

## Thuật ngữ chính

| Thuật ngữ | Cách nói thông thường | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Không gian mẫu (Sample space) | "Mọi khả năng" | Tập $S$ gồm mọi kết quả có thể của một phép thử |
| PMF | "Hàm xác suất" | Hàm cho xác suất chính xác của từng kết quả rời rạc, tổng bằng 1 |
| PDF | "Đường cong xác suất" | Hàm mật độ cho biến liên tục. Lấy tích phân trên một khoảng để có xác suất |
| Xác suất có điều kiện (Conditional probability) | "Xác suất khi biết điều gì đó" | $P(A \mid B) = P(A \text{ and } B) / P(B)$. Nền tảng của tư duy Bayes và định lý Bayes |
| Tính độc lập (Independence) | "Chúng không ảnh hưởng nhau" | $P(A \text{ and } B) = P(A) \cdot P(B)$. Biết biến cố này không cho thông tin gì về biến cố kia |
| Kỳ vọng (Expected value) | "Giá trị trung bình" | Tổng có trọng số xác suất của mọi kết quả. Hàm mất mát là một kỳ vọng |
| Phương sai (Variance) | "Mức độ phân tán" | Kỳ vọng của bình phương độ lệch so với trung bình. Phương sai cao = ước lượng nhiễu, không ổn định |
| Phân phối chuẩn (Normal distribution) | "Đường cong chuông" | $f(x) = (1/\sqrt{2\pi\sigma^2}) \cdot \exp(-(x-\mu)^2/(2\sigma^2))$. Xuất hiện khắp nơi nhờ CLT |
| Định lý Giới hạn Trung tâm (Central Limit Theorem) | "Trung bình trở thành chuẩn" | Trung bình đã quy tâm và co giãn của nhiều mẫu độc lập hội tụ về phân phối chuẩn, với mọi nguồn có phương sai hữu hạn |
| Phân phối đồng thời (Joint distribution) | "Hai biến cùng lúc" | $P(X, Y)$ mô tả xác suất của mọi tổ hợp kết quả của $X$ và $Y$ |
| Phân phối biên (Marginal distribution) | "Lấy tổng theo biến còn lại" | $P(X) = \sum_y P(X, Y)$. Khôi phục phân phối của một biến từ phân phối đồng thời |
| Log xác suất (Log probability) | "Log của xác suất" | $\log P(x)$. Biến tích thành tổng, tránh tràn dưới số học trong các chuỗi dài |
| Softmax | "Biến điểm số thành xác suất" | $\text{softmax}(z_i) = \exp(z_i) / \sum_j \exp(z_j)$. Ánh xạ các logit thực thành một phân phối xác suất hợp lệ |
| Cross-entropy | "Hàm mất mát" | $-\sum p_{\text{true}} \cdot \log(p_{\text{predicted}})$. Đo mức khác biệt giữa hai phân phối. Càng thấp càng tốt |
| Logits | "Đầu ra thô của mô hình" | Điểm số chưa chuẩn hóa trước softmax. Được đặt tên theo hàm logistic |
| Lấy mẫu (Sampling) | "Rút giá trị ngẫu nhiên" | Sinh giá trị theo một phân phối xác suất. Đây là cách mô hình sinh ra đầu ra |

## Tài liệu đọc thêm

- [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) - chứng minh trực quan vì sao trung bình trở thành phân phối chuẩn
- [Stanford CS229 Probability Review](https://cs229.stanford.edu/section/cs229-prob.pdf) - tài liệu tham khảo ngắn gọn bao quát mọi nội dung ở đây và hơn thế
- [The Log-Sum-Exp Trick](https://gregorygundersen.com/blog/2020/02/09/log-sum-exp/) - vì sao ổn định số học quan trọng và cách đạt được nó
