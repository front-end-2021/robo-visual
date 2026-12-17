# Số phức cho AI

> Căn bậc hai của -1 không hề "ảo". Nó là chìa khóa của các phép quay, tần số và một nửa của lĩnh vực xử lý tín hiệu.

**Loại:** Bài học
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 01-04 (đại số tuyến tính, giải tích)
**Thời lượng:** ~60 phút

## Mục tiêu học tập

- Thực hiện các phép toán số phức (cộng, nhân, chia, liên hợp) ở cả dạng chữ nhật lẫn dạng cực
- Áp dụng công thức Euler để chuyển đổi giữa hàm mũ phức và hàm lượng giác
- Cài đặt Biến đổi Fourier Rời rạc bằng các căn của đơn vị
- Giải thích cách các phép quay phức là nền tảng của RoPE và mã hóa vị trí dạng sin trong transformer

## Vấn đề

Bạn mở một bài báo về biến đổi Fourier và thấy `i` ở khắp mọi nơi. Bạn nhìn vào mã hóa vị trí của transformer và thấy `sin` và `cos` ở những tần số khác nhau -- chính là phần thực và phần ảo của các hàm mũ phức. Bạn đọc về điện toán lượng tử và thấy mọi thứ được diễn đạt trong không gian vector phức.

Số phức nghe có vẻ trừu tượng. Một hệ số được dựng lên trên căn bậc hai của -1 nghe như một mẹo toán học. Nhưng đó không phải là mẹo. Đó là ngôn ngữ tự nhiên của các phép quay và dao động. Mỗi khi có thứ gì đó quay, rung hay dao động, số phức chính là công cụ đúng đắn.

Không hiểu số phức, bạn không thể hiểu Biến đổi Fourier Rời rạc. Bạn không thể hiểu FFT. Bạn không thể hiểu cách RoPE (Rotary Position Embedding -- mã hóa vị trí bằng phép quay) hoạt động trong các mô hình ngôn ngữ hiện đại. Bạn không thể hiểu vì sao mã hóa vị trí dạng sin trong bài báo Transformer gốc lại dùng những tần số mà nó dùng.

Bài học này xây dựng số học phức từ đầu, kết nối nó với hình học và chỉ cho bạn chính xác nơi số phức xuất hiện trong học máy.

## Khái niệm

### Số phức là gì?

Một số phức có hai phần: phần thực và phần ảo.

```
z = a + bi

trong đó:
  a là phần thực
  b là phần ảo
  i là đơn vị ảo, được định nghĩa bởi i^2 = -1
```

Chỉ vậy thôi. Bạn mở rộng trục số thành một mặt phẳng. Các số thực nằm trên một trục. Các số ảo nằm trên trục kia. Mỗi số phức là một điểm trong mặt phẳng này.

### Số học phức

**Phép cộng.** Cộng các phần thực với nhau, cộng các phần ảo với nhau.

```math
\begin{aligned}
(a + bi) + (c + di) &= (a + c) + (b + d)i \\[4pt]
\text{Ví dụ: } (3 + 2i) + (1 + 4i) &= 4 + 6i
\end{aligned}
```

**Phép nhân.** Dùng tính chất phân phối và nhớ rằng $i^2 = -1$.

```math
\begin{aligned}
(a + bi)(c + di) &= ac + adi + bci + bdi^2 \\
&= ac + adi + bci - bd \\
&= (ac - bd) + (ad + bc)i \\[8pt]
\text{Ví dụ: } (3 + 2i)(1 + 4i) &= 3 + 12i + 2i + 8i^2 \\
&= 3 + 14i - 8 \\
&= -5 + 14i
\end{aligned}
```

**Liên hợp.** Đổi dấu phần ảo.

```math
\text{liên hợp của } (a + bi) = a - bi
```

Tích của một số phức với liên hợp của nó luôn là số thực:

```math
(a + bi)(a - bi) = a^2 + b^2
```

**Phép chia.** Nhân cả tử số và mẫu số với liên hợp của mẫu số.

```math
\frac{a + bi}{c + di} = \frac{(a + bi)(c - di)}{c^2 + d^2}
```

Phép này loại bỏ phần ảo khỏi mẫu số, cho bạn một số phức gọn gàng.

### Mặt phẳng phức

Mặt phẳng phức ánh xạ mỗi số phức tới một điểm trong không gian 2D. Trục ngang là trục thực, trục dọc là trục ảo.

```
z = 3 + 2i  tương ứng với điểm (3, 2)
z = -1 + 0i tương ứng với điểm (-1, 0) trên trục thực
z = 0 + 4i  tương ứng với điểm (0, 4) trên trục ảo
```

Một số phức đồng thời là một điểm và một vector tính từ gốc tọa độ. Cách hiểu kép này chính là điều khiến số phức trở nên hữu ích cho hình học.

### Dạng cực

Mọi điểm trong mặt phẳng đều có thể được mô tả bằng khoảng cách tới gốc tọa độ và góc so với trục thực dương.

```math
\begin{aligned}
z &= r (\cos\theta + i \sin\theta) \\[4pt]
\text{trong đó: } r &= |z| = \sqrt{a^2 + b^2} \quad \text{(độ lớn, hay môđun)} \\
\theta &= \mathop{\mathrm{atan2}}(b, a) \quad \text{(pha, hay argument)}
\end{aligned}
```

Dạng chữ nhật $(a + bi)$ thuận tiện cho phép cộng. Dạng cực $(r, \theta)$ thuận tiện cho phép nhân.

**Phép nhân ở dạng cực.** Nhân các độ lớn với nhau, cộng các góc với nhau.

```math
\begin{aligned}
z_1 &= r_1 e^{i\theta_1} \\
z_2 &= r_2 e^{i\theta_2} \\[4pt]
z_1 z_2 &= (r_1 r_2) \, e^{i(\theta_1 + \theta_2)}
\end{aligned}
```

Đây là lý do số phức hoàn hảo cho các phép quay. Nhân với một số phức có độ lớn bằng 1 chính là một phép quay thuần túy.

### Công thức Euler

Cây cầu nối giữa hàm mũ phức và lượng giác:

```math
e^{i\theta} = \cos\theta + i \sin\theta
```

Đây là công thức quan trọng nhất trong bài học này. Khi $\theta = \pi$:

```math
\begin{aligned}
e^{i\pi} &= \cos\pi + i \sin\pi = -1 + 0i = -1 \\[4pt]
\text{Do đó: } e^{i\pi} + 1 &= 0
\end{aligned}
```

Năm hằng số cơ bản ($e$, $i$, $\pi$, 1, 0) được liên kết trong một phương trình duy nhất.

### Vì sao công thức Euler quan trọng với ML

Công thức Euler nói rằng $e^{i\theta}$ vạch nên đường tròn đơn vị khi $\theta$ thay đổi. Tại $\theta = 0$, bạn ở $(1, 0)$. Tại $\theta = \pi/2$, bạn ở $(0, 1)$. Tại $\theta = \pi$, bạn ở $(-1, 0)$. Tại $\theta = 3\pi/2$, bạn ở $(0, -1)$. Một vòng quay trọn vẹn là $\theta = 2\pi$.

Điều này có nghĩa là hàm mũ phức CHÍNH LÀ các phép quay. Và phép quay có mặt ở khắp nơi trong xử lý tín hiệu và ML.

### Liên hệ với phép quay 2D

Nhân số phức $(x + yi)$ với $e^{i\theta}$ sẽ quay điểm $(x, y)$ một góc $\theta$ quanh gốc tọa độ.

```math
\begin{aligned}
&\text{Quay bằng phép nhân số phức:} \\
&\quad (x + yi)(\cos\theta + i \sin\theta) = (x \cos\theta - y \sin\theta) + (x \sin\theta + y \cos\theta)i \\[8pt]
&\text{Quay bằng phép nhân ma trận:} \\
&\quad \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x \cos\theta - y \sin\theta \\ x \sin\theta + y \cos\theta \end{bmatrix}
\end{aligned}
```

Chúng cho kết quả giống hệt nhau. Phép nhân số phức CHÍNH LÀ phép quay 2D. Ma trận quay chỉ là phép nhân số phức được viết dưới dạng ma trận.

```mermaid
graph TD
    subgraph "Phép nhân số phức = Phép quay 2D"
        A["z = x + yi<br/>Điểm (x, y)"] -->|"nhân với e^(i*theta)"| B["z' = z * e^(i*theta)<br/>Điểm quay một góc theta"]
    end
    subgraph "Dạng ma trận tương đương"
        C["vector [x, y]"] -->|"nhân với ma trận quay"| D["[x cos theta - y sin theta,<br/> x sin theta + y cos theta]"]
    end
    B -.->|"cùng kết quả"| D
```

### Phasor và tín hiệu quay

Một hàm mũ phức $e^{i\omega t}$ là một điểm quay quanh đường tròn đơn vị với tần số góc $\omega$. Khi $t$ tăng, điểm đó vạch nên đường tròn.

Phần thực của điểm đang quay này là $\cos(\omega t)$. Phần ảo là $\sin(\omega t)$. Một tín hiệu hình sin chính là cái bóng của một số phức đang quay.

```math
\begin{aligned}
e^{i\omega t} &= \cos(\omega t) + i \sin(\omega t) \\[4pt]
\text{Phần thực: } & \cos(\omega t) \quad \text{-- một sóng cosin} \\
\text{Phần ảo: } & \sin(\omega t) \quad \text{-- một sóng sin}
\end{aligned}
```

Đây là biểu diễn phasor. Thay vì theo dõi một làn sóng sin uốn lượn, bạn theo dõi một mũi tên quay đều đặn. Dịch pha trở thành độ lệch góc. Thay đổi biên độ trở thành thay đổi độ lớn. Cộng các tín hiệu trở thành cộng các vector.

### Căn của đơn vị

$N$ căn bậc $N$ của đơn vị là $N$ điểm cách đều nhau trên đường tròn đơn vị:

```math
w_k = e^{2\pi i k/N} \quad \text{với } k = 0, 1, 2, \ldots, N-1
```

Với $N = 4$, các căn là: $1, i, -1, -i$ (bốn điểm chính phương).
Với $N = 8$, bạn có bốn điểm chính phương cộng thêm bốn điểm chéo.

Căn của đơn vị là nền tảng của Biến đổi Fourier Rời rạc. DFT phân tích một tín hiệu thành các thành phần tại $N$ tần số cách đều này.

### Liên hệ với DFT

Biến đổi Fourier Rời rạc của tín hiệu $x[0], x[1], \ldots, x[N-1]$ là:

```math
X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-2\pi i k n/N}
```

Mỗi $X[k]$ đo xem tín hiệu tương quan với căn bậc $k$ của đơn vị đến mức nào -- tức một hình sin phức tại tần số $k$. DFT chia tín hiệu thành $N$ phasor đang quay và cho bạn biết biên độ và pha của từng phasor.

### Vì sao i không phải là số ảo

Từ "ảo" (imaginary) là một tai nạn lịch sử. Descartes dùng nó với giọng coi thường. Nhưng $i$ không "ảo" hơn các số âm thuở người ta mới bác bỏ chúng. Số âm trả lời câu hỏi "lấy 3 trừ 5 thì được gì?". Đơn vị ảo trả lời câu hỏi "bình phương cái gì thì được -1?".

Hữu ích hơn: $i$ là một toán tử quay 90 độ. Nhân một số thực với $i$ một lần, bạn quay 90 độ sang trục ảo. Nhân với $i$ thêm lần nữa ($i^2$), bạn quay thêm 90 độ -- giờ bạn đang chỉ về phía thực âm. Đó là lý do $i^2 = -1$. Không có gì bí ẩn cả. Đó là một nửa vòng quay được ghép từ hai phần tư vòng quay.

Đây là lý do số phức có mặt ở khắp nơi trong kỹ thuật. Bất cứ thứ gì quay -- sóng điện từ, trạng thái lượng tử, dao động tín hiệu, mã hóa vị trí -- đều được mô tả một cách tự nhiên bằng số phức.

### Hàm mũ phức so với hàm lượng giác

Trước thời công thức Euler, các kỹ sư viết tín hiệu dưới dạng $A \cos(\omega t + \phi)$ -- biên độ $A$, tần số $\omega$, pha $\phi$. Cách này dùng được nhưng khiến số học rất khổ sở. Cộng hai hàm cosin có pha khác nhau đòi hỏi các đồng nhất thức lượng giác.

Với hàm mũ phức, cùng tín hiệu đó là $A e^{i(\omega t + \phi)}$. Cộng hai tín hiệu chỉ là cộng hai số phức. Nhân (điều chế) chỉ là nhân các độ lớn và cộng các góc. Dịch pha trở thành cộng góc. Dịch tần số trở thành nhân với phasor.

Toàn bộ lĩnh vực xử lý tín hiệu đã chuyển sang ký hiệu hàm mũ phức vì toán học ở dạng này gọn gàng hơn. "Tín hiệu thực" bao giờ cũng chỉ là phần thực của biểu diễn phức. Phần ảo được mang theo như một cuốn sổ ghi chép, giúp mọi phép đại số tự khớp vào nhau một cách tự nhiên.

### Liên hệ với transformer

**Mã hóa vị trí dạng sin** (bài báo Transformer gốc):

```math
\begin{aligned}
PE(pos, 2i) &= \sin\left(pos / 10000^{2i/d}\right) \\
PE(pos, 2i+1) &= \cos\left(pos / 10000^{2i/d}\right)
\end{aligned}
```

Các cặp sin và cos chính là phần thực và phần ảo của các hàm mũ phức tại những tần số khác nhau. Mỗi tần số mang lại một "độ phân giải" khác nhau để mã hóa vị trí. Tần số thấp thay đổi chậm (vị trí thô). Tần số cao thay đổi nhanh (vị trí tinh). Kết hợp lại, chúng trao cho mỗi vị trí một dấu vân tay tần số riêng.

**RoPE (Rotary Position Embedding)** còn đi xa hơn. Nó nhân trực tiếp các vector query và key với các ma trận quay phức. Vị trí tương đối giữa hai token trở thành một góc quay. Attention được tính trên các vector đã quay này, khiến mô hình nhạy cảm với vị trí tương đối thông qua phép nhân số phức.

| Phép toán | Dạng đại số | Ý nghĩa hình học |
|-----------|-------------|------------------|
| Phép cộng | $(a+c) + (b+d)i$ | Cộng vector trong mặt phẳng |
| Phép nhân | $(ac-bd) + (ad+bc)i$ | Quay rồi co giãn |
| Liên hợp | $a - bi$ | Phản xạ qua trục thực |
| Độ lớn | $\sqrt{a^2 + b^2}$ | Khoảng cách tới gốc tọa độ |
| Pha | $\mathop{\mathrm{atan2}}(b, a)$ | Góc so với trục thực dương |
| Phép chia | nhân với liên hợp | Quay ngược rồi co giãn lại |
| Lũy thừa | $r^n e^{in\theta}$ | Quay $n$ lần, co giãn theo $r^n$ |

```mermaid
graph LR
    subgraph "Đường tròn đơn vị"
        direction TB
        U1["e^(i*0) = 1"] -.-> U2["e^(i*pi/2) = i"]
        U2 -.-> U3["e^(i*pi) = -1"]
        U3 -.-> U4["e^(i*3pi/2) = -i"]
        U4 -.-> U1
    end
    subgraph "Ứng dụng"
        A1["Công thức Euler:<br/>e^(i*theta) = cos + i*sin"]
        A2["DFT dùng căn của đơn vị:<br/>e^(2*pi*i*k/N)"]
        A3["RoPE dùng phép quay:<br/>q * e^(i*m*theta)"]
    end
    U1 --> A1
    U1 --> A2
    U1 --> A3
```

```figure
roots-of-unity
```

## Tự xây dựng

### Bước 1: Lớp Complex

Xây dựng một lớp số phức hỗ trợ các phép tính số học, độ lớn, pha và chuyển đổi qua lại giữa dạng chữ nhật và dạng cực.

```python
import math

class Complex:
    def __init__(self, real, imag=0.0):
        self.real = real
        self.imag = imag

    def __add__(self, other):
        return Complex(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        r = self.real * other.real - self.imag * other.imag
        i = self.real * other.imag + self.imag * other.real
        return Complex(r, i)

    def __truediv__(self, other):
        denom = other.real ** 2 + other.imag ** 2
        r = (self.real * other.real + self.imag * other.imag) / denom
        i = (self.imag * other.real - self.real * other.imag) / denom
        return Complex(r, i)

    def magnitude(self):
        return math.sqrt(self.real ** 2 + self.imag ** 2)

    def phase(self):
        return math.atan2(self.imag, self.real)

    def conjugate(self):
        return Complex(self.real, -self.imag)
```

### Bước 2: Chuyển đổi dạng cực và công thức Euler

```python
def to_polar(z):
    return z.magnitude(), z.phase()

def from_polar(r, theta):
    return Complex(r * math.cos(theta), r * math.sin(theta))

def euler(theta):
    return Complex(math.cos(theta), math.sin(theta))
```

Kiểm chứng: `euler(theta).magnitude()` phải luôn bằng 1.0. `euler(0)` phải cho (1, 0). `euler(pi)` phải cho (-1, 0).

### Bước 3: Phép quay

Quay một điểm $(x, y)$ một góc $\theta$ chỉ cần một phép nhân số phức:

```python
point = Complex(3, 4)
rotated = point * euler(math.pi / 4)
```

Độ lớn giữ nguyên. Chỉ có góc thay đổi.

### Bước 4: DFT từ số học phức

```python
def dft(signal):
    N = len(signal)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            total = total + Complex(signal[n], 0) * euler(angle)
        result.append(total)
    return result
```

Đây là DFT $O(N^2)$. Mỗi đầu ra $X[k]$ là tổng các mẫu tín hiệu nhân với các căn của đơn vị.

### Bước 5: DFT nghịch đảo

DFT nghịch đảo dựng lại tín hiệu gốc từ phổ của nó. So với DFT thuận, chỉ cần thay đổi đúng hai chỗ: đổi dấu trong số mũ và chia cho $N$.

```python
def idft(spectrum):
    N = len(spectrum)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            total = total + spectrum[k] * euler(angle)
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

Cách này cho bạn khả năng dựng lại hoàn hảo. Áp dụng DFT rồi IDFT, bạn lấy lại tín hiệu gốc với độ chính xác tới mức máy tính. Không mất mát thông tin nào.

### Bước 6: Căn của đơn vị

```python
def roots_of_unity(N):
    return [euler(2 * math.pi * k / N) for k in range(N)]
```

Kiểm chứng hai tính chất:
- Mọi căn đều có độ lớn đúng bằng 1.
- Tổng của tất cả $N$ căn bằng không (chúng triệt tiêu nhau nhờ tính đối xứng).

Chính những tính chất này khiến DFT khả nghịch. Các căn của đơn vị tạo thành một cơ sở trực giao cho miền tần số.

## Sử dụng

Python có hỗ trợ số phức dựng sẵn. Ký tự `j` biểu diễn đơn vị ảo.

```python
z = 3 + 2j
w = 1 + 4j

print(z + w)
print(z * w)
print(abs(z))

import cmath
print(cmath.phase(z))
print(cmath.exp(1j * cmath.pi))
```

Với mảng, numpy xử lý số phức một cách tự nhiên:

```python
import numpy as np

z = np.array([1+2j, 3+4j, 5+6j])
print(np.abs(z))
print(np.angle(z))
print(np.conj(z))
print(np.real(z))
print(np.imag(z))

signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 128))
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(128, d=1/128)
```

## Hoàn thiện

Chạy `code/complex_numbers.py` hoặc `npx tsx code/complex_numbers.ts` để sinh ra `outputs/skill-complex-arithmetic.md`.

## Bài tập

1. **Số học phức bằng tay.** Tính $(2 + 3i)(4 - i)$ và kiểm chứng bằng code. Sau đó tính $(5 + 2i) / (1 - 3i)$. Vẽ cả hai kết quả trên mặt phẳng phức và kiểm tra rằng phép nhân đã quay và co giãn số thứ nhất.

2. **Chuỗi phép quay.** Bắt đầu từ điểm $(1, 0)$. Nhân với $e^{i\pi/6}$ mười hai lần. Kiểm chứng rằng bạn quay về $(1, 0)$ sau 12 lần nhân. In tọa độ ở từng bước và xác nhận rằng chúng vạch nên một hình 12-giác đều.

3. **DFT của một tín hiệu đã biết.** Tạo một tín hiệu là tổng của $\sin(2\pi \cdot 3t)$ và $0.5 \sin(2\pi \cdot 7t)$ được lấy mẫu tại 32 điểm. Chạy DFT của bạn. Kiểm chứng rằng phổ biên độ có các đỉnh tại tần số 3 và 7, với đỉnh tại 7 chỉ cao bằng nửa đỉnh tại 3.

4. **Trực quan hóa căn của đơn vị.** Tính các căn bậc 8 của đơn vị. Kiểm chứng rằng chúng cộng lại bằng không. Kiểm chứng rằng nhân bất kỳ căn nào với căn nguyên thủy $e^{2\pi i/8}$ sẽ cho ra căn kế tiếp.

5. **Tương đương với ma trận quay.** Với 10 góc ngẫu nhiên và 10 điểm ngẫu nhiên, kiểm chứng rằng phép nhân số phức cho kết quả giống hệt phép nhân ma trận-vector với ma trận quay 2x2. In ra chênh lệch số lớn nhất.

### Gợi ý

**Bài tập 1.** Khai triển tích với $i^2 = -1$, sau đó thực hiện phép chia bằng cách nhân cả tử và mẫu với liên hợp $1 + 3i$. Kiểm tra tích bằng `Complex(2, 3) * Complex(4, -1)`: `magnitude()` của nó phải bằng tích hai độ lớn, và `phase()` của nó phải bằng tổng hai pha.

**Bài tập 2.** Tạo bước nhảy bằng `euler(math.pi / 6)` và nhân 12 lần. Ở mỗi bước, kiểm tra rằng độ lớn vẫn là 1 và góc tăng thêm 30 độ. Điểm cuối cùng phải nằm trong sai số khoảng 1e-12 so với (1, 0).

**Bài tập 3.** Tạo các mốc thời gian với $t = n/32$ và gọi `dft`. Chỉ xem các bin từ 0 đến 15, vì nửa trên chỉ là ảnh phản chiếu. Biên độ tại bin $k$ đối với một sóng sin biên độ $A$ là $AN/2$, nên hãy kỳ vọng khoảng 16 tại bin 3 và khoảng 8 tại bin 7.

**Bài tập 4.** Gọi `roots_of_unity(8)` và cộng các căn lại: độ lớn của tổng phải gần 0. Chia mỗi căn cho căn đứng trước và kiểm tra rằng mọi kết quả đều bằng `euler(2 * math.pi / 8)`.

**Bài tập 5.** Ma trận quay là [[cos t, -sin t], [sin t, cos t]]. Với mỗi góc và mỗi điểm, tính `euler(t) * Complex(x, y)` và tích ma trận, rồi ghi lại chênh lệch tuyệt đối lớn nhất. Hãy kỳ vọng một giá trị cỡ $10^{-15}$.

## Thuật ngữ chính

| Thuật ngữ | Ý nghĩa |
|-----------|---------|
| Số phức (complex number) | Một số $a + bi$, trong đó $a$ là phần thực, $b$ là phần ảo, và $i^2 = -1$ |
| Đơn vị ảo (imaginary unit) | Số $i$, được định nghĩa bởi $i^2 = -1$. Không "ảo" theo nghĩa triết học -- nó là một toán tử quay |
| Mặt phẳng phức (complex plane) | Mặt phẳng 2D nơi trục x là trục thực và trục y là trục ảo. Còn gọi là mặt phẳng Argand |
| Độ lớn (magnitude, modulus) | Khoảng cách tới gốc tọa độ: $\sqrt{a^2 + b^2}$. Được viết là $\lvert z \rvert$ |
| Pha (phase, argument) | Góc so với trục thực dương: $\mathop{\mathrm{atan2}}(b, a)$. Được viết là $\arg(z)$ |
| Liên hợp (conjugate) | Ảnh phản xạ qua trục thực: liên hợp của $a + bi$ là $a - bi$ |
| Dạng cực (polar form) | Biểu diễn $z$ dưới dạng $r e^{i\theta}$ thay vì $a + bi$. Giúp phép nhân trở nên dễ dàng |
| Công thức Euler | $e^{i\theta} = \cos\theta + i \sin\theta$. Kết nối hàm mũ với lượng giác |
| Phasor | Một số phức đang quay $e^{i\omega t}$ biểu diễn một tín hiệu hình sin |
| Căn của đơn vị (roots of unity) | $N$ số phức $e^{2\pi i k/N}$ với $k = 0$ đến $N-1$. Là $N$ điểm cách đều nhau trên đường tròn đơn vị |
| DFT | Biến đổi Fourier Rời rạc. Phân tích một tín hiệu thành các thành phần hình sin phức bằng căn của đơn vị |
| RoPE | Rotary Position Embedding. Dùng phép nhân số phức để mã hóa vị trí tương đối trong attention của transformer |

## Đọc thêm

- [Giới thiệu trực quan về công thức Euler](https://betterexplained.com/articles/intuitive-understanding-of-eulers-formula/) - xây dựng trực giác hình học mà không cần ký hiệu rườm rà
- [Su et al.: RoFormer (2021)](https://arxiv.org/abs/2104.09864) - bài báo giới thiệu Rotary Position Embedding bằng các phép quay phức
- [Vaswani et al.: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - bài báo Transformer gốc với mã hóa vị trí dạng sin
- [3Blue1Brown: Công thức Euler cùng lý thuyết nhóm nhập môn](https://www.youtube.com/watch?v=mvmuCPvRoWQ) - giải thích trực quan vì sao $e^{i\pi} = -1$
- [Needham: Visual Complex Analysis](https://global.oup.com/academic/product/visual-complex-analysis-9780198534464) - cách trình bày trực quan hay nhất về số phức, đầy ắp những hiểu biết hình học
- [Strang: Introduction to Linear Algebra, Ch. 10](https://math.mit.edu/~gs/linearalgebra/) - số phức trong bối cảnh đại số tuyến tính và trị riêng
