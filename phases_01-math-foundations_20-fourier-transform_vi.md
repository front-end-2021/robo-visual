# Biến đổi Fourier

> Mọi tín hiệu đều là tổng của các sóng sin. Biến đổi Fourier cho bạn biết đó là những sóng nào.

**Loại:** Build (thực hành)
**Ngôn ngữ:** Python, TypeScript
**Kiến thức cần có:** Giai đoạn 1, Bài 01-04, 19 (số phức)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Tự cài đặt DFT từ đầu và kiểm chứng nó với thuật toán FFT Cooley-Tukey có độ phức tạp $O(N \log N)$
- Diễn giải các hệ số tần số: trích xuất biên độ, pha và phổ công suất từ một tín hiệu
- Áp dụng định lý tích chập để thực hiện tích chập thông qua phép nhân FFT
- Kết nối phép phân tích tần số Fourier với mã hóa vị trí trong transformer và các tầng tích chập trong CNN

## Vấn đề

Một bản ghi âm là một chuỗi các giá trị đo áp suất theo thời gian. Giá cổ phiếu là một chuỗi giá trị theo ngày. Một bức ảnh là một lưới cường độ điểm ảnh theo không gian. Tất cả những dữ liệu này đều nằm trong miền thời gian (hoặc miền không gian). Bạn nhìn thấy các giá trị thay đổi theo một chỉ số nào đó.

Nhưng nhiều mẫu hình lại vô hình trong miền thời gian. Tín hiệu âm thanh này là một âm thuần hay một hợp âm? Giá cổ phiếu này có chu kỳ theo tuần không? Bức ảnh này có kết cấu lặp lại không? Đây đều là những câu hỏi về thành phần tần số, và miền thời gian che giấu điều đó.

Biến đổi Fourier chuyển dữ liệu từ miền thời gian sang miền tần số. Nó lấy một tín hiệu và phân tách nó thành các sóng sin ở những tần số khác nhau. Mỗi sóng sin có một biên độ (nó mạnh đến đâu) và một pha (nó bắt đầu từ đâu). Biến đổi Fourier cho bạn biết cả hai.

Điều này quan trọng với ML vì tư duy theo miền tần số xuất hiện ở khắp nơi. Mạng nơ-ron tích chập thực hiện phép tích chập, vốn chính là phép nhân trong miền tần số. Mã hóa vị trí của transformer dùng phân tích tần số để biểu diễn vị trí. Các mô hình âm thanh (nhận dạng tiếng nói, sinh nhạc) làm việc trên phổ đồ -- biểu diễn tần số của âm thanh. Các mô hình chuỗi thời gian tìm kiếm các mẫu hình tuần hoàn. Hiểu biến đổi Fourier cho bạn vốn từ vựng để làm việc với tất cả những thứ này.

## Khái niệm

### Định nghĩa DFT

Cho $N$ mẫu $x[0], x[1], \ldots, x[N-1]$, biến đổi Fourier rời rạc (DFT) tạo ra $N$ hệ số tần số $X[0], X[1], \ldots, X[N-1]$:

```math
X[k] = \sum_{n=0}^{N-1} x[n] \, e^{-2\pi i k n/N} \qquad \text{for } k = 0, 1, \ldots, N-1
```

Mỗi $X[k]$ là một số phức. Độ lớn $\lvert X[k] \rvert$ của nó tỉ lệ với biên độ của tần số $k$. Nếu không chuẩn hóa, một sóng sin thực có biên độ $A$ rơi đúng vào bin $k$ sẽ cho $\lvert X[k] \rvert = AN/2$, nên hãy chia cho $N/2$ để đọc ra biên độ. Pha $\angle X[k]$ của nó cho bạn biết độ lệch pha của tần số đó.

Ý tưởng then chốt: $e^{-2\pi i k n/N}$ là một phasor quay ở tần số $k$. DFT tính tương quan giữa tín hiệu và mỗi tần số trong $N$ tần số cách đều nhau. Nếu tín hiệu chứa năng lượng ở tần số $k$, tương quan sẽ lớn. Nếu không, nó gần bằng không.

### Ý nghĩa của từng hệ số

**$X[0]$: thành phần một chiều (DC).** Đây là tổng của tất cả các mẫu -- tỉ lệ với giá trị trung bình. Nó biểu diễn độ lệch hằng số (tần số bằng không) của tín hiệu.

```math
X[0] = \sum_{n=0}^{N-1} x[n] \, e^0 = \text{sum of all samples}
```

**$X[k]$ với $1 \le k \le N/2$: các tần số dương.** $X[k]$ biểu diễn tần số $k$ chu kỳ trên $N$ mẫu. $k$ càng lớn nghĩa là tần số càng cao (dao động càng nhanh).

**$X[N/2]$: tần số Nyquist.** Đây là tần số cao nhất mà bạn có thể biểu diễn với $N$ mẫu. Vượt quá ngưỡng này, bạn gặp hiện tượng chồng phổ (aliasing) -- các tần số cao giả dạng thành tần số thấp.

**$X[k]$ với $N/2 < k < N$: các tần số âm.** Với tín hiệu thực, $X[N-k] = \overline{X[k]}$. Các tần số âm là ảnh gương của các tần số dương. Đó là lý do thông tin hữu ích nằm trong $N/2 + 1$ hệ số đầu tiên.

### DFT ngược

DFT ngược tái tạo tín hiệu gốc từ các hệ số tần số của nó:

```math
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k] \, e^{2\pi i k n/N} \qquad \text{for } n = 0, 1, \ldots, N-1
```

Chỉ có hai khác biệt so với DFT thuận: dấu trong số mũ là dương (không phải âm), và có thêm hệ số chuẩn hóa $1/N$.

DFT ngược tái tạo hoàn hảo. Không mất mát thông tin. Bạn có thể đi từ miền thời gian sang miền tần số và quay lại mà không có bất kỳ sai số nào. DFT là một phép đổi cơ sở -- nó biểu diễn lại cùng một thông tin trong một hệ tọa độ khác.

### FFT: làm cho nó nhanh

DFT như định nghĩa ở trên có độ phức tạp $O(N^2)$: với mỗi hệ số trong $N$ hệ số đầu ra, bạn phải lấy tổng trên $N$ mẫu đầu vào. Với $N$ = 1 triệu, đó là $10^{12}$ phép tính.

Biến đổi Fourier nhanh (FFT) tính ra cùng kết quả đó trong $O(N \log N)$. Với $N$ = 1 triệu, đó là khoảng 20 triệu phép tính thay vì một nghìn tỷ. Chính điều này làm cho phân tích tần số trở nên khả thi trong thực tế.

Thuật toán Cooley-Tukey (dạng FFT phổ biến nhất) hoạt động theo kiểu chia để trị:

1. Tách tín hiệu thành các mẫu ở chỉ số chẵn và chỉ số lẻ.
2. Tính DFT của mỗi nửa một cách đệ quy.
3. Kết hợp hai DFT nửa kích thước bằng các "twiddle factor" $e^{-2\pi i k/N}$.

```math
\begin{aligned}
X[k] &= E[k] + e^{-2\pi i k/N} \, O[k] && \text{for } k = 0, \ldots, N/2 - 1 \\
X[k + N/2] &= E[k] - e^{-2\pi i k/N} \, O[k] && \text{for } k = 0, \ldots, N/2 - 1 \\[6pt]
\text{where } E &= \text{DFT of even-indexed samples} \\
O &= \text{DFT of odd-indexed samples}
\end{aligned}
```

Tính đối xứng này khiến mỗi mức đệ quy chỉ tốn $O(N)$ công việc, và có $\log_2(N)$ mức. Tổng cộng: $O(N \log N)$.

```mermaid
graph TD
    subgraph "FFT 8 điểm (Cooley-Tukey)"
        X["x[0..7]<br/>8 mẫu"] -->|"tách chẵn/lẻ"| E["Chẵn: x[0,2,4,6]"]
        X -->|"tách chẵn/lẻ"| O["Lẻ: x[1,3,5,7]"]
        E -->|"FFT 4 điểm"| EK["E[0..3]"]
        O -->|"FFT 4 điểm"| OK["O[0..3]"]
        EK -->|"kết hợp bằng twiddle factor"| XK["X[0..7]"]
        OK -->|"kết hợp bằng twiddle factor"| XK
    end
    subgraph "Độ phức tạp"
        C1["DFT: O(N^2) = 64 phép nhân"]
        C2["FFT: O(N log N) = 24 phép nhân"]
    end
```

FFT cơ số 2 được xây dựng ở đây chạy nhanh nhất khi độ dài tín hiệu là lũy thừa của 2. Mỗi khi một bài toán con có độ dài lẻ, nó quay về dùng hàm `dft` thông thường, nên tín hiệu thường được chèn thêm số 0 cho tới lũy thừa của 2 gần nhất để tăng tốc. Các thư viện FFT như `numpy.fft` xử lý được mọi độ dài bằng thuật toán đa cơ số, nhưng chúng nhanh nhất với những độ dài có các thừa số nguyên tố nhỏ.

### Phân tích phổ

**Phổ công suất** là $\lvert X[k] \rvert^2$ -- bình phương độ lớn của từng hệ số tần số. Nó cho thấy mức năng lượng ở mỗi tần số.

**Phổ pha** là $\angle X[k]$ -- độ lệch pha của từng tần số. Với hầu hết các bài toán phân tích, bạn quan tâm tới phổ công suất và bỏ qua pha.

```math
\begin{aligned}
\text{Power at frequency } k: \quad P[k] &= |X[k]|^2 = \mathop{\mathrm{Re}}(X[k])^2 + \mathop{\mathrm{Im}}(X[k])^2 \\
\text{Phase at frequency } k: \quad \phi[k] &= \mathop{\mathrm{atan2}}(\mathop{\mathrm{Im}}(X[k]), \mathop{\mathrm{Re}}(X[k]))
\end{aligned}
```

### Độ phân giải tần số

Độ phân giải tần số của DFT phụ thuộc vào số mẫu $N$ và tần số lấy mẫu $f_s$.

```math
\begin{aligned}
\text{Frequency of bin } k: \quad & f_k = k \cdot f_s / N \\
\text{Frequency resolution:} \quad & \Delta f = f_s / N \\
\text{Maximum frequency:} \quad & f_{\max} = f_s / 2 \quad \text{(Nyquist)}
\end{aligned}
```

Để phân giải được hai tần số nằm gần nhau, bạn cần nhiều mẫu hơn. Để bắt được các tần số cao, bạn cần tần số lấy mẫu cao hơn.

### Định lý tích chập

Đây là một trong những kết quả quan trọng nhất của xử lý tín hiệu và liên quan trực tiếp tới CNN.

**Tích chập trong miền thời gian tương đương với phép nhân từng điểm trong miền tần số.**

```math
\begin{aligned}
& x * h = \text{IFFT}(\text{FFT}(x) \cdot \text{FFT}(h)) \\[4pt]
& \text{where } * \text{ is convolution and } \cdot \text{ is element-wise multiplication}
\end{aligned}
```

Vì sao điều này quan trọng:

- Tích chập trực tiếp hai tín hiệu có độ dài $N$ và $M$ tốn $O(NM)$ phép tính.
- Tích chập dựa trên FFT tốn $O(N \log N)$: biến đổi cả hai, nhân lại, rồi biến đổi ngược.
- Với các kernel lớn, tích chập bằng FFT nhanh hơn rõ rệt.
- Đây chính xác là điều xảy ra trong các tầng tích chập có trường tiếp nhận lớn.

Lưu ý: DFT tính tích chập vòng (tín hiệu bị cuộn vòng lại). Để có tích chập tuyến tính (không cuộn vòng), hãy chèn thêm số 0 cho cả hai tín hiệu tới độ dài $N + M - 1$ trước khi tính.

```mermaid
graph LR
    subgraph "Miền thời gian"
        TA["Tín hiệu x[n]"] -->|"tích chập (chậm: O(NM))"| TC["Đầu ra y[n]"]
        TB["Bộ lọc h[n]"] -->|"tích chập"| TC
    end
    subgraph "Miền tần số"
        FA["FFT(x)"] -->|"nhân (nhanh: O(N))"| FC["FFT(x) * FFT(h)"]
        FB["FFT(h)"] -->|"nhân"| FC
        FC -->|"IFFT"| FD["y[n]"]
    end
    TA -.->|"FFT"| FA
    TB -.->|"FFT"| FB
    FD -.->|"cùng kết quả"| TC
```

### Cửa sổ hóa

DFT giả định tín hiệu là tuần hoàn -- nó coi $N$ mẫu như một chu kỳ của một tín hiệu lặp lại vô hạn. Nếu tín hiệu không bắt đầu và kết thúc ở cùng một giá trị, điều này tạo ra một điểm gián đoạn ở biên, và nó xuất hiện dưới dạng thành phần tần số cao giả tạo. Hiện tượng này gọi là rò rỉ phổ.

Cửa sổ hóa làm giảm rò rỉ bằng cách vuốt thon tín hiệu về không ở cả hai đầu trước khi tính DFT.

Các cửa sổ thông dụng:

| Cửa sổ | Hình dạng | Độ rộng búp chính | Mức búp phụ | Trường hợp dùng |
|--------|-------|----------------|-----------------|----------|
| Chữ nhật | Phẳng (không cửa sổ) | Hẹp nhất | Cao nhất (-13 dB) | Khi tín hiệu tuần hoàn chính xác trong N mẫu |
| Hann | Cosin nâng | Trung bình | Thấp (-31 dB) | Phân tích phổ đa dụng |
| Hamming | Cosin hiệu chỉnh | Trung bình | Thấp hơn (-42 dB) | Xử lý âm thanh, phân tích tiếng nói |
| Blackman | Cosin ba thành phần | Rộng | Rất thấp (-58 dB) | Khi việc triệt búp phụ là tối quan trọng |

```math
\begin{aligned}
\text{Hann window:} \quad & w[n] = 0.5 \left(1 - \cos\frac{2\pi n}{N-1}\right) \\
\text{Hamming window:} \quad & w[n] = 0.54 - 0.46 \cos\frac{2\pi n}{N-1}
\end{aligned}
```

Áp dụng cửa sổ bằng cách nhân từng phần tử của nó với tín hiệu trước khi tính DFT: `X = DFT(x * w)`.

### Các tính chất của DFT

| Tính chất | Miền thời gian | Miền tần số |
|----------|-------------|-----------------|
| Tuyến tính | $ax + by$ | $aX + bY$ |
| Dịch thời gian | $x[n - k]$ | $X[f] e^{-2\pi i f k/N}$ |
| Dịch tần số | $x[n] e^{2\pi i f_0 n/N}$ | $X[f - f_0]$ |
| Tích chập | $x * h$ | $X \cdot H$ (theo từng điểm) |
| Phép nhân | $x \cdot h$ (theo từng điểm) | $X * H$ (tích chập vòng, nhân tỉ lệ $1/N$) |
| Định lý Parseval | $\sum \lvert x[n] \rvert^2$ | $\frac{1}{N} \sum \lvert X[k] \rvert^2$ |
| Đối xứng liên hợp (đầu vào thực) | $x[n]$ là số thực | $X[k] = \overline{X[N-k]}$ |

Định lý Parseval nói rằng tổng năng lượng là như nhau ở cả hai miền. Năng lượng được bảo toàn qua phép biến đổi.

### Liên hệ với mã hóa vị trí

Transformer nguyên bản dùng mã hóa vị trí dạng sin:

```math
\begin{aligned}
PE(pos, 2i) &= \sin\left(pos / 10000^{2i/d_{\text{model}}}\right) \\
PE(pos, 2i+1) &= \cos\left(pos / 10000^{2i/d_{\text{model}}}\right)
\end{aligned}
```

Mỗi cặp chiều $(2i, 2i+1)$ dao động ở một tần số khác nhau. Các tần số được giãn cách theo cấp số nhân từ cao (chiều 0,1) xuống thấp (các chiều cuối). Điều này cho mỗi vị trí một mẫu hình duy nhất trải khắp mọi dải tần -- tương tự như cách các hệ số Fourier xác định duy nhất một tín hiệu.

Những tính chất then chốt mà nó mang lại:

- **Tính duy nhất:** Không có hai vị trí nào có cùng mã hóa.
- **Giá trị bị chặn:** sin và cos luôn nằm trong $[-1, 1]$.
- **Vị trí tương đối:** Mã hóa của vị trí $p+k$ có thể biểu diễn như một hàm tuyến tính của mã hóa tại vị trí $p$. Mô hình có thể học cách chú ý tới các vị trí tương đối.

### Liên hệ với CNN

Một tầng tích chập áp dụng một bộ lọc (kernel) đã học được lên đầu vào bằng cách trượt nó dọc theo tín hiệu hoặc bức ảnh. Về mặt toán học, đây chính là phép tích chập.

Theo định lý tích chập, điều này tương đương với:
1. FFT đầu vào
2. FFT kernel
3. Nhân trong miền tần số
4. IFFT kết quả

Các cài đặt CNN tiêu chuẩn dùng tích chập trực tiếp (nhanh hơn với kernel nhỏ 3x3). Nhưng với kernel lớn hoặc tích chập toàn cục, cách tiếp cận dựa trên FFT nhanh hơn đáng kể. Một số kiến trúc (như FNet) thay thế hoàn toàn cơ chế attention bằng FFT, đạt độ chính xác cạnh tranh với độ phức tạp $O(N \log N)$ thay vì $O(N^2)$.

### Phổ đồ và biến đổi Fourier thời gian ngắn

Một phép FFT duy nhất cho bạn thành phần tần số của toàn bộ tín hiệu, nhưng không cho biết gì về thời điểm các tần số đó xuất hiện. Một tiếng chirp (tín hiệu có tần số tăng dần theo thời gian) và một hợp âm (mọi tần số hiện diện đồng thời) có thể có cùng phổ biên độ.

Biến đổi Fourier thời gian ngắn (STFT) giải quyết điều này bằng cách tính FFT trên các cửa sổ chồng lấn của tín hiệu. Kết quả là một phổ đồ: biểu diễn 2 chiều với thời gian trên một trục và tần số trên trục còn lại. Cường độ tại mỗi điểm cho thấy năng lượng ở tần số đó tại thời điểm đó.

```
Quy trình STFT:
1. Chọn kích thước cửa sổ (ví dụ: 1024 mẫu)
2. Chọn bước nhảy (ví dụ: 256 mẫu -- chồng lấn 75%)
3. Với mỗi vị trí cửa sổ:
   a. Trích ra đoạn tín hiệu trong cửa sổ
   b. Áp dụng cửa sổ Hann/Hamming
   c. Tính FFT
   d. Lưu phổ biên độ thành một cột của phổ đồ
```

Phổ đồ là dạng biểu diễn đầu vào tiêu chuẩn cho các mô hình ML xử lý âm thanh. Các mô hình nhận dạng tiếng nói (Whisper, DeepSpeech) làm việc trên mel-spectrogram -- phổ đồ với các tần số được ánh xạ sang thang mel, vốn khớp hơn với cảm nhận cao độ của con người.

### Hiện tượng chồng phổ

Nếu một tín hiệu chứa các tần số cao hơn $f_s/2$ (tần số Nyquist), việc lấy mẫu ở tốc độ $f_s$ sẽ tạo ra các bản sao bị chồng phổ. Một tín hiệu 90 Hz lấy mẫu ở 100 Hz trông giống hệt một tín hiệu 10 Hz. Không có cách nào phân biệt chúng chỉ dựa vào các mẫu.

```
Ví dụ:
  Tín hiệu thật: sóng sin 90 Hz
  Tần số lấy mẫu: 100 Hz
  Tần số biểu kiến: 100 - 90 = 10 Hz

  Các mẫu lấy từ tín hiệu 90 Hz ở tần số lấy mẫu 100 Hz
  giống hệt các mẫu lấy từ một tín hiệu 10 Hz.
  Không có phép toán nào khôi phục lại được tín hiệu 90 Hz ban đầu.
```

Đây là lý do các bộ chuyển đổi tương tự-số có kèm bộ lọc chống chồng phổ để loại bỏ các tần số trên ngưỡng Nyquist trước khi lấy mẫu. Trong ML, chồng phổ xuất hiện khi giảm mẫu các bản đồ đặc trưng mà không lọc thông thấp đúng cách -- một số kiến trúc xử lý vấn đề này bằng các tầng pooling chống chồng phổ.

### Chèn thêm số 0 không làm tăng độ phân giải

Một hiểu lầm phổ biến: chèn thêm số 0 vào tín hiệu trước khi FFT sẽ cải thiện độ phân giải tần số. Không phải vậy. Chèn thêm số 0 chỉ nội suy giữa các bin tần số sẵn có, cho bạn một phổ trông mượt mà hơn. Nhưng nó không thể làm lộ ra chi tiết tần số vốn không có trong các mẫu gốc.

Độ phân giải tần số thực sự chỉ phụ thuộc vào thời gian quan sát $T = N / f_s$. Để phân giải hai tần số cách nhau $\Delta f$, bạn cần ít nhất $T = 1 / \Delta f$ giây dữ liệu. Không lượng số 0 chèn thêm nào thay đổi được giới hạn căn bản này.

```figure
fourier-synthesis
```

## Bắt tay xây dựng

### Bước 1: DFT từ đầu

DFT $O(N^2)$ suy ra trực tiếp từ định nghĩa.

```python
import math

class Complex:
    ...

def dft(x):
    N = len(x)
    result = []
    for k in range(N):
        total = Complex(0, 0)
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            xn = x[n] if isinstance(x[n], Complex) else Complex(x[n])
            total = total + xn * w
        result.append(total)
    return result
```

### Bước 2: DFT ngược

Cùng cấu trúc, số mũ dương, chia cho $N$.

```python
def idft(X):
    N = len(X)
    result = []
    for n in range(N):
        total = Complex(0, 0)
        for k in range(N):
            angle = 2 * math.pi * k * n / N
            w = Complex(math.cos(angle), math.sin(angle))
            total = total + X[k] * w
        result.append(Complex(total.real / N, total.imag / N))
    return result
```

### Bước 3: FFT (Cooley-Tukey)

FFT đệ quy yêu cầu độ dài là lũy thừa của 2. Tách thành phần chẵn và lẻ, đệ quy, rồi kết hợp bằng các twiddle factor.

```python
def fft(x):
    N = len(x)
    if N <= 1:
        return [x[0] if isinstance(x[0], Complex) else Complex(x[0])]
    if N % 2 != 0:
        return dft(x)

    even = fft([x[i] for i in range(0, N, 2)])
    odd = fft([x[i] for i in range(1, N, 2)])

    result = [Complex(0)] * N
    for k in range(N // 2):
        angle = -2 * math.pi * k / N
        twiddle = Complex(math.cos(angle), math.sin(angle))
        t = twiddle * odd[k]
        result[k] = even[k] + t
        result[k + N // 2] = even[k] - t
    return result
```

### Bước 4: Các hàm hỗ trợ phân tích phổ

```python
def power_spectrum(X):
    return [xk.real ** 2 + xk.imag ** 2 for xk in X]

def convolve_fft(x, h):
    N = len(x) + len(h) - 1
    padded_N = 1
    while padded_N < N:
        padded_N *= 2

    x_padded = x + [0.0] * (padded_N - len(x))
    h_padded = h + [0.0] * (padded_N - len(h))

    X = fft(x_padded)
    H = fft(h_padded)

    Y = [xk * hk for xk, hk in zip(X, H)]

    y = idft(Y)
    return [y[n].real for n in range(N)]
```

## Áp dụng vào thực tế

Với công việc thực tế, hãy dùng FFT của numpy vì nó được hỗ trợ bởi các thư viện C tối ưu cao.

```python
import numpy as np

signal = np.sin(2 * np.pi * 5 * np.arange(256) / 256)
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(256, d=1/256)

power = np.abs(spectrum) ** 2

positive_freqs = freqs[:len(freqs)//2]
positive_power = power[:len(power)//2]
```

Cho cửa sổ hóa và phân tích phổ nâng cao hơn:

```python
from scipy.signal import windows, stft

window = windows.hann(256)
windowed = signal * window
spectrum = np.fft.fft(windowed)
```

Cho tích chập:

```python
from scipy.signal import fftconvolve

result = fftconvolve(signal, kernel, mode='full')
```

Cho phổ đồ:

```python
from scipy.signal import stft

frequencies, times, Zxx = stft(signal, fs=sample_rate, nperseg=256)
spectrogram = np.abs(Zxx) ** 2
```

Ma trận phổ đồ có kích thước (n_frequencies, n_time_frames). Mỗi cột là phổ công suất tại một cửa sổ thời gian. Đây chính là thứ mà các mô hình ML xử lý âm thanh nhận làm đầu vào.

## Hoàn thiện sản phẩm

Chạy `code/fourier.py` để sinh ra `outputs/prompt-spectral-analyzer.md`. Phiên bản TypeScript, `code/fourier.ts`, ghi ra cùng tệp đó.

## Bài tập

1. **Nhận diện âm thuần.** Tạo một tín hiệu gồm một sóng sin duy nhất ở tần số chưa biết (từ 1 đến 50 Hz), lấy mẫu ở 128 Hz trong 1 giây. Dùng DFT của bạn để xác định tần số đó. Kiểm chứng câu trả lời có khớp không. Giờ thêm nhiễu Gauss với độ lệch chuẩn 0.5 và làm lại. Nhiễu ảnh hưởng tới phổ như thế nào?

2. **Kiểm chứng FFT so với DFT.** Sinh một tín hiệu ngẫu nhiên độ dài 64. Tính cả DFT ($O(N^2){}$) và FFT. Kiểm chứng rằng mọi hệ số khớp nhau trong sai số 1e-10. Đo thời gian chạy của cả hai hàm trên các tín hiệu độ dài 256, 512, 1024 và 2048. Vẽ đồ thị tỉ số giữa thời gian DFT và thời gian FFT.

3. **Chứng minh định lý tích chập bằng ví dụ.** Tạo tín hiệu x = [1, 2, 3, 4, 0, 0, 0, 0] và bộ lọc h = [1, 1, 1, 0, 0, 0, 0, 0]. Tính tích chập vòng của chúng một cách trực tiếp (vòng lặp lồng nhau). Sau đó tính nó qua FFT (biến đổi, nhân, biến đổi ngược). Kiểm chứng rằng hai kết quả khớp nhau. Bây giờ hãy làm tích chập tuyến tính bằng cách chèn số 0 cho phù hợp.

4. **Hiệu ứng của cửa sổ hóa.** Tạo một tín hiệu là tổng của hai sóng sin ở 10 Hz và 12 Hz (rất gần nhau). Lấy mẫu ở 128 Hz trong 1 giây. Tính phổ công suất khi không dùng cửa sổ, khi dùng cửa sổ Hann và khi dùng cửa sổ Hamming. Cửa sổ nào giúp phân biệt hai đỉnh dễ nhất? Vì sao?

5. **Phân tích mã hóa vị trí.** Sinh mã hóa vị trí dạng sin cho d_model = 128 và max_pos = 512. Với mỗi cặp vị trí $(p_1, p_2)$, tính tích vô hướng giữa các mã hóa của chúng. Chứng tỏ rằng tích vô hướng chỉ phụ thuộc vào $\lvert p_1 - p_2 \rvert$, chứ không phụ thuộc vào vị trí tuyệt đối. Tích vô hướng thay đổi ra sao khi khoảng cách tăng lên?

### Gợi ý

**Bài 1.** Với 128 mẫu trong 1 giây, bin $k$ ứng với $k$ Hz, nên với tần số nguyên thì chỉ số của giá trị lớn nhất trong các bin từ 1 đến 63 chính là tần số đó. Hãy chọn một số hertz nguyên. Một tần số nằm giữa hai bin sẽ lan sang các bin lân cận, và đỉnh chỉ cho bạn bin gần nhất. Dùng `generate_signal` và `magnitude_spectrum`. Sau khi thêm nhiễu, hãy kiểm tra xem đỉnh có còn ở đúng bin đó không trong khi các bin khác dâng lên.

**Bài 2.** Dùng độ dài là lũy thừa của hai, vì `fft` tách tín hiệu làm đôi. Kiểm tra `max(abs(a - b))` trên toàn bộ các hệ số. Tỉ số thời gian sẽ tăng xấp xỉ theo $N / \log_2 N$.

**Bài 3.** Với tích chập vòng, hãy tính $y[n] = \sum_k h[k] x[(n-k) \bmod 8]$ bằng tay cho $n$ = 0, 1 và 2, rồi so sánh ba giá trị đầu tiên của `convolve_direct` và `convolve_fft`. Tích chập tuyến tính có độ dài 4 + 3 - 1 = 6, nên trước tiên hãy kiểm tra xem độ dài 8 đã đủ dài chưa.

**Bài 4.** Dùng `hann_window`, `hamming_window`, `apply_window` và `power_spectrum`, rồi đếm số đỉnh tách biệt trong khoảng 9 đến 13 Hz. Cả 10 Hz lẫn 12 Hz đều hoàn thành trọn số chu kỳ trong 1 giây, nên có thể trường hợp không dùng cửa sổ lại trông đẹp nhất. Hãy lặp lại với 10.5 Hz và 12.5 Hz để thấy hiện tượng rò rỉ mà cửa sổ giúp giảm bớt.

**Bài 5.** Tính từng mã hóa bằng `positional_encoding(pos, 128)`. So sánh tích vô hướng của cặp vị trí (0, 10) với tích vô hướng của cặp (100, 110): hai giá trị phải khớp nhau tới khoảng 1e-10. Sau đó vẽ đồ thị tích vô hướng theo $\lvert p_1 - p_2 \rvert$ với một $p_1$ cố định.

## Thuật ngữ chính

| Thuật ngữ | Ý nghĩa |
|------|---------------|
| DFT (Biến đổi Fourier rời rạc) | Chuyển $N$ mẫu ở miền thời gian thành $N$ hệ số ở miền tần số. Mỗi hệ số là tương quan với một hàm sin phức ở tần số tương ứng |
| FFT (Biến đổi Fourier nhanh) | Thuật toán $O(N \log N)$ để tính DFT. Thuật toán Cooley-Tukey tách các chỉ số chẵn/lẻ một cách đệ quy |
| DFT ngược | Tái tạo tín hiệu ở miền thời gian từ các hệ số tần số. Cùng công thức với DFT nhưng đảo dấu số mũ và nhân tỉ lệ $1/N$ |
| Bin tần số | Mỗi chỉ số $k$ trong đầu ra của DFT biểu diễn tần số $k f_s/N$ Hz. "Bin" là khe tần số rời rạc đó |
| Thành phần DC | $X[0]$, hệ số ở tần số bằng không. Tỉ lệ với giá trị trung bình của tín hiệu |
| Tần số Nyquist | $f_s/2$, tần số lớn nhất có thể biểu diễn ở tần số lấy mẫu $f_s$. Các tần số cao hơn sẽ bị chồng phổ |
| Phổ công suất | $\lvert X[k] \rvert^2$, bình phương độ lớn của từng hệ số tần số. Cho thấy phân bố năng lượng trên các tần số |
| Phổ pha | $\angle X[k]$, độ lệch pha của từng thành phần tần số. Thường bị bỏ qua khi phân tích |
| Rò rỉ phổ | Thành phần tần số giả tạo sinh ra do coi một tín hiệu không tuần hoàn là tuần hoàn. Giảm bớt được nhờ cửa sổ hóa |
| Hàm cửa sổ | Một hàm vuốt thon (Hann, Hamming, Blackman) áp dụng trước DFT để giảm rò rỉ phổ |
| Twiddle factor | Hàm mũ phức $e^{-2\pi i k/N}$ dùng để kết hợp các DFT con trong phép tính "cánh bướm" của FFT |
| Định lý tích chập | Tích chập trong miền thời gian tương đương với phép nhân từng điểm trong miền tần số. Nền tảng của xử lý tín hiệu và CNN |
| Tích chập vòng | Tích chập trong đó tín hiệu cuộn vòng lại. Đây là thứ mà DFT tính một cách tự nhiên |
| Tích chập tuyến tính | Tích chập tiêu chuẩn, không cuộn vòng. Đạt được bằng cách chèn thêm số 0 trước khi DFT |
| Định lý Parseval | Tổng năng lượng được bảo toàn qua biến đổi Fourier. $\sum \lvert x[n] \rvert^2 = \frac{1}{N} \sum \lvert X[k] \rvert^2$ |
| Chồng phổ (Aliasing) | Khi các tần số trên ngưỡng Nyquist xuất hiện dưới dạng tần số thấp hơn do tần số lấy mẫu không đủ |

## Đọc thêm

- [Cooley & Tukey: An Algorithm for the Machine Calculation of Complex Fourier Series (1965)](https://www.ams.org/journals/mcom/1965-19-090/S0025-5718-1965-0178586-1/) - bài báo FFT gốc đã thay đổi ngành máy tính
- [3Blue1Brown: But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY) - phần giới thiệu trực quan hay nhất về biến đổi Fourier
- [Lee-Thorp và cộng sự: FNet: Mixing Tokens with Fourier Transforms (2021)](https://arxiv.org/abs/2105.03824) - thay thế self-attention bằng FFT trong transformer
- [Smith: The Scientist and Engineer's Guide to Digital Signal Processing](http://www.dspguide.com/) - sách giáo khoa trực tuyến miễn phí trình bày sâu về FFT, cửa sổ hóa và phân tích phổ
- [Vaswani và cộng sự: Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) - mã hóa vị trí dạng sin suy ra từ phép phân tích tần số Fourier
- [Radford và cộng sự: Whisper (2022)](https://arxiv.org/abs/2212.04356) - nhận dạng tiếng nói dùng mel-spectrogram làm biểu diễn đầu vào
