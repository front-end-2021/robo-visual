# Quá trình ngẫu nhiên

> Tính ngẫu nhiên cũng có cấu trúc. Toán học đằng sau các bước đi ngẫu nhiên, chuỗi Markov và mô hình khuếch tán.

**Loại:** Bài học
**Ngôn ngữ:** Python
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 06-07 (xác suất, Bayes)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Mô phỏng bước đi ngẫu nhiên một chiều (1D) và hai chiều (2D), rồi kiểm chứng quy luật tăng theo $\sqrt{n}$ của độ dịch chuyển
- Xây dựng bộ mô phỏng chuỗi Markov và tính phân phối dừng bằng cách phân rã theo trị riêng và vectơ riêng
- Triển khai MCMC Metropolis-Hastings và động lực học Langevin để lấy mẫu từ các phân phối đích
- Liên hệ quá trình khuếch tán thuận với chuyển động Brown và giải thích cách quá trình nghịch sinh dữ liệu

## Vấn đề

Nhiều hệ thống AI có yếu tố ngẫu nhiên biến đổi theo thời gian. Đó không phải là tính ngẫu nhiên tĩnh, mà là tính ngẫu nhiên có cấu trúc, diễn ra theo trình tự: mỗi bước phụ thuộc vào những gì đã xảy ra trước đó.

Mô hình ngôn ngữ sinh từng token một. Mỗi token phụ thuộc vào ngữ cảnh trước đó. Mô hình đưa ra một phân phối xác suất, lấy mẫu từ phân phối đó rồi chuyển sang bước tiếp theo. Đó là một quá trình ngẫu nhiên.

Mô hình khuếch tán thêm nhiễu vào ảnh qua từng bước cho đến khi chỉ còn nhiễu thuần túy. Sau đó, mô hình đảo ngược quá trình, khử nhiễu từng bước cho đến khi tạo ra một ảnh mới. Quá trình thuận là một chuỗi Markov. Quá trình nghịch là một chuỗi Markov chạy theo chiều ngược, với các quy tắc chuyển trạng thái được học.

Tác tử học tăng cường (RL) thực hiện các hành động trong một môi trường. Mỗi hành động dẫn đến một trạng thái mới với xác suất nhất định. Tác tử tuân theo một chính sách ngẫu nhiên trong một môi trường ngẫu nhiên. Toàn bộ quá trình đó là một quá trình ra quyết định Markov.

Lấy mẫu MCMC, công cụ cốt lõi của suy luận Bayes, xây dựng một chuỗi Markov có phân phối dừng chính là phân phối hậu nghiệm mà ta muốn lấy mẫu.

Tất cả các ứng dụng này đều dựa trên bốn ý tưởng nền tảng:
1. Bước đi ngẫu nhiên -- quá trình ngẫu nhiên đơn giản nhất
2. Chuỗi Markov -- tính ngẫu nhiên được mô tả bằng ma trận chuyển trạng thái
3. Động lực học Langevin -- hạ gradient có thêm nhiễu
4. Metropolis-Hastings -- lấy mẫu từ phân phối bất kỳ

## Khái niệm

### Bước đi ngẫu nhiên

Bắt đầu ở vị trí 0. Ở mỗi bước, tung một đồng xu cân bằng. Mặt ngửa: đi sang phải (+1). Mặt sấp: đi sang trái (-1).

Sau $n$ bước, vị trí là tổng của $n$ giá trị ngẫu nhiên $\pm 1$. Kỳ vọng của vị trí bằng 0 (bước đi không thiên lệch). Tuy nhiên, khoảng cách kỳ vọng đến gốc tọa độ tăng theo $\sqrt{n}$.

Điều này có vẻ trái trực giác. Bước đi không thiên lệch, tức không có xu hướng dịch chuyển về phía nào. Tuy vậy, theo thời gian, vị trí có xu hướng cách điểm xuất phát ngày càng xa. Độ lệch chuẩn sau $n$ bước là $\sqrt{n}$.

```
Bước 0:  Vị trí = 0
Bước 1:  Vị trí = +1 hoặc -1
Bước 2:  Vị trí = +2, 0, hoặc -2
...
Bước 100: Khoảng cách kỳ vọng đến gốc tọa độ ~ 10 (sqrt(100))
Bước 10000: Khoảng cách kỳ vọng đến gốc tọa độ ~ 100 (sqrt(10000))
```

**Trong 2D**, mỗi bước đi lên, xuống, trái hoặc phải với xác suất như nhau. Khoảng cách đến gốc tọa độ vẫn tăng theo quy luật $\sqrt{n}$. Quỹ đạo tạo thành một hình có dạng fractal.

**Vì sao lại là $\sqrt{n}$?** Mỗi bước có giá trị +1 hoặc -1 với xác suất bằng nhau. Sau $n$ bước, vị trí là $S_n = X_1 + X_2 + \cdots + X_n$, trong đó mỗi $X_i$ nhận giá trị $\pm 1$. Phương sai của mỗi bước bằng 1 và các bước độc lập với nhau, nên $\mathop{\mathrm{Var}}(S_n) = n$. Độ lệch chuẩn = $\sqrt{n}$. Theo định lý giới hạn trung tâm, $S_n / \sqrt{n}$ hội tụ về phân phối chuẩn tắc.

Quy luật $\sqrt{n}$ xuất hiện ở nhiều nơi trong học máy (ML). Nhiễu của SGD biến thiên theo 1/sqrt(batch_size). Số chiều của biểu diễn nhúng tăng theo $\sqrt{d}$. Căn bậc hai là dấu hiệu đặc trưng khi cộng các đại lượng ngẫu nhiên độc lập.

**Liên hệ với chuyển động Brown.** Xét một bước đi ngẫu nhiên có độ dài mỗi bước là $1/\sqrt{n}$ và thực hiện $n$ bước trên một đơn vị thời gian. Khi $n$ tiến đến vô cùng, bước đi hội tụ về chuyển động Brown $B(t)$ -- một quá trình thời gian liên tục, trong đó $B(t)$ có phân phối chuẩn với kỳ vọng 0 và phương sai $t$.

Chuyển động Brown là nền tảng toán học của khuếch tán. Nó mô tả chuyển động ngẫu nhiên của các hạt trong chất lưu, biến động của giá cổ phiếu và, quan trọng nhất trong ngữ cảnh này, quá trình tạo nhiễu trong các mô hình khuếch tán.

**Bài toán phá sản của người đánh bạc.** Xét một người đi ngẫu nhiên bắt đầu ở vị trí $k$, với hai biên hấp thụ tại 0 và $N$. Xác suất chạm $N$ trước khi chạm 0 là bao nhiêu? Với bước đi không thiên lệch: $P(\text{reach } N) = k/N$. Kết quả đơn giản đến bất ngờ. Nó liên quan đến lý thuyết martingale: bước đi ngẫu nhiên không thiên lệch là một martingale (kỳ vọng của giá trị tương lai = giá trị hiện tại).

### Chuỗi Markov

Chuỗi Markov là một hệ chuyển giữa các trạng thái theo những xác suất cố định. Tính chất cốt lõi là trạng thái tiếp theo chỉ phụ thuộc vào trạng thái hiện tại, không phụ thuộc vào lịch sử.

```math
P(X_{t+1} = j \mid X_t = i, X_{t-1} = \ldots) = P(X_{t+1} = j \mid X_t = i)
```

Đây là tính chất Markov. Nhờ đó, ta có thể mô tả toàn bộ diễn biến của hệ bằng ma trận chuyển trạng thái $P$:

```math
P[i][j] = \text{probability of going from state } i \text{ to state } j
```

Tổng các phần tử trên mỗi hàng của $P$ bằng 1 (bước tiếp theo luôn phải rơi vào một trạng thái nào đó).

**Ví dụ -- Thời tiết:**

```
Các trạng thái: Nắng (0), Mưa (1), Có mây (2)

P = [[0.7, 0.1, 0.2],    (nếu trời nắng: 70% nắng, 10% mưa, 20% có mây)
     [0.3, 0.4, 0.3],    (nếu trời mưa: 30% nắng, 40% mưa, 30% có mây)
     [0.4, 0.2, 0.4]]    (nếu trời có mây: 40% nắng, 20% mưa, 40% có mây)
```

Bắt đầu ở một trạng thái bất kỳ. Sau nhiều lần chuyển trạng thái, phân phối của các trạng thái hội tụ về phân phối dừng $\pi$, thỏa mãn $\pi P = \pi$. Đây là vectơ riêng trái của $P$ ứng với trị riêng 1.

Với chuỗi thời tiết, phân phối dừng là [0.55, 0.18, 0.27]. Về lâu dài, trời nắng 55% thời gian, bất kể trạng thái ban đầu là gì.

```mermaid
graph LR
    S["Sunny"] -->|0.7| S
    S -->|0.1| R["Rainy"]
    S -->|0.2| C["Cloudy"]
    R -->|0.3| S
    R -->|0.4| R
    R -->|0.3| C
    C -->|0.4| S
    C -->|0.2| R
    C -->|0.4| C
```

**Tính phân phối dừng.** Có hai cách:

1. **Phương pháp lũy thừa**: nhân lặp một phân phối ban đầu bất kỳ với $P$. Sau đủ số lần lặp, phân phối sẽ hội tụ.
2. **Phương pháp trị riêng**: tìm vectơ riêng trái của $P$ ứng với trị riêng 1. Đó chính là vectơ riêng của $P^T$ ứng với trị riêng 1.

Cả hai cách đều yêu cầu chuỗi thỏa mãn các điều kiện hội tụ.

**Điều kiện hội tụ.** Một chuỗi Markov hội tụ về một phân phối dừng duy nhất nếu chuỗi đó:
- **Bất khả quy**: từ mỗi trạng thái đều có thể đi tới mọi trạng thái khác
- **Không tuần hoàn**: chuỗi không lặp theo một chu kỳ cố định

Hầu hết các chuỗi thường gặp trong học máy đều thỏa mãn cả hai điều kiện.

**Trạng thái hấp thụ.** Một trạng thái là trạng thái hấp thụ nếu khi đã đi vào thì không thể rời khỏi đó ($P[i][i] = 1$). Chuỗi Markov hấp thụ mô tả các quá trình có trạng thái kết thúc, chẳng hạn khi một ván chơi kết thúc, một khách hàng ngừng sử dụng dịch vụ hoặc một chuỗi token gặp token kết thúc văn bản.

**Thời gian trộn.** Cần bao nhiêu bước để chuỗi "gần" phân phối dừng? Nói chính xác, đó là số bước cần thiết để khoảng cách biến thiên toàn phần giữa phân phối của chuỗi và phân phối dừng giảm xuống dưới một ngưỡng nhất định. Trộn nhanh nghĩa là cần ít bước. Với chuỗi khả nghịch, khe phổ của $P$ (1 trừ độ lớn lớn nhất trong các trị riêng khác 1) chi phối thời gian trộn. Khe phổ càng lớn, chuỗi trộn càng nhanh.

### Liên hệ với mô hình ngôn ngữ

Việc sinh token trong mô hình ngôn ngữ có thể xem gần đúng là một quá trình Markov. Với ngữ cảnh hiện tại, mô hình đưa ra phân phối xác suất cho token tiếp theo. Tham số nhiệt độ điều chỉnh độ tập trung của phân phối:

```math
P(\text{token}_i) = \frac{\exp(\text{logit}_i / \text{temperature})}{\sum_j \exp(\text{logit}_j / \text{temperature})}
```

- Nhiệt độ = 1.0: phân phối gốc
- Nhiệt độ < 1.0: tập trung hơn (mang tính tất định hơn)
- Nhiệt độ > 1.0: dàn đều hơn (ngẫu nhiên hơn)
- Nhiệt độ $\to 0$: argmax (chọn tham lam)

Lấy mẫu top-k chỉ giữ lại $k$ token có xác suất cao nhất. Lấy mẫu top-p (nucleus) chỉ giữ lại tập token nhỏ nhất có tổng xác suất vượt quá $p$. Cả hai cách đều làm thay đổi các xác suất chuyển trạng thái Markov.

### Chuyển động Brown

Chuyển động Brown là giới hạn theo thời gian liên tục của bước đi ngẫu nhiên. Vị trí $B(t)$ có ba tính chất:
1. $B(0) = 0$
2. $B(t) - B(s)$ có phân phối chuẩn với kỳ vọng 0 và phương sai $t - s$ (với $t > s$)
3. Các số gia trên những khoảng thời gian không chồng lấn độc lập với nhau

Chuyển động Brown liên tục nhưng không khả vi tại bất kỳ điểm nào: quỹ đạo dao động ở mọi thang đo. Trong mặt phẳng, quỹ đạo có số chiều fractal bằng 2.

Trong mô phỏng rời rạc, ta xấp xỉ chuyển động Brown như sau:

```math
B(t + dt) = B(t) + \sqrt{dt} \, z, \quad \text{where } z \sim \mathcal{N}(0, 1)
```

Quy luật tỷ lệ theo $\sqrt{dt}$ rất quan trọng. Nó xuất phát từ việc áp dụng định lý giới hạn trung tâm cho các bước đi ngẫu nhiên.

### Động lực học Langevin

Phương pháp hạ gradient tìm giá trị nhỏ nhất của một hàm. Động lực học Langevin cho phép lấy mẫu từ phân phối xác suất tỷ lệ với $\exp(-U(x)/T)$, trong đó $U$ là hàm năng lượng và $T$ là nhiệt độ.

```math
x_{t+1} = x_t - dt \, \nabla U(x_t) + \sqrt{2 T \, dt} \, z_t
```

Hai lực tác dụng lên hạt:
1. **Lực do gradient** ($-dt \cdot \nabla U$): đẩy hạt về phía có năng lượng thấp (như trong phương pháp hạ gradient)
2. **Lực ngẫu nhiên** ($\sqrt{2T dt} \cdot z$): đẩy hạt theo các hướng ngẫu nhiên (để khám phá)

Ở nhiệt độ $T = 0$, đây chỉ là phương pháp hạ gradient. Ở nhiệt độ cao, chuyển động gần giống bước đi ngẫu nhiên. Ở nhiệt độ phù hợp, hạt khám phá địa hình năng lượng và dành nhiều thời gian hơn ở các vùng năng lượng thấp.

**Liên hệ với mô hình khuếch tán.** Quá trình thuận của mô hình khuếch tán là:

```math
x_t = \sqrt{\alpha_t} \, x_{t-1} + \sqrt{1 - \alpha_t} \cdot \text{noise}
```

Đây là một chuỗi Markov trộn dần dữ liệu với nhiễu. Sau đủ số bước, $x_T$ là nhiễu Gauss thuần túy.

Quá trình nghịch, đi từ nhiễu trở lại dữ liệu, cũng là một chuỗi Markov, nhưng các xác suất chuyển trạng thái do một mạng nơ-ron học được. Mạng học cách dự đoán nhiễu đã được thêm vào ở từng bước, rồi trừ phần nhiễu đó đi.

```mermaid
graph LR
    subgraph "Forward Process (add noise)"
        X0["x_0 (data)"] -->|"+ noise"| X1["x_1"]
        X1 -->|"+ noise"| X2["x_2"]
        X2 -->|"..."| XT["x_T (pure noise)"]
    end
    subgraph "Reverse Process (denoise)"
        XT2["x_T (noise)"] -->|"neural net"| XR2["x_{T-1}"]
        XR2 -->|"neural net"| XR1["x_{T-2}"]
        XR1 -->|"..."| XR0["x_0 (generated data)"]
    end
```

### MCMC: Monte Carlo theo chuỗi Markov

Đôi khi ta cần lấy mẫu từ một phân phối $p(x)$ mà ta có thể tính được mật độ chưa chuẩn hóa, nhưng không thể lấy mẫu trực tiếp. Phân phối hậu nghiệm Bayes là ví dụ điển hình: ta biết tích của hàm hợp lý và phân phối tiên nghiệm, nhưng việc tính hằng số chuẩn hóa là không khả thi.

**Metropolis-Hastings** xây dựng một chuỗi Markov có phân phối dừng là $p(x)$:

1. Bắt đầu ở một vị trí $x$
2. Đề xuất vị trí mới $x'$ từ phân phối đề xuất $Q(x' \mid x)$
3. Tính tỷ số chấp nhận: $a = p(x') Q(x \mid x') / (p(x) Q(x' \mid x))$
4. Chấp nhận $x'$ với xác suất $\min(1, a)$. Nếu không, giữ nguyên vị trí $x$.
5. Lặp lại.

Nếu $Q$ đối xứng (ví dụ, $Q(x' \mid x) = Q(x \mid x') = \mathcal{N}(x, \sigma^2){}$), tỷ số rút gọn thành $a = p(x') / p(x)$. Ta chỉ cần tỷ số xác suất vì hằng số chuẩn hóa triệt tiêu.

Chuỗi được bảo đảm hội tụ về $p(x)$ dưới một số điều kiện không quá nghiêm ngặt. Tuy nhiên, quá trình hội tụ có thể chậm nếu bước đề xuất quá nhỏ (di chuyển như bước đi ngẫu nhiên) hoặc quá lớn (hay bị từ chối). Điều chỉnh phân phối đề xuất chính là phần cần nhiều kinh nghiệm khi dùng MCMC.

**Vì sao phương pháp này hoạt động?** Tỷ số chấp nhận bảo đảm cân bằng chi tiết: xác suất đang ở $x$ và chuyển tới $x'$ bằng xác suất đang ở $x'$ và chuyển tới $x$. Từ cân bằng chi tiết, suy ra $p(x)$ là phân phối dừng của chuỗi. Vì vậy, sau đủ số bước, ta thu được các mẫu từ $p(x)$.

**Lưu ý khi áp dụng:**
- **Giai đoạn khởi động (burn-in)**: bỏ $N$ mẫu đầu tiên. Chuỗi cần thời gian để đi từ điểm xuất phát đến phân phối dừng.
- **Lấy mẫu thưa (thinning)**: cứ $k$ mẫu thì giữ lại một mẫu để giảm tự tương quan.
- **Nhiều chuỗi**: chạy vài chuỗi từ các điểm xuất phát khác nhau. Nếu chúng hội tụ về cùng một phân phối, đó là dấu hiệu cho thấy quá trình đã hội tụ.
- **Tỷ lệ chấp nhận**: với phân phối đề xuất Gauss trong $d$ chiều, tỷ lệ chấp nhận tối ưu là khoảng 23% (Roberts & Rosenthal, 2001). Tỷ lệ quá cao cho thấy chuỗi hầu như không dịch chuyển. Tỷ lệ quá thấp nghĩa là hầu như mọi đề xuất đều bị từ chối.

### Quá trình ngẫu nhiên trong AI

| Quá trình | Ứng dụng trong AI |
|---------|---------------|
| Bước đi ngẫu nhiên | Khám phá trong RL, biểu diễn nhúng Node2Vec |
| Chuỗi Markov | Sinh văn bản, lấy mẫu MCMC |
| Chuyển động Brown | Mô hình khuếch tán (quá trình thuận) |
| Động lực học Langevin | Mô hình sinh dựa trên hàm score, SGLD |
| Quá trình ra quyết định Markov | Học tăng cường |
| Metropolis-Hastings | Suy luận Bayes, lấy mẫu từ phân phối hậu nghiệm |

```figure
random-walk-diffusion
```

## Tự triển khai

### Bước 1: Bộ mô phỏng bước đi ngẫu nhiên

```python
import numpy as np

def random_walk_1d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    steps = rng.choice([-1, 1], size=n_steps)
    positions = np.concatenate([[0], np.cumsum(steps)])
    return positions


def random_walk_2d(n_steps, seed=None):
    rng = np.random.RandomState(seed)
    directions = rng.choice(4, size=n_steps)
    dx = np.zeros(n_steps)
    dy = np.zeros(n_steps)
    dx[directions == 0] = 1   # phải
    dx[directions == 1] = -1  # trái
    dy[directions == 2] = 1   # lên
    dy[directions == 3] = -1  # xuống
    x = np.concatenate([[0], np.cumsum(dx)])
    y = np.concatenate([[0], np.cumsum(dy)])
    return x, y
```

Trong mô phỏng 1D, ta lưu các tổng tích lũy. Mỗi bước có giá trị +1 hoặc -1. Vị trí sau $n$ bước là tổng của các giá trị đó. Phương sai tăng tuyến tính theo $n$, nên độ lệch chuẩn tăng theo $\sqrt{n}$.

### Bước 2: Chuỗi Markov

```python
class MarkovChain:
    def __init__(self, transition_matrix, state_names=None):
        self.P = np.array(transition_matrix, dtype=float)
        self.n_states = len(self.P)
        self.state_names = state_names or [str(i) for i in range(self.n_states)]

    def step(self, current_state, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        probs = self.P[current_state]
        return rng.choice(self.n_states, p=probs)

    def simulate(self, start_state, n_steps, seed=None):
        rng = np.random.RandomState(seed)
        states = [start_state]
        current = start_state
        for _ in range(n_steps):
            current = self.step(current, rng)
            states.append(current)
        return states

    def stationary_distribution(self):
        eigenvalues, eigenvectors = np.linalg.eig(self.P.T)
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        stationary = np.real(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()
        return np.abs(stationary)
```

Phân phối dừng là vectơ riêng trái của $P$ ứng với trị riêng 1. Ta tìm vectơ này bằng cách tính các vectơ riêng của $P^T$ (phép chuyển vị biến vectơ riêng trái thành vectơ riêng phải).

### Bước 3: Động lực học Langevin

```python
def langevin_dynamics(grad_U, x0, dt, temperature, n_steps, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    trajectory = [x.copy()]
    for _ in range(n_steps):
        noise = rng.randn(*x.shape)
        x = x - dt * grad_U(x) + np.sqrt(2 * temperature * dt) * noise
        trajectory.append(x.copy())
    return np.array(trajectory)
```

Gradient đẩy $x$ về vùng năng lượng thấp. Nhiễu giúp nó không bị mắc kẹt. Ở trạng thái cân bằng, phân phối của các mẫu tỷ lệ với $\exp(-U(x)/\text{temperature})$.

### Bước 4: Metropolis-Hastings

```python
def metropolis_hastings(target_log_prob, proposal_std, x0, n_samples, seed=None):
    rng = np.random.RandomState(seed)
    x = np.array(x0, dtype=float)
    samples = [x.copy()]
    accepted = 0
    for _ in range(n_samples - 1):
        x_proposed = x + rng.randn(*x.shape) * proposal_std
        log_ratio = target_log_prob(x_proposed) - target_log_prob(x)
        if np.log(rng.rand()) < log_ratio:
            x = x_proposed
            accepted += 1
        samples.append(x.copy())
    acceptance_rate = accepted / (n_samples - 1)
    return np.array(samples), acceptance_rate
```

Thuật toán đề xuất một điểm mới, chấp nhận nếu điểm đó có xác suất cao hơn (nếu không, chấp nhận với xác suất tỷ lệ với tỷ số), rồi lặp lại. Tỷ lệ chấp nhận nên vào khoảng 23-50% để chuỗi trộn tốt.

## Ứng dụng

Trong thực tế, ta thường dùng các thư viện có sẵn để chạy những thuật toán này. Tuy nhiên, hiểu cách chúng hoạt động sẽ giúp tìm lỗi và tinh chỉnh.

```python
import numpy as np

rng = np.random.RandomState(42)
walk = np.cumsum(rng.choice([-1, 1], size=10000))
print(f"Final position: {walk[-1]}")
print(f"Expected distance: {np.sqrt(10000):.1f}")
print(f"Actual distance: {abs(walk[-1])}")
```

### Dùng numpy với ma trận chuyển trạng thái

```python
import numpy as np

P = np.array([[0.7, 0.1, 0.2],
              [0.3, 0.4, 0.3],
              [0.4, 0.2, 0.4]])

distribution = np.array([1.0, 0.0, 0.0])
for _ in range(100):
    distribution = distribution @ P

print(f"Stationary distribution: {np.round(distribution, 4)}")
```

Nhân lặp phân phối ban đầu với $P$. Sau đủ số lần lặp, phân phối hội tụ về phân phối dừng, bất kể xuất phát từ đâu. Đây là phương pháp lũy thừa để tìm vectơ riêng trái trội.

### Liên hệ với các thư viện và framework thực tế

- **Khuếch tán với PyTorch:** `DDPMScheduler` trong `diffusers` của Hugging Face triển khai các chuỗi Markov thuận và nghịch
- **NumPyro / PyMC:** Dùng MCMC (bộ lấy mẫu NUTS, một phương pháp cải tiến so với Metropolis-Hastings) để suy luận Bayes
- **Gymnasium (RL):** Hàm thực hiện một bước trong môi trường xác định một quá trình ra quyết định Markov

### Kiểm tra sự hội tụ của chuỗi Markov

```python
import numpy as np

P = np.array([[0.9, 0.1], [0.3, 0.7]])

eigenvalues = np.linalg.eigvals(P)
spectral_gap = 1 - sorted(np.abs(eigenvalues))[-2]
print(f"Eigenvalues: {eigenvalues}")
print(f"Spectral gap: {spectral_gap:.4f}")
print(f"Approximate mixing time: {1/spectral_gap:.1f} steps")
```

Khe phổ cho biết chuỗi quên trạng thái ban đầu nhanh đến mức nào. Khe phổ bằng 0.2 tương ứng với khoảng 5 bước để trộn, còn khe phổ bằng 0.01 tương ứng với khoảng 100 bước. Hãy luôn kiểm tra đại lượng này trước khi chạy mô phỏng dài vì chuỗi trộn chậm sẽ tốn tài nguyên tính toán.

## Đầu ra

Bài học này tạo ra:
- `outputs/prompt-stochastic-process-advisor.md` -- một prompt giúp xác định cách mô hình hóa bằng quá trình ngẫu nhiên phù hợp với bài toán cụ thể

## Các mối liên hệ

| Khái niệm | Ứng dụng |
|---------|------------------|
| Bước đi ngẫu nhiên | Biểu diễn nhúng đồ thị Node2Vec, khám phá trong RL |
| Chuỗi Markov | Sinh token trong LLM, lấy mẫu MCMC |
| Chuyển động Brown | Quá trình khuếch tán thuận trong DDPM, mô hình dựa trên SDE |
| Động lực học Langevin | Mô hình sinh dựa trên hàm score, động lực học Langevin với gradient ngẫu nhiên (SGLD) |
| Phân phối dừng | Phân phối đích mà MCMC hội tụ về, PageRank |
| Metropolis-Hastings | Lấy mẫu từ phân phối hậu nghiệm Bayes, tôi luyện mô phỏng |
| Nhiệt độ | Lấy mẫu trong LLM, khám phá Boltzmann trong RL, tôi luyện mô phỏng |
| Thời gian trộn | Tốc độ hội tụ của MCMC, phân tích khe phổ |
| Trạng thái hấp thụ | Token kết thúc chuỗi, trạng thái kết thúc trong RL |
| Cân bằng chi tiết | Bảo đảm tính đúng đắn của các bộ lấy mẫu MCMC |

Mô hình khuếch tán đáng được chú ý riêng. DDPM (Ho và cộng sự, 2020) định nghĩa một chuỗi Markov thuận:

```math
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t; \sqrt{1-\beta_t} \, x_{t-1}, \beta_t I\right)
```

trong đó $\beta_t$ được xác định theo lịch thêm nhiễu. Sau $T$ bước, $x_T$ xấp xỉ tuân theo phân phối $\mathcal{N}(0, I)$. Quá trình nghịch được tham số hóa bằng một mạng nơ-ron dự đoán nhiễu:

```math
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\left(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2 I\right)
```

Mỗi bước sinh dữ liệu là một bước trong một chuỗi Markov đã được học. Hiểu chuỗi Markov giúp ta hiểu các mô hình khuếch tán sinh dữ liệu như thế nào và vì sao chúng làm được điều đó.

SGLD (động lực học Langevin với gradient ngẫu nhiên) kết hợp hạ gradient theo lô nhỏ với nhiễu Langevin. Thay vì tính toàn bộ gradient, ta dùng một ước lượng ngẫu nhiên và thêm nhiễu đã được hiệu chỉnh. Khi tốc độ học giảm dần, SGLD chuyển từ tối ưu hóa sang lấy mẫu. Nhờ vậy, ta thu được các mẫu xấp xỉ từ phân phối hậu nghiệm Bayes mà không cần một quy trình lấy mẫu riêng. Đây là một trong những cách đơn giản nhất để ước lượng độ bất định của mạng nơ-ron.

Điểm chung quan trọng là các quá trình ngẫu nhiên không chỉ là công cụ lý thuyết. Chúng là cơ chế tính toán bên trong các hệ thống AI hiện đại. Khi chỉnh nhiệt độ của một LLM, ta đang điều chỉnh một chuỗi Markov. Khi huấn luyện một mô hình khuếch tán, ta đang học cách đảo ngược một quá trình giống chuyển động Brown. Khi thực hiện suy luận Bayes, ta đang xây dựng một chuỗi hội tụ về phân phối hậu nghiệm.

## Bài tập

1. **Mô phỏng 1000 lượt đi ngẫu nhiên, mỗi lượt gồm 10000 bước.** Vẽ phân phối của các vị trí cuối. Kiểm chứng rằng đó xấp xỉ là phân phối Gauss với kỳ vọng 0 và độ lệch chuẩn $\sqrt{10000} = 100$.

2. **Xây dựng bộ sinh văn bản bằng chuỗi Markov.** Huấn luyện trên một tập văn bản nhỏ: với mỗi từ, đếm số lần chuyển sang từng từ đứng ngay sau nó. Xây dựng ma trận chuyển trạng thái. Sinh câu mới bằng cách lấy mẫu từ chuỗi.

3. **Triển khai phương pháp tôi luyện mô phỏng** bằng Metropolis-Hastings. Bắt đầu ở nhiệt độ cao (chấp nhận gần như mọi đề xuất) rồi hạ nhiệt dần (chỉ chấp nhận các đề xuất cải thiện kết quả). Dùng phương pháp này để tìm giá trị nhỏ nhất của một hàm có nhiều cực tiểu cục bộ.

4. **So sánh động lực học Langevin ở các nhiệt độ khác nhau.** Lấy mẫu từ thế năng hai giếng $U(x) = (x^2 - 1)^2$. Ở nhiệt độ thấp, các mẫu tập trung ở một giếng. Ở nhiệt độ cao, các mẫu trải ra ở cả hai giếng. Tìm nhiệt độ tới hạn tại đó chuỗi bắt đầu trộn giữa hai giếng.

5. **Triển khai quá trình khuếch tán thuận.** Bắt đầu với một tín hiệu 1D (ví dụ, sóng sin). Thêm nhiễu dần qua 100 bước theo lịch thêm nhiễu tuyến tính. Minh họa cách tín hiệu suy giảm cho đến khi chỉ còn nhiễu thuần túy. Sau đó, triển khai một bộ khử nhiễu đơn giản để đảo ngược quá trình (chẳng hạn chỉ trừ đi phần nhiễu ước lượng).

### Gợi ý

**Bài 1.** Gọi `random_walk_1d(10000, seed=i)` với 1000 giá trị seed và ghi lại vị trí cuối của mỗi lượt. Kiểm tra xem giá trị trung bình có gần 0, độ lệch chuẩn có gần 100 và khoảng 68% vị trí cuối có nằm trong khoảng từ -100 đến 100 hay không.

**Bài 2.** Đếm số lần xuất hiện của từng cặp từ liên tiếp, rồi chia mỗi phần tử trên một hàng cho tổng của hàng đó để tổng mỗi hàng bằng 1. Truyền ma trận vào `MarkovChain(transition_matrix, state_names)` rồi gọi `simulate`. Kiểm tra xem mọi cặp từ liên tiếp trong đầu ra có xuất hiện trong tập văn bản hay không.

**Bài 3.** Chấp nhận một điểm kém hơn với xác suất $\exp(-\Delta / T)$ và nhân $T$ với một hệ số như 0.99 sau mỗi bước. Thử với một hàm đã biết giá trị nhỏ nhất rồi đối chiếu kết quả với phép tìm kiếm trên một lưới mịn.

**Bài 4.** Gradient là $4x(x^2 - 1)$, nên hãy truyền hàm gradient đó vào `langevin_dynamics(grad_U, x0, dt, temperature, n_steps)`. Rào thế tại $x = 0$ có độ cao 1. Hãy đếm số lần $x$ đổi dấu ở các mức nhiệt độ từ 0.05 đến 1 và tìm mức nhiệt độ mà tại đó số lần đổi dấu bắt đầu tăng nhanh.

**Bài 5.** Gọi `diffusion_forward(signal, 100)` và tính $\bar{\alpha}$ ở bước cuối bằng tích của các thừa số $(1 - \beta_t)$. Nếu $\bar{\alpha}$ còn xa 0, tín hiệu vẫn chưa trở thành nhiễu thuần túy, vì vậy hãy tăng `beta_end`. Trước tiên, kiểm tra bộ khử nhiễu bằng nhiễu thực tế đã thêm vào: khi đó $(x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon)/\sqrt{\bar{\alpha}_t}$ phải khôi phục chính xác tín hiệu ban đầu.

## Thuật ngữ chính

| Thuật ngữ | Cách nói thông thường | Ý nghĩa chính xác |
|------|----------------|----------------------|
| Bước đi ngẫu nhiên | "Tung xu để quyết định hướng đi" | Quá trình trong đó vị trí thay đổi theo một số gia ngẫu nhiên ở mỗi bước |
| Tính chất Markov | "Không nhớ quá khứ" | Tương lai chỉ phụ thuộc vào trạng thái hiện tại, không phụ thuộc vào lịch sử |
| Ma trận chuyển trạng thái | "Bảng xác suất" | $P[i][j]$ = xác suất chuyển từ trạng thái $i$ sang trạng thái $j$ |
| Phân phối dừng | "Trung bình dài hạn" | Phân phối $\pi$ thỏa mãn $\pi P = \pi$ -- trạng thái cân bằng của chuỗi |
| Chuyển động Brown | "Dao động ngẫu nhiên" | Giới hạn theo thời gian liên tục của bước đi ngẫu nhiên, $B(t) \sim \mathcal{N}(0, t)$ |
| Động lực học Langevin | "Hạ gradient có thêm nhiễu" | Quy tắc cập nhật kết hợp gradient tất định với nhiễu ngẫu nhiên |
| MCMC | "Bước đi về phía đích" | Xây dựng một chuỗi Markov có phân phối dừng là phân phối mong muốn |
| Metropolis-Hastings | "Đề xuất rồi chấp nhận hoặc từ chối" | Thuật toán MCMC dùng tỷ số chấp nhận để bảo đảm hội tụ |
| Nhiệt độ | "Núm chỉnh độ ngẫu nhiên" | Tham số điều chỉnh sự đánh đổi giữa khám phá và khai thác |
| Quá trình khuếch tán | "Thêm nhiễu, bỏ nhiễu" | Quá trình thuận thêm nhiễu dần. Quá trình nghịch loại bỏ dần nhiễu để sinh dữ liệu. |

## Tài liệu đọc thêm

- **Ho, Jain, Abbeel (2020)** -- "Denoising Diffusion Probabilistic Models." Bài báo về DDPM mở đường cho sự phát triển của các mô hình khuếch tán. Trình bày rõ cách suy ra chuỗi Markov thuận và nghịch.
- **Song & Ermon (2019)** -- "Generative Modeling by Estimating Gradients of the Data Distribution." Phương pháp dựa trên hàm score, dùng động lực học Langevin để lấy mẫu.
- **Roberts & Rosenthal (2004)** -- "General state space Markov chains and MCMC algorithms." Lý thuyết giải thích khi nào và vì sao MCMC hoạt động.
- **Norris (1997)** -- "Markov Chains." Giáo trình kinh điển về chuỗi Markov, bao gồm sự hội tụ, phân phối dừng và thời gian chạm.
- **Welling & Teh (2011)** -- "Bayesian Learning via Stochastic Gradient Langevin Dynamics." Kết hợp SGD với động lực học Langevin để thực hiện suy luận Bayes có khả năng mở rộng.
