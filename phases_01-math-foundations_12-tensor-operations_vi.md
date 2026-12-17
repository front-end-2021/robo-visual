# Các phép toán trên tensor

> Tensor là ngôn ngữ chung giữa dữ liệu và học sâu. Mọi ảnh, mọi câu, mọi gradient đều chảy qua chúng.

**Loại:** Xây dựng
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 01 (Trực giác đại số tuyến tính), 02 (Vectơ, ma trận và các phép toán)
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Cài đặt từ đầu một lớp tensor với shape, stride, reshape, transpose và các phép toán theo từng phần tử
- Áp dụng quy tắc broadcasting để thực hiện phép toán trên các tensor có shape khác nhau mà không cần sao chép dữ liệu
- Viết biểu thức einsum cho tích vô hướng, phép nhân ma trận, tích ngoài và các phép toán theo batch
- Theo dõi chính xác shape của tensor qua từng bước của multi-head attention

## Vấn đề

Bạn xây dựng một transformer. Luồng forward trông rất gọn gàng. Bạn chạy thử và nhận được: `RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x768 and 512x768)`. Bạn nhìn chằm chằm vào các shape. Bạn thử transpose. Bây giờ nó báo `Expected 4D input (got 3D input)`. Bạn thêm một unsqueeze. Rồi một thứ khác lại hỏng.

Lỗi shape là lỗi phổ biến nhất trong mã học sâu. Về mặt khái niệm, chúng không khó -- mỗi phép toán đều có một hợp đồng về shape -- nhưng chúng nhân lên rất nhanh. Một transformer có hàng chục phép reshape, transpose và broadcast được nối với nhau. Chỉ cần sai một trục là lỗi sẽ lan ra. Tệ hơn, một số lỗi shape hoàn toàn không báo lỗi. Chúng âm thầm tạo ra kết quả vô nghĩa do broadcast theo sai chiều hoặc lấy tổng trên sai trục.

Ma trận phù hợp để biểu diễn quan hệ từng cặp giữa hai tập đối tượng. Dữ liệu thực tế không nằm gọn trong hai chiều. Một batch gồm 32 ảnh RGB kích thước 224x224 là một tensor 4D: `(32, 3, 224, 224)`. Self-attention với 12 head cũng là 4D: `(batch, heads, seq_len, head_dim)`. Bạn cần một cấu trúc dữ liệu tổng quát hóa cho bất kỳ số chiều nào, với các phép toán có thể kết hợp gọn gàng trên tất cả các chiều đó. Cấu trúc đó chính là tensor. Nắm vững các phép toán của nó, lỗi shape sẽ trở nên cực kỳ dễ gỡ lỗi.

## Khái niệm

### Tensor là gì

Tensor là một mảng nhiều chiều gồm các số có cùng kiểu dữ liệu. Số chiều của nó là **hạng** (hay **bậc**). Mỗi chiều là một **trục**. **Shape** là một tuple liệt kê kích thước theo từng trục.

```mermaid
graph LR
    S["Vô hướng (Scalar)<br/>hạng 0<br/>shape: ()"] --> V["Vectơ (Vector)<br/>hạng 1<br/>shape: (3,)"]
    V --> M["Ma trận (Matrix)<br/>hạng 2<br/>shape: (2,3)"]
    M --> T3["Tensor 3D<br/>hạng 3<br/>shape: (2,2,2)"]
    T3 --> T4["Tensor 4D<br/>hạng 4<br/>shape: (B,C,H,W)"]
```

Tổng số phần tử bằng tích của tất cả các kích thước. Một shape `(2, 3, 4)` chứa $2 \cdot 3 \cdot 4 = 24$ phần tử.

### Shape của tensor trong học sâu

Các kiểu dữ liệu khác nhau được ánh xạ sang những shape tensor cụ thể theo quy ước.

```mermaid
graph TD
    subgraph Vision ["Thị giác"]
        V1["(B, C, H, W)<br/>32, 3, 224, 224"]
    end
    subgraph NLP
        N1["(B, T, D)<br/>16, 128, 768"]
    end
    subgraph Attention
        A1["(B, H, T, D)<br/>16, 12, 128, 64"]
    end
    subgraph Weights ["Trọng số"]
        W1["Linear: (out, in)<br/>Conv2D: (out_c, in_c, kH, kW)<br/>Embedding: (vocab, dim)"]
    end
```

PyTorch dùng NCHW (kênh đứng trước). TensorFlow mặc định dùng NHWC (kênh đứng sau). Bố cục không khớp nhau sẽ làm chậm âm thầm hoặc gây lỗi.

### Bố cục bộ nhớ hoạt động như thế nào

Một mảng 2D trong bộ nhớ là một chuỗi 1D gồm các byte. **Stride** cho biết cần bỏ qua bao nhiêu phần tử để đi một bước dọc theo mỗi trục.

```mermaid
graph LR
    subgraph "Thứ tự hàng (row-major, C order)"
        R["a b c d e f<br/>stride: (3, 1)"]
    end
    subgraph "Thứ tự cột (column-major, F order)"
        C["a d b e c f<br/>stride: (1, 2)"]
    end
```

Transpose không di chuyển dữ liệu. Nó hoán đổi các stride, khiến tensor trở thành **không liên tục** (non-contiguous) -- các phần tử của một hàng không còn nằm kề nhau trong bộ nhớ.

### Quy tắc broadcasting

Broadcasting cho phép thực hiện phép toán trên các tensor có shape khác nhau mà không cần sao chép dữ liệu. Căn các shape từ bên phải. Hai chiều tương thích khi chúng bằng nhau hoặc một trong hai bằng 1. Tensor có ít chiều hơn sẽ được đệm thêm số 1 ở bên trái.

```
Tensor A:     (8, 1, 6, 1)
Tensor B:        (7, 1, 5)
B đã đệm:     (1, 7, 1, 5)
Kết quả:      (8, 7, 6, 5)
```

### Einsum: phép toán tensor phổ quát

Einstein summation gắn một chữ cái cho mỗi trục. Các trục có trong đầu vào nhưng không có trong đầu ra sẽ được lấy tổng. Các trục có mặt ở cả đầu vào lẫn đầu ra được giữ lại.

```mermaid
graph LR
    subgraph "matmul: ik,kj -> ij"
        A["A(I,K)"] --> |"lấy tổng theo k"| C["C(I,J)"]
        B["B(K,J)"] --> |"lấy tổng theo k"| C
    end
```

Các mẫu thường gặp: `i,i->` (tích vô hướng), `i,j->ij` (tích ngoài), `ii->` (vết, trace), `ij->ji` (chuyển vị), `bij,bjk->bik` (nhân ma trận theo batch), `bhtd,bhsd->bhts` (điểm attention).

```figure
tensor-broadcast
```

## Xây dựng

Mã nằm trong `code/tensors.py`. Mỗi bước đều tham chiếu đến phần cài đặt trong file đó. Bản port sang TypeScript trong `code/tensors.ts` in ra cùng kết quả.

```bash
python3 code/tensors.py
npx tsx code/tensors.ts
```

### Bước 1: Lưu trữ tensor và stride

Một tensor lưu một danh sách phẳng gồm các số, cùng với metadata về shape. Stride cho logic đánh chỉ số biết cách ánh xạ chỉ số đa chiều sang vị trí trong danh sách phẳng.

```python
class Tensor:
    def __init__(self, data, shape=None):
        if isinstance(data, (list, tuple)):
            self._data, self._shape = self._flatten_nested(data)
        elif isinstance(data, np.ndarray):
            self._data = data.flatten().tolist()
            self._shape = tuple(data.shape)
        else:
            self._data = [data]
            self._shape = ()

        if shape is not None:
            total = reduce(lambda a, b: a * b, shape, 1)
            if total != len(self._data):
                raise ValueError(
                    f"Cannot reshape {len(self._data)} elements into shape {shape}"
                )
            self._shape = tuple(shape)

        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        if len(shape) == 0:
            return ()
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)
```

Với shape `(3, 4)`, các stride là `(4, 1)` -- bỏ qua 4 phần tử để sang một hàng, bỏ qua 1 phần tử để sang một cột.

### Bước 2: Reshape, squeeze, unsqueeze

Reshape thay đổi shape mà không thay đổi thứ tự các phần tử. Tổng số phần tử phải giữ nguyên. Dùng `-1` cho một chiều để suy ra kích thước của chiều đó.

```python
t = Tensor(list(range(12)), shape=(2, 6))
r = t.reshape((3, 4))
r = t.reshape((-1, 3))
```

Squeeze loại bỏ các trục có kích thước 1. Unsqueeze chèn thêm một trục như vậy. Unsqueeze rất quan trọng cho broadcasting -- một vectơ bias `(D,)` được cộng vào một batch `(B, T, D)` cần được unsqueeze thành `(1, 1, D)`.

```python
t = Tensor(list(range(6)), shape=(1, 3, 1, 2))
s = t.squeeze()
v = Tensor([1, 2, 3])
u = v.unsqueeze(0)
```

### Bước 3: Transpose và permute

Transpose hoán đổi hai trục. Permute sắp xếp lại tất cả các trục. Đây là cách chuyển đổi giữa NCHW và NHWC.

```python
mat = Tensor(list(range(6)), shape=(2, 3))
tr = mat.transpose(0, 1)

t4d = Tensor(list(range(24)), shape=(1, 2, 3, 4))
perm = t4d.permute((0, 2, 3, 1))
```

Sau transpose hoặc permute, tensor sẽ không liên tục trong bộ nhớ. Trong PyTorch, `view` thất bại với tensor không liên tục -- hãy dùng `reshape` hoặc gọi `.contiguous()` trước.

### Bước 4: Phép toán theo từng phần tử và phép rút gọn

Các phép toán theo từng phần tử (cộng, nhân, trừ) áp dụng độc lập lên từng phần tử và giữ nguyên shape. Các phép rút gọn (sum, mean, max) thu gọn một hoặc nhiều trục.

```python
a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])
c = a + b
d = a * 2
s = a.sum(axis=0)
```

Global average pooling trong CNN: `(B, C, H, W).mean(axis=[2, 3])` cho ra `(B, C)`. Sequence mean pooling trong NLP: `(B, T, D).mean(axis=1)` cho ra `(B, D)`.

### Bước 5: Broadcasting với NumPy

Hàm `demo_broadcasting_numpy()` trong `tensors.py` minh họa các mẫu cốt lõi.

```python
activations = np.random.randn(4, 3)
bias = np.array([0.1, 0.2, 0.3])
result = activations + bias

images = np.random.randn(2, 3, 4, 4)
scale = np.array([0.5, 1.0, 1.5]).reshape(1, 3, 1, 1)
result = images * scale

a = np.array([1, 2, 3]).reshape(-1, 1)
b = np.array([10, 20, 30, 40]).reshape(1, -1)
outer = a * b
```

Khoảng cách từng cặp bằng broadcasting: reshape `(M, 2)` thành `(M, 1, 2)` và `(N, 2)` thành `(1, N, 2)`, trừ, bình phương, lấy tổng theo trục cuối, rồi lấy căn bậc hai. Kết quả: `(M, N)`.

### Bước 6: Các phép toán einsum

Các hàm `demo_einsum()` và `demo_einsum_gallery()` đi qua mọi mẫu thường gặp.

```python
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])
dot = np.einsum("i,i->", a, b)

A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
B = np.array([[7, 8, 9], [10, 11, 12]], dtype=float)
matmul = np.einsum("ik,kj->ij", A, B)

batch_A = np.random.randn(4, 3, 5)
batch_B = np.random.randn(4, 5, 2)
batch_mm = np.einsum("bij,bjk->bik", batch_A, batch_B)
```

Chi phí tính toán của một phép co là tích của kích thước tất cả các chỉ số (cả chỉ số được giữ lại lẫn chỉ số bị lấy tổng). Với `bij,bjk->bik` và $B=32$, $I=128$, $J=64$, $K=128$: $32 \cdot 128 \cdot 64 \cdot 128 = 33{,}554{,}432$ phép nhân-cộng (multiply-add).

### Bước 7: Cơ chế attention qua einsum

Hàm `demo_attention_einsum()` cài đặt multi-head attention từ đầu đến cuối.

```python
B, H, T, D = 2, 4, 8, 16
E = H * D

X = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02

Q = np.einsum("bte,ek->btk", X, W_q)
Q = Q.reshape(B, T, H, D).transpose(0, 2, 1, 3)

scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D)
weights = softmax(scores, axis=-1)
attn_output = np.einsum("bhts,bhsd->bhtd", weights, V)

concat = attn_output.transpose(0, 2, 1, 3).reshape(B, T, E)
output = np.einsum("bte,ek->btk", concat, W_o)
```

Mỗi bước đều là một phép toán tensor: chiếu (matmul qua einsum), tách head (reshape + transpose), tính điểm attention (batch matmul qua einsum), tổng có trọng số (batch matmul qua einsum), gộp head (transpose + reshape), chiếu đầu ra (matmul qua einsum).

## Sử dụng

### Tự cài đặt so với NumPy

| Phép toán | Tự cài đặt (lớp Tensor) | NumPy |
|---|---|---|
| Tạo | `Tensor([[1,2],[3,4]])` | `np.array([[1,2],[3,4]])` |
| Reshape | `t.reshape((3,4))` | `a.reshape(3,4)` |
| Transpose | `t.transpose(0,1)` | `a.T` hoặc `a.transpose(0,1)` |
| Squeeze | `t.squeeze(0)` | `np.squeeze(a, 0)` |
| Tổng | `t.sum(axis=0)` | `a.sum(axis=0)` |
| Einsum | N/A | `np.einsum("ij,jk->ik", a, b)` |

### Tự cài đặt so với PyTorch

```python
import torch

t = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
t.shape
t.stride()
t.is_contiguous()

t.reshape(3, 2)
t.unsqueeze(0)
t.transpose(0, 1)
t.transpose(0, 1).contiguous()

torch.einsum("ik,kj->ij", A, B)
```

PyTorch bổ sung autograd, hỗ trợ GPU và các kernel BLAS đã được tối ưu. Ngữ nghĩa của shape thì giống hệt nhau. Nếu bạn hiểu phiên bản tự cài đặt, các lỗi shape của PyTorch sẽ trở nên dễ đọc.

### Mọi lớp mạng nơ-ron đều là một phép toán tensor

| Phép toán | Dạng tensor | Einsum |
|---|---|---|
| Lớp Linear | `Y = X @ W.T + b` | `"bd,od->bo"` + bias |
| QKV của attention | `Q = X @ W_q` | `"btd,dh->bth"` |
| Điểm attention | `Q @ K.T / sqrt(d)` | `"bhtd,bhsd->bhts"` |
| Đầu ra attention | `softmax(scores) @ V` | `"bhts,bhsd->bhtd"` |
| Batch norm | `(X - mu) / sigma * gamma` | theo từng phần tử + broadcast |
| Softmax | `exp(x) / sum(exp(x))` | theo từng phần tử + rút gọn |

## Triển khai

Bài học này tạo ra hai prompt có thể tái sử dụng:

1. **`outputs/prompt-tensor-shapes.md`** -- Một prompt có hệ thống để gỡ lỗi shape tensor không khớp. Bao gồm bảng quyết định cho mọi phép toán thường gặp (matmul, broadcast, cat, Linear, Conv2d, BatchNorm, softmax) và một bảng tra cứu cách sửa.

2. **`outputs/prompt-tensor-debugger.md`** -- Một prompt gỡ lỗi từng bước, bạn dán vào bất kỳ trợ lý AI nào khi một lỗi shape đang chặn bạn. Đưa cho nó thông báo lỗi và shape của các tensor, nó sẽ trả về đúng cách sửa.

## Bài tập

1. **Dễ -- Reshape khứ hồi.** Lấy một tensor có shape `(2, 3, 4)`. Reshape nó thành `(6, 4)`, rồi thành `(24,)`, rồi quay lại `(2, 3, 4)`. Kiểm tra thứ tự phần tử được giữ nguyên ở mỗi bước bằng cách in ra dữ liệu phẳng.

2. **Trung bình -- Cài đặt broadcasting.** Mở rộng lớp `Tensor` với một phương thức `broadcast_to(shape)`, phương thức này mở rộng các chiều có kích thước 1 để khớp với shape đích. Sau đó sửa `_elementwise_op` để tự động broadcast trước khi thực hiện phép toán. Kiểm thử với các shape `(3, 1)` và `(1, 4)` cho ra kết quả `(3, 4)`.

3. **Khó -- Xây dựng einsum từ đầu.** Cài đặt một hàm `einsum(subscripts, *tensors)` cơ bản, xử lý ít nhất: tích vô hướng (`i,i->`), phép nhân ma trận (`ij,jk->ik`), tích ngoài (`i,j->ij`) và chuyển vị (`ij->ji`). Phân tích chuỗi subscripts, xác định các chỉ số bị co, rồi lặp qua mọi tổ hợp chỉ số. So sánh kết quả với `np.einsum`.

4. **Khó -- Theo dõi shape của attention.** Viết một hàm nhận vào `batch_size`, `seq_len`, `embed_dim` và `num_heads` làm đầu vào, rồi in ra shape chính xác ở mọi bước của multi-head attention: đầu vào, chiếu Q/K/V, tách head, điểm attention, trọng số softmax, tổng có trọng số, gộp head, chiếu đầu ra. Đối chiếu kết quả với đầu ra của `demo_attention_einsum()`.

### Gợi ý

**Bài tập 1.** Tạo tensor từ `list(range(24))` để mỗi phần tử thể hiện vị trí của chính nó. Sau mỗi lần gọi `reshape`, in `flatten().to_list()` và kiểm tra xem kết quả vẫn là 0 đến 23 theo đúng thứ tự.

**Bài tập 2.** Một chiều chỉ có thể broadcast khi hai kích thước bằng nhau hoặc một trong hai bằng 1, nên hãy kiểm tra quy tắc này trước và báo lỗi khi nó không thỏa mãn. Với shape `(3, 1)` và `(1, 4)`, kiểm tra phần tử `[i][j]` của kết quả có bằng `a[i][0] + b[0][j]` hay không, rồi so sánh toàn bộ kết quả với NumPy.

**Bài tập 3.** Tách chuỗi subscripts theo `->`. Một chữ cái xuất hiện trong đầu vào nhưng không có trong đầu ra là một chỉ số được lấy tổng, nên hãy lặp qua mọi giá trị của mọi chữ cái và cộng dồn vào vị trí đầu ra. Kiểm thử từng trường hợp trong bốn trường hợp trên các mảng ngẫu nhiên nhỏ bằng `np.allclose(mine, np.einsum(...))`.

**Bài tập 4.** Bắt đầu với kích thước head là `embed_dim // num_heads` và khẳng định (assert) rằng `embed_dim % num_heads == 0`. Điểm attention có shape `(batch_size, num_heads, seq_len, seq_len)`, vì vậy hãy đối chiếu kết quả in ra với shape đó và với các shape mà `demo_attention_einsum()` in ra.

## Thuật ngữ chính

| Thuật ngữ | Cách người ta hay nói | Ý nghĩa thực sự |
|---|---|---|
| Tensor | "Ma trận nhưng có nhiều chiều hơn" | Mảng nhiều chiều với kiểu dữ liệu đồng nhất, có shape, stride và các phép toán được xác định |
| Hạng (Rank) | "Số chiều" | Số lượng trục. Ma trận có hạng 2, chứ không phải hạng theo nghĩa hạng ma trận (matrix rank) trong đại số tuyến tính |
| Shape | "Kích thước của tensor" | Một tuple liệt kê kích thước theo từng trục. `(2, 3)` nghĩa là 2 hàng, 3 cột |
| Stride | "Bộ nhớ được sắp xếp ra sao" | Số phần tử cần bỏ qua để tiến một vị trí dọc theo mỗi trục |
| Broadcasting | "Tự chạy được khi shape khác nhau" | Một tập quy tắc chặt chẽ: căn từ bên phải, các chiều phải bằng nhau hoặc một trong hai phải bằng 1 |
| Contiguous (liên tục) | "Tensor bình thường" | Các phần tử được lưu tuần tự trong bộ nhớ, không có khoảng trống và không bị sắp xếp lại so với bố cục logic |
| Einsum | "Một cách viết matmul cầu kỳ" | Ký hiệu tổng quát biểu diễn mọi phép co tensor, tích ngoài, vết hoặc chuyển vị trong một dòng |
| View | "Giống như reshape" | Tensor dùng chung vùng nhớ với tensor gốc nhưng có metadata shape/stride khác. Thất bại khi dữ liệu không liên tục |
| Phép co (Contraction) | "Lấy tổng theo một chỉ số" | Phép toán tổng quát trong đó chỉ số chung giữa các tensor được nhân và cộng lại, tạo ra kết quả có hạng thấp hơn |
| NCHW / NHWC | "Định dạng của PyTorch so với TensorFlow" | Quy ước bố cục bộ nhớ cho tensor ảnh. NCHW đặt kênh trước các chiều không gian, NHWC đặt kênh sau các chiều đó |

## Tài liệu đọc thêm

- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) -- Các quy tắc chuẩn kèm ví dụ trực quan
- [PyTorch Tensor Views](https://pytorch.org/docs/stable/tensor_view.html) -- Khi nào view hoạt động và khi nào nó sao chép dữ liệu
- [einops](https://github.com/arogozhnikov/einops) -- Thư viện giúp việc reshape tensor dễ đọc và an toàn hơn
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) -- Trực quan hóa các shape tensor chảy qua attention
- [Einstein Summation in NumPy](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) -- Tài liệu đầy đủ về einsum kèm ví dụ
