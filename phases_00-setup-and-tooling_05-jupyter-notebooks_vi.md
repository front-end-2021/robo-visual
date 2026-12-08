# Jupyter Notebooks

> Notebook là bàn thí nghiệm của kỹ thuật AI. Bạn thử nghiệm nguyên mẫu tại đây, sau đó đưa những gì hoạt động hiệu quả vào môi trường thực tế (production).

**Loại bài học:** Thực hành xây dựng (Build)
**Languages:** Python
**Kiến thức tiên quyết:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Mục tiêu học tập

- Cài đặt và khởi chạy JupyterLab, Jupyter Notebook hoặc VS Code với tiện ích mở rộng Jupyter
- Sử dụng các lệnh magic (`%timeit`, `%%time`, `%matplotlib inline`) để đo hiệu năng và trực quan hóa dữ liệu ngay trong notebook
- Phân biệt khi nào nên dùng notebook và khi nào nên dùng script, đồng thời áp dụng quy trình "khám phá trong notebook, đóng gói bằng script"
- Nhận diện và tránh các cái bẫy phổ biến của notebook: chạy lệch thứ tự, trạng thái ẩn (hidden state) và rò rỉ bộ nhớ

## Vấn đề đặt ra

Mọi bài báo nghiên cứu AI, tài liệu hướng dẫn và cuộc thi trên Kaggle đều sử dụng Jupyter notebook. Chúng cho phép bạn chạy code theo từng phần nhỏ, xem kết quả hiển thị ngay bên dưới, kết hợp code với giải thích và lặp lại thử nghiệm nhanh chóng. Nếu bạn cố gắng học AI mà không dùng notebook, điều đó giống như làm bài tập toán mà không có giấy nháp vậy.

Tuy nhiên, notebook cũng có những cái bẫy thực sự. Nhiều người dùng chúng cho mọi thứ, kể cả những việc mà notebook làm rất tệ. Biết rõ khi nào nên dùng notebook và khi nào nên dùng script sẽ cứu bạn khỏi những cơn ác mộng gỡ lỗi (debug) về sau.

## Khái niệm cốt lõi

Một notebook là một danh sách các ô (cell). Mỗi ô có thể là code hoặc văn bản.

```mermaid
graph TD
    A["**Ô Markdown**\n# Thử nghiệm\nTesting learning rate 0.01"] --> B["**Code Cell** ► Run\nmodel.fit(X, y, lr=0.01)\n---\nOutput: loss = 0.342"]
    B --> C["**Ô Code** ► Run\nplt.plot(losses)\n---\nOutput: inline plot"]
```

Kernel là một tiến trình Python chạy ngầm ở phía sau. Khi bạn chạy một ô, nó sẽ gửi code đến kernel để thực thi và trả kết quả về. Tất cả các ô đều dùng chung một kernel, vì vậy các biến sẽ được lưu giữ xuyên suốt giữa các ô.

```mermaid
graph LR
    A[Notebook UI] <--> B[Kernel\nTiến trình Python]
    B --> C[Lưu giữ biến trong bộ nhớ]
    B --> D[Chạy các ô theo bất kỳ thứ tự nào bạn click]
    B --> E[Xóa dữ liệu khi khởi động lại]
```

Đặc điểm "chạy theo bất kỳ thứ tự nào bạn click" vừa là siêu năng lực, vừa là con dao hai lưỡi dễ gây lỗi.

```figure
s0-cell-order
```

## Thực hành xây dựng

### Bước 1: Chọn giao diện làm việc

Ba lựa chọn, cùng một định dạng:

| Giao diện | Cài đặt | Phù hợp nhất cho |
|-----------|---------|----------|
| JupyterLab | `pip install jupyterlab` sau đó chạy `jupyter lab` | Trải nghiệm IDE đầy đủ, nhiều tab, trình duyệt tệp, terminal |
| Jupyter Notebook | `pip install notebook` sau đó chạy `jupyter notebook` | Đơn giản, nhẹ nhàng, mở từng notebook một |
| VS Code | Cài đặt tiện ích mở rộng "Jupyter" | Tích hợp sẵn trong trình soạn thảo quen thuộc, hỗ trợ git, debug |

Cả ba đều đọc và ghi cùng một định dạng tệp `.ipynb` Hãy chọn công cụ bạn thích nhất. JupyterLab là công cụ phổ biến nhất trong công việc AI.

```bash
pip install jupyterlab
jupyter lab
```

### Bước 2: Các phím tắt quan trọng

Bạn làm việc với hai chế độ. Nhấn `Escape` để vào chế độ lệnh (command mode - thanh màu xanh dương bên trái), nhấn `Enter` để vào chế độ chỉnh sửa (edit mode - thanh màu xanh lá).

**Chế độ lệnh (dùng nhiều nhất):**

| Phím | Hành động |
|-----|--------|
| `Shift+Enter` | Chạy ô hiện tại, chuyển sang ô tiếp theo |
| `A` | Chèn thêm một ô phía trên |
| `B` | Chèn thêm một ô phía dưới |
| `DD` | Xóa ô |
| `M` | Chuyển đổi sang ô markdown |
| `Y` | Chuyển đổi sang ô code |
| `Z` | Hoàn tác thao tác trên ô |
| `Ctrl+Shift+H` | Hiển thị tất cả phím tắt |

**Chế độ chỉnh sửa:**

| Phím | Hành động |
|-----|--------|
| `Tab` | Tự động hoàn thành code (Autocomplete) |
| `Shift+Tab` | Hiển thị thông tin tham số của hàm |
| `Ctrl+/` | Bật/tắt ghi chú (comment) |

`Shift+Enter` là phím tắt bạn sẽ dùng hàng nghìn lần mỗi ngày. Hãy học thuộc nó đầu tiên.

### Bước 3: Các loại ô (Cell)

**Ô Code** chạy mã Python và hiển thị kết quả:

```python
import numpy as np
data = np.random.randn(1000)
data.mean(), data.std()
```

Kết quả: `(0.0032, 0.9987)`

**Ô Markdown** hiển thị văn bản đã định dạng. Hãy dùng chúng để ghi chép lại những gì bạn đang làm và lý do tại sao. Hỗ trợ tiêu đề, in đậm, in nghiêng, công thức toán LaTeX (`$E = mc^2$`), bảng biểu và hình ảnh.

### Bước 4: Lệnh Magic (Magic commands)

Đây không phải là cú pháp Python. Chúng là các lệnh đặc thù của Jupyter bắt đầu bằng `%` (line magic - áp dụng cho một dòng) hoặc `%%` (cell magic - áp dụng cho cả ô).

**Đo thời gian chạy code:**

```python
%timeit np.random.randn(10000)
```

Kết quả: `45.2 us +/- 1.3 us per loop`

```python
%%time
model.fit(X_train, y_train, epochs=10)
```

Kết quả: `Wall time: 2.34 s`

`%timeit` chạy đoạn code nhiều lần và tính trung bình. `%%time` chỉ chạy một lần duy nhất. Dùng `%timeit` cho các bài đo hiệu năng nhỏ (microbenchmark), và `%%time` cho các lần huấn luyện mô hình.

**Bật hiển thị biểu đồ trực tiếp:**

```python
%matplotlib inline
```

Mọi lệnh `plt.plot()` hoặc  `plt.show()` giờ đây sẽ hiển thị trực tiếp ngay trong notebook.

**Cài đặt thư viện mà không cần rời khỏi notebook:**

```python
!pip install scikit-learn
```

Tiền tố `!` cho phép chạy bất kỳ lệnh dòng lệnh (shell command) nào.

**Kiểm tra biến môi trường:**

```python
%env CUDA_VISIBLE_DEVICES
```

### Bước 5: Hiển thị kết quả trực quan ngay bên dưới ô

Notebooks tự động hiển thị biểu thức cuối cùng trong một ô. Nhưng bạn có thể chủ động kiểm soát cách hiển thị này:

```python
import pandas as pd

df = pd.DataFrame({
    "model": ["Linear", "Random Forest", "Neural Net"],
    "accuracy": [0.72, 0.89, 0.94],
    "training_time": [0.1, 2.3, 45.6]
})
df
```

Đoạn mã trên sẽ hiển thị một bảng HTML được định dạng đẹp mắt thay vì văn bản thô. Tương tự với biểu đồ:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.title("Inline Plot")
plt.show()
```

Biểu đồ sẽ xuất hiện ngay bên dưới ô code. Đây chính là lý do notebook thống trị lĩnh vực AI. Bạn thấy dữ liệu, biểu đồ và mã nguồn ở cùng một nơi. 

Đối với hình ảnh:

```python
from IPython.display import Image, display
display(Image(filename="architecture.png"))
```

### Bước 6: Google Colab

Colab là dịch vụ Jupyter notebook miễn phí trên đám mây. Nó cung cấp cho bạn GPU, các thư viện cài đặt sẵn và khả năng tích hợp Google Drive mà không cần thiết lập gì thêm.

1. Truy cập [colab.research.google.com](https://colab.research.google.com)
2. Tải lên bất kỳ tệp `.ipynb` nào từ khóa học này
3. Chọn Runtime > Change runtime type > T4 GPU (miễn phí)

Điểm khác biệt của Colab so với Jupyter chạy cục bộ trên máy:
- Các tệp không tự động lưu lại giữa các phiên làm việc (hãy lưu vào Drive hoặc tải về máy)
- Cài đặt sẵn: numpy, pandas, matplotlib, torch, tensorflow, sklearn
- Dùng `from google.colab import files` để tải tệp lên/xuống
- Dùng `from google.colab import drive; drive.mount('/content/drive')` để lưu trữ dữ liệu lâu dài
- Phiên làm việc sẽ tự ngắt sau 90 phút không hoạt động (đối với gói miễn phí)

## Ứng dụng thực tế

### Notebook vs Script: Khi nào dùng cái nào

| Dùng notebook cho | Dùng script cho |
|-------------------|-----------------|
| Khám phá tập dữ liệu | Quy trình huấn luyện hoàn chỉnh (Training pipelines) |
| Thử nghiệm nguyên mẫu mô hình | Các hàm tiện ích tái sử dụng |
| Trực quan hóa kết quả | Bất cứ thứ gì có cấu trúc `if __name__` |
| Giải thích, trình bày công việc | Code chạy theo lịch trình tự động |
| Các thử nghiệm nhanh | Code triển khai thực tế (Production) |
| Bài tập khóa học | Các gói phần mềm và thư viện |

Quy tắc vàng: **khám phá trong notebook, đóng gói bằng script**.

Quy trình làm việc phổ biến trong AI:
1. Khám phá dữ liệu trong notebook
2. Xây dựng và thử nghiệm nguyên mẫu mô hình trong notebook
3. Khi mô hình đã hoạt động tốt, chuyển code sang các tệp `.py`
4. Nhập (import) các tệp `.py` 1. đó ngược lại vào notebook để tiếp tục các thử nghiệm khác

### Các cái bẫy phổ biến

**Chạy lệch thứ tự (Out-of-order execution).** Bạn chạy ô 5, sau đó chạy ô 2, rồi chạy ô 7. Notebook chạy tốt trên máy của bạn nhưng lại báo lỗi khi người khác chạy từ trên xuống dưới. Cách khắc phục: Chọn `Kernel > Restart & Run All` trước khi chia sẻ.

**Trạng thái ẩn (Hidden state).** Bạn xóa một ô code nhưng biến mà nó tạo ra vẫn nằm trong bộ nhớ. Notebook trông có vẻ gọn gàng nhưng thực chất lại phụ thuộc vào một "ô ma" đã bị xóa. Cách khắc phục: Khởi động lại (Restart) kernel thường xuyên.

**Rò rỉ bộ nhớ (Memory leaks).** Bạn tải một tập dữ liệu 4GB, huấn luyện mô hình, rồi tải tiếp một tập dữ liệu khác mà không giải phóng bộ nhớ cũ. Cách khắc phục: Dùng `del ten_bien` và `gc.collect()`, hoặc khởi động lại kernel.

## Sản phẩm đầu ra

Bài học này tạo ra:
- `outputs/prompt-notebook-helper.md` dùng để hỗ trợ gỡ lỗi các vấn đề trong notebook

## Bài tập thực hành

1. Mở JupyterLab, tạo một notebook mới và sử dụng `%timeit` để so sánh tốc độ giữa list comprehension và numpy khi tạo một mảng gồm 100.000 số ngẫu nhiên
2. Tạo một notebook có cả ô markdown và ô code để tải tệp CSV, hiển thị bảng dữ liệu (dataframe) và vẽ một biểu đồ. Sau đó chạy `Kernel > Restart & Run All` để kiểm tra xem toàn bộ notebook có hoạt động trơn tru từ trên xuống dưới không.
3. Lấy mã nguồn từ `code/notebook_tips.py`, dán vào một notebook trên Colab và chạy thử với GPU miễn phí.

### Gợi ý

**Bài tập 1.** Khởi động JupyterLab bằng lệnh `jupyter lab`, sau đó đặt mỗi cách viết vào một ô riêng biệt bắt đầu bằng `%timeit`. Sử dụng cùng kích thước 100.000 phần tử ở cả hai ô để phép đo phản ánh đúng cùng một khối lượng công việc.

**Bài tập 2.** Sử dụng `pd.read_csv` để đọc dữ liệu, đặt tên biến dataframe ở dòng cuối cùng của ô để hiển thị bảng, và vẽ biểu đồ bằng `df.plot()` hoặc matplotlib. Sau khi chạy `Kernel > Restart & Run All`, mọi ô code đều phải hiển thị số thứ tự thực thi và không có ô nào báo lỗi.

**Bài tập 3.** Trên Colab, chọn `Runtime > Change runtime type > GPU` trước khi dán code. Bài chạy đạt yêu cầu khi từng hàm trong `code/notebook_tips.py`  in ra phần kết quả của nó, và lệnh `torch.cuda.is_available()` trả về `True`.

## Thuật ngữ chính

| Thuật ngữ | Cách thường gọi | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Kernel | "Thứ chạy code của tôi" | Một tiến trình Python độc lập thực thi các ô code và lưu giữ biến trong bộ nhớ |
| Ô (Cell) | "Một khối code" | Một đơn vị có thể chạy độc lập trong notebook, chứa code hoặc markdown |
| Magic command | "Mẹo của Jupyter" | Các lệnh đặc biệt bắt đầu bằng `%` hoặc  `%%` dùng để điều khiển môi trường notebook |
| `.ipynb` | "Tệp notebook" | Một tệp định dạng JSON chứa các ô, kết quả đầu ra và siêu dữ liệu (metadata). Viết tắt của IPython Notebook |

## Tài liệu đọc thêm

- [Tài liệu JupyterLab](https://jupyterlab.readthedocs.io/) để tìm hiểu đầy đủ các tính năng
- [Câu hỏi thường gặp về Google Colab](https://research.google.com/colaboratory/faq.html) về các giới hạn và tính năng riêng của Colab
- [28 mẹo dùng Jupyter Notebook](https://www.dataquest.io/blog/jupyter-notebook-tips-tricks-shortcuts/) tổng hợp các phím tắt nâng cao
